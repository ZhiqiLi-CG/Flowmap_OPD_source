"""
Diversity-oriented FlowMap-GRPO for the SiT MeanFlow model (ImageNet 256, class-conditional).

  * RL algorithm: FlowMap-GRPO (https://github.com/ZhiqiLi-CG/FlowMap-GRPO): 5-step rollout with the `post_flow_sde` kernel on the first 4
    transitions, deterministic last step, per-condition group advantages with global std, PPO-clipped ratio of
    dimension-averaged log-probs, LoRA + AdamW, EMA, optional KL to the adapter-free policy.
  * Reward: Diversity Reward of Miao et al. (CVPR 2024): for every class the K generated images form the set
    X_g, the reward is MMD / GP-MI against N=50 reference training images in InceptionV3 feature space, and each
    image receives its marginal utility r(X_g) - r(X_g \\ {x}).

A GRPO group (same condition) is exactly the paper's image set, so the group-relative advantage is computed on
the paper's individual rewards.
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

from common import (DEFAULT_CKPT, DEFAULT_FEATS, DEFAULT_RUN_ROOT, InceptionFeatures, decode_latents, load_sit,
                    load_vae, output_path, parse_classes)
from diversity_reward import individual_rewards
from evaluate import evaluate, intra_class_distance
from flowmap_policy import compute_log_prob, flowmap_schedule, random_node_schedule, rollout

LORA_TARGETS = r".*blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"


class EMA:
    """flow_grpo/ema.py::EMAModuleWrapper (warm-up decay, update every `interval` optimizer steps)."""

    def __init__(self, params, decay=0.9, interval=8):
        self.params = [p.detach().clone() for p in params]
        self.decay, self.interval = decay, interval

    @torch.no_grad()
    def step(self, params, optimization_step):
        if (optimization_step + 1) % self.interval != 0:
            return
        one_minus_decay = 1 - min((1 + optimization_step) / (10 + optimization_step), self.decay)
        for e, p in zip(self.params, params, strict=True):
            e.add_(one_minus_decay * (p.detach() - e))

    @torch.no_grad()
    def swap(self, params):
        """Exchange live and EMA weights (call twice to restore)."""
        for e, p in zip(self.params, params, strict=True):
            tmp = p.detach().clone()
            p.data.copy_(e)
            e.copy_(tmp)


class ClassSampler:
    """Cycles through shuffled permutations of the class set so every class is visited equally often."""

    def __init__(self, classes, generator):
        self.classes, self.generator, self.queue = torch.tensor(classes), generator, []

    def next(self, n):
        while len(self.queue) < n:
            self.queue += self.classes[torch.randperm(len(self.classes), generator=self.generator)].tolist()
        out, self.queue = self.queue[:n], self.queue[n:]
        return out


def setup_wandb(args, run_dir):
    """Online W&B; the key is read in-process from WANDB_API_KEY_FILE and only exported as WANDB_API_KEY.
    (wandb.login(key=...) is avoided on purpose: it rewrites ~/.netrc.)"""
    import wandb

    wandb_dir = os.path.join(run_dir, "wandb")
    for env, sub in (("WANDB_DIR", ""), ("WANDB_CACHE_DIR", "cache"), ("WANDB_CONFIG_DIR", "config")):
        os.environ[env] = os.path.join(wandb_dir, sub)
        os.makedirs(os.environ[env], exist_ok=True)
    os.environ["WANDB_MODE"] = "online"
    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    key_file = os.environ.get("WANDB_API_KEY_FILE", "")
    if not api_key and key_file and os.path.isfile(os.path.expanduser(key_file)):
        with open(os.path.expanduser(key_file)) as f:
            api_key = f.read().strip()
    if not api_key:
        raise RuntimeError("W&B is enabled but no API key was found; set WANDB_API_KEY_FILE to a readable key file.")
    os.environ["WANDB_API_KEY"] = api_key
    init_kwargs = dict(project=args.wandb_project, name=args.run_name, mode="online", config=vars(args))
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    # A run that resumes from a checkpoint continues the same W&B run.
    id_file = os.path.join(run_dir, "wandb_run_id.txt")
    if args.resume and os.path.isfile(os.path.join(run_dir, "checkpoints", "latest_state.pt")) and os.path.isfile(id_file):
        with open(id_file) as f:
            init_kwargs.update(id=f.read().strip(), resume="allow")
    run = wandb.init(**init_kwargs)
    with open(id_file, "w") as f:
        f.write(run.id)
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")
    return wandb


def save_checkpoint(run_dir, name, model, ema, optimizer, lora_config, epoch, global_step, args, rng=None):
    """Light per-epoch checkpoint (LoRA + EMA, loadable by evaluate.py) plus one rolling full state for resume.

    `rng` (generator states + the class sampler's queue) makes the resumed run continue the same noise / class
    sequence; without it resume re-seeds with seed + epoch.
    """
    state = {
        "lora": {k: v.cpu() for k, v in get_peft_model_state_dict(model).items()},
        "ema": [p.cpu() for p in ema.params],
        "lora_config": lora_config,
        "epoch": epoch,
        "global_step": global_step,
        "args": vars(args),
    }
    torch.save(state, os.path.join(run_dir, "checkpoints", f"{name}.pt"))
    tmp = os.path.join(run_dir, "checkpoints", "latest_state.tmp")
    torch.save({**state, "optimizer": optimizer.state_dict(), "rng": rng}, tmp)
    os.replace(tmp, os.path.join(run_dir, "checkpoints", "latest_state.pt"))


def main(args):
    device = "cuda"
    # Ratios are clipped at the 1e-4 scale: keep the policy matmuls in true fp32 (the model is tiny).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    cpu_gen = torch.Generator().manual_seed(args.seed)

    run_dir = output_path(os.path.join(args.run_root, args.run_name))
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "samples"), exist_ok=True)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log_file = open(os.path.join(run_dir, "metrics.jsonl"), "a")

    wandb = setup_wandb(args, run_dir) if args.wandb else None

    def log(record, step):
        record = {"global_step": step, **record}
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()
        if wandb is not None:
            wandb.log({k: v for k, v in record.items() if isinstance(v, (int, float))})

    classes = parse_classes(args.classes)
    bank = torch.load(args.feats, map_location=device, weights_only=False)
    assert int(bank["ref_count"][classes].min()) == bank["ref"].shape[1], "reference set incomplete for some class"
    ref_feats = bank["ref"][:, : args.num_ref]

    model = load_sit(args.ckpt, args.model, device=device)
    model.requires_grad_(False)
    lora_config = dict(r=args.lora_rank, lora_alpha=args.lora_alpha, init_lora_weights="gaussian",
                       target_modules=LORA_TARGETS)
    model = get_peft_model(model, LoraConfig(**lora_config))
    model.eval()  # SiT has no dropout / norm statistics; eval() only disables label dropout
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable LoRA params: {sum(p.numel() for p in params):,}")

    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)
    ema = EMA(params, decay=args.ema_decay, interval=args.ema_interval)
    vae, inception = load_vae(device=device), InceptionFeatures(device)

    start_epoch, global_step = 0, 0
    if args.resume == "auto":  # latest checkpoint of this run, if any
        latest = os.path.join(run_dir, "checkpoints", "latest_state.pt")
        args.resume = latest if os.path.isfile(latest) else None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        for key, default in (("kernel", "post_flow_sde"), ("gaussian_noise_mode", "scheduled"),
                             ("fixed_noise_std", None), ("noise_level", None), ("reward", None),
                             ("cm_noise_level", 1.0), ("random_nodes", False), ("node_min", 0.0)):
            saved = state["args"].get(key, default)  # a resumed run must keep its transition kernel and reward
            if saved is not None and saved != getattr(args, key):
                raise ValueError(f"resume cannot change --{key.replace('_', '-')} ({saved} -> {getattr(args, key)})")
        set_peft_model_state_dict(model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        ema.params = [p.to(device) for p in state["ema"]]
        start_epoch, global_step = state["epoch"], state["global_step"]
        resume_rng = state.get("rng")
        if resume_rng is not None:
            gen.set_state(resume_rng["gen"])
            cpu_gen.set_state(resume_rng["cpu_gen"])
        else:  # old checkpoint: at least do not replay the noise / class order of epoch 0
            gen.manual_seed(args.seed + start_epoch)
            cpu_gen.manual_seed(args.seed + start_epoch)
        print(f"resumed from {args.resume} at epoch {start_epoch} (exact RNG continuation: {resume_rng is not None})")

    sched = flowmap_schedule(args.num_steps, args.terminal_sigma, args.time_shift, device, kernel=args.kernel,
                             noise_level=args.noise_level, gaussian_noise_mode=args.gaussian_noise_mode,
                             fixed_noise_std=args.fixed_noise_std, cm_noise_level=args.cm_noise_level)
    num_stochastic = int(sched["valid"].sum())
    num_train = min(int(args.num_steps * args.timestep_fraction), num_stochastic)
    for i in range(args.num_steps):
        t, r, h = float(sched["t"][i]), float(sched["r"][i]), float(sched["h"][i])
        std = args.noise_level * math.sqrt(2 * h * r / (1 - r)) if r > 0 else 0.0
        if args.kernel == "post_flow_gaussian":
            std = float(sched["gaussian_stds"][i])
        elif args.kernel == "cm_t0":
            std = float(sched["cm_stds"][i])
        elif "sde_stds" in sched:
            std = float(sched["sde_stds"][i])
        print(f"  step {i}: stochastic={bool(sched['valid'][i])} t={t:.4f} r={r:.4f} h={h:.4f} std={std:.4f}")
    if args.random_nodes:  # validate the option once (raises for unsupported kernels) and describe it
        random_node_schedule(2, args.num_steps, gen, device, min_gap=args.min_node_gap, kernel=args.kernel,
                             gaussian_noise_mode=args.gaussian_noise_mode, fixed_noise_std=args.fixed_noise_std, cm_noise_level=args.cm_noise_level, node_min=args.node_min)
        print(f"  RANDOM NODES: per-sample grids 1 > t_1 > ... > t_{args.num_steps - 1} > 0 with sorted U({args.node_min:g},1) interior "
              f"times (min gap {args.min_node_gap}); the fixed grid above is only used for evaluation")
    print(f"GRPO trains {num_train}/{args.num_steps} transitions; group={args.group_size} "
          f"groups/epoch={args.groups_per_epoch} updates/epoch={args.updates_per_epoch}")

    sampler = ClassSampler(classes, cpu_gen)
    if args.resume and resume_rng is not None:
        sampler.queue = list(resume_rng["sampler_queue"])
    k = args.group_size

    def rng_state():
        return {"gen": gen.get_state(), "cpu_gen": cpu_gen.get_state(), "sampler_queue": list(sampler.queue)}

    def run_eval(epoch):
        tags = [("ema", True)] if epoch > 0 else [("base", False)]
        if epoch > 0 and args.eval_raw:
            tags.append(("raw", False))
        for tag, use_ema in tags:
            if use_ema:
                ema.swap(params)
            results = evaluate(
                model, vae, inception, bank, classes, args.eval_per_class, args.eval_steps, args.terminal_sigma,
                args.time_shift, seed=args.eval_seed, real_per_class=args.eval_real_per_class,
                cm_steps=[s for s in args.eval_steps if s > 1] if args.kernel == "cm_t0" else (),
                grid_path=os.path.join(run_dir, "samples", f"epoch{epoch:04d}_{tag}_{{steps}}step.png"),
            )
            if use_ema:
                ema.swap(params)
            # the un-tuned model is logged under both curves so they start from the baseline
            for curve in (("ema", "raw") if tag == "base" else (tag,)):
                for name, metrics in results.items():
                    log({"epoch": epoch, **{f"eval_{curve}_{name}/{a}": b for a, b in metrics.items()}}, global_step)
            for name, metrics in results.items():
                print(f"[eval epoch {epoch} {tag} {name}] " + " ".join(f"{a}={b:.4f}" for a, b in metrics.items()),
                      flush=True)
            if wandb is not None and tag != "raw":
                wandb.log({"global_step": global_step, **{
                    f"samples/{steps}step": wandb.Image(
                        os.path.join(run_dir, "samples", f"epoch{epoch:04d}_{tag}_{steps}step.png"),
                        caption=f"epoch {epoch} ({tag}), {steps}-step deterministic, 8 classes x 8")
                    for steps in args.eval_steps}})

    for epoch in range(start_epoch, args.max_epochs):
        if epoch % args.eval_freq == 0 and not (epoch == 0 and args.skip_initial_eval):
            run_eval(epoch)
        if epoch % args.save_freq == 0 and epoch > start_epoch:
            save_checkpoint(run_dir, f"epoch{epoch:04d}", model, ema, optimizer, lora_config, epoch, global_step, args,
                            rng_state())

        # ------------------------------------------------------------------ sampling
        tic = time.time()
        epoch_classes = sampler.next(args.groups_per_epoch)
        labels = torch.tensor(epoch_classes, device=device).repeat_interleave(k)
        z = torch.randn(len(labels), model.in_channels, 32, 32, device=device, generator=gen)
        def sched_for(n):
            if args.random_nodes:
                return random_node_schedule(n, args.num_steps, gen, device, min_gap=args.min_node_gap, kernel=args.kernel,
                                            gaussian_noise_mode=args.gaussian_noise_mode,
                                            fixed_noise_std=args.fixed_noise_std, cm_noise_level=args.cm_noise_level, node_min=args.node_min)
            return sched

        chunks = [rollout(model, zb, yb, sched_for(len(zb)), args.noise_level, generator=gen)
                  for zb, yb in zip(z.split(args.sample_batch_size), labels.split(args.sample_batch_size))]
        keys = ("latents", "next_latents", "log_probs") + (("t", "r", "h") if args.random_nodes else ())
        samples = {key: torch.cat([c[key] for c in chunks]) for key in keys}
        samples["labels"] = labels
        feats = inception(decode_latents(vae, torch.cat([c["final"] for c in chunks])))

        # ------------------------------------------------------------------ diversity reward (per class set)
        rewards = torch.empty(len(labels), device=device)
        set_rewards = []
        for g, c in enumerate(epoch_classes):
            sl = slice(g * k, (g + 1) * k)
            rewards[sl], full = individual_rewards(feats[sl], ref_feats[c], args.reward, args.reward_set_size, gen,
                                                   rbf_scale=args.rbf_bandwidth_scale)
            set_rewards.append(full)

        grouped = rewards.view(-1, k)
        if args.global_std:
            std = rewards.std() + 1e-4
        else:
            std = grouped.std(dim=1, keepdim=True) + 1e-4
        advantages = ((grouped - grouped.mean(dim=1, keepdim=True)) / std).flatten()
        samples["advantages"] = advantages.clamp(-args.adv_clip_max, args.adv_clip_max)
        sample_time = time.time() - tic
        epoch_log = {
            "epoch": epoch,
            "reward_set": sum(set_rewards) / len(set_rewards),
            # leave-one-out rewards sum to zero inside a set, so only their spread carries information; the
            # per-group spread shows which classes dominate the global-std advantage normalisation
            "reward_individual_std": float(rewards.std()),
            "reward_group_std_mean": float(grouped.std(dim=1).mean()),
            "reward_group_std_min": float(grouped.std(dim=1).min()),
            "reward_group_std_max": float(grouped.std(dim=1).max()),
            "group_intra_dist": intra_class_distance(feats.view(-1, k, feats.shape[-1])),
            "adv_abs_mean": float(advantages.abs().mean()),
            "sample_time": sample_time,
        }
        if args.random_nodes:  # time coverage of this epoch's grids
            epoch_log.update(node_gap_min=float(samples["h"].min()), node_gap_mean=float(samples["h"].mean()),
                             node_t1_mean=float(samples["r"][:, 0].mean()))

        # ------------------------------------------------------------------ training
        tic = time.time()
        total = len(labels)
        for _ in range(args.num_inner_epochs):
            perm = torch.randperm(total, device=device, generator=gen)
            for update_idx in perm.chunk(args.updates_per_epoch):
                info = defaultdict(list)
                optimizer.zero_grad(set_to_none=True)
                for mb in update_idx.split(args.train_batch_size):
                    sample = {key: v[mb] for key, v in samples.items()}
                    for j in range(num_train):
                        _, log_prob, mean, std_t = compute_log_prob(model, sample, j, sched, args.noise_level)
                        adv = sample["advantages"]
                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                        unclipped = -adv * ratio
                        clipped = -adv * torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range)
                        per_sample = torch.maximum(unclipped, clipped)
                        if args.beta > 0:
                            with torch.no_grad(), model.disable_adapter():
                                _, _, mean_ref, _ = compute_log_prob(model, sample, j, sched, args.noise_level)
                            kl = ((mean - mean_ref) ** 2).mean(dim=(1, 2, 3)) / (2 * std_t.flatten() ** 2)
                            per_sample = per_sample + args.beta * kl
                            info["kl_loss"].append(kl.detach().mean())
                        # mean over all (sample, transition) pairs of this optimizer update
                        (per_sample.sum() / (len(update_idx) * num_train)).backward()
                        info["policy_loss"].append(torch.maximum(unclipped, clipped).detach().mean())
                        info["approx_kl"].append(0.5 * ((log_prob - sample["log_probs"][:, j]) ** 2).detach().mean())
                        info["clipfrac"].append(((ratio - 1.0).abs() > args.clip_range).float().mean())
                        info["ratio_dev_abs"].append((ratio - 1.0).abs().detach().mean())
                grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()
                ema.step(params, global_step)
                global_step += 1
                step_log = {key: float(torch.stack(v).mean()) for key, v in info.items()}
                step_log["grad_norm"] = float(grad_norm)
                log({"epoch": epoch, **step_log}, global_step)
        epoch_log["train_time"] = time.time() - tic
        log(epoch_log, global_step)
        print(f"[epoch {epoch}] reward_set={epoch_log['reward_set']:.5f} intra_dist={epoch_log['group_intra_dist']:.3f} "
              f"|adv|={epoch_log['adv_abs_mean']:.3f} clipfrac={step_log['clipfrac']:.3f} "
              f"approx_kl={step_log['approx_kl']:.2e} grad={step_log['grad_norm']:.3f} "
              f"t_sample={sample_time:.1f}s t_train={epoch_log['train_time']:.1f}s", flush=True)

    run_eval(args.max_epochs)
    save_checkpoint(run_dir, "final", model, ema, optimizer, lora_config, args.max_epochs, global_step, args,
                    rng_state())
    log_file.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # model / data
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--model", default="SiT-B/4")
    p.add_argument("--feats", default=DEFAULT_FEATS)
    p.add_argument("--classes", default="0-99", help="fine-tuned class set (the paper uses the first 100 classes)")
    p.add_argument("--num-ref", type=int, default=50, help="N reference images per class")
    # diversity reward
    p.add_argument("--reward", choices=["mmd", "mmd_rbf", "gpmi"], default="mmd",
                   help="mmd / gpmi: the paper's two rewards. mmd_rbf: Eq. 11 with an RBF kernel")
    p.add_argument("--rbf-bandwidth-scale", type=float, default=0.5,
                   help="mmd_rbf: sigma^2 = scale * median squared distance inside the class's reference set "
                        "(smaller = more diversity, less fidelity)")
    p.add_argument("--reward-set-size", type=int, default=None,
                   help="M: evaluate the reward on random sub-sets of the group (Miao et al.: 5); default = whole group")
    # flow-map policy
    p.add_argument("--num-steps", type=int, default=5)
    p.add_argument("--terminal-sigma", type=float, default=0.05)
    p.add_argument("--time-shift", type=float, default=1.0, help="1.0 = no shift (SiT MeanFlow was trained un-shifted)")
    p.add_argument("--random-nodes", action=argparse.BooleanOptionalAction, default=False,
                   help="FlowMap-OPD teacher: per-sample random grids, num_steps-1 sorted U(0,1) interior times between "
                        "the fixed endpoints 1 and 0 (post_flow_sde and cm_t0 kernels); evaluation keeps the fixed grid")
    p.add_argument("--min-node-gap", type=float, default=1e-3, help="redraw random grids with an adjacent gap below this")
    p.add_argument("--node-min", type=float, default=0.0,
                   help="random nodes: lower bound of the interior times (uniform on [node_min, 1)); use terminal_sigma (0.05) "
                        "for the cm_t0 kernel, whose re-noising std = r is ill-conditioned at r -> 0")
    p.add_argument("--noise-level", type=float, default=0.5,
                   help="post-flow SDE noise level a")
    p.add_argument("--kernel", choices=["post_flow_sde", "post_flow_gaussian", "cm_t0"], default="post_flow_sde",
                   help="post_flow_sde = FlowMap-GRPO (control). post_flow_gaussian = noise ablation: "
                        "the SDE drift correction is removed. cm_t0 = MeanFlow used as a "
                        "consistency model: target time fixed to 0, jump to x0_hat, re-noise with fresh noise")
    p.add_argument("--cm-noise-level", type=float, default=1.0,
                   help="cm_t0 only: std of a transition is c * r; 1.0 = exact re-noising")
    p.add_argument("--gaussian-noise-mode", choices=["scheduled", "constant"], default="scheduled",
                   help="post_flow_gaussian: scheduled = every step keeps its SDE std (scheduled_noise); constant = all "
                        "steps share sqrt(mean std^2) (constant_noise). cm_t0: scheduled = exact re-noising (std = c r); "
                        "constant = the same ablation for the consistency kernel (shared sqrt(mean (c r)^2)). "
                        "post_flow_sde: constant = keep the drift correction, share one noise std (2 x 2 design)")
    p.add_argument("--fixed-noise-std", type=float, default=None,
                   help="constant mode only: explicit std in latent units instead of the RMS of the schedule")
    p.add_argument("--timestep-fraction", type=float, default=0.8)
    # GRPO
    p.add_argument("--group-size", type=int, default=24)
    p.add_argument("--groups-per-epoch", type=int, default=48)
    p.add_argument("--updates-per-epoch", type=int, default=2)
    p.add_argument("--num-inner-epochs", type=int, default=1)
    p.add_argument("--sample-batch-size", type=int, default=576)
    p.add_argument("--train-batch-size", type=int, default=192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip-range", type=float, default=1e-4)
    p.add_argument("--adv-clip-max", type=float, default=5.0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--global-std", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--ema-decay", type=float, default=0.9)
    p.add_argument("--ema-interval", type=int, default=8)
    # run control
    p.add_argument("--max-epochs", type=int, default=1000)
    p.add_argument("--eval-freq", type=int, default=25)
    p.add_argument("--eval-steps", type=int, nargs="+", default=[1, 5])
    p.add_argument("--eval-per-class", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=1234)
    p.add_argument("--eval-real-per-class", type=int, default=20,
                   help="real images per class in the evaluation set; 20 = the protocol of Miao et al. (2K real vs 5K "
                        "generated).")
    p.add_argument("--eval-raw", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--save-freq", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for the latest one of this run")
    p.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    p.add_argument("--run-name", default="mmd_postflowsde")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="flow_grpo")
    p.add_argument("--wandb-entity", default=None)
    main(p.parse_args())
