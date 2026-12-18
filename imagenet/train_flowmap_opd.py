"""
FlowMap-OPD trainer: distil a frozen MeanFlow teacher into a MeanFlow student (LoRA) through ONE
optimisation kernel, on states visited by the student's own native few-step map rollouts.

  outer iteration (= epoch):
    1. snapshot the student, roll out `rollouts_per_epoch` trajectories on the native K = 4 grid 1 -> .75 -> .5 -> .25 -> 0
       (deterministic, or ASFMC-stochasticised interior transitions when --lam-roll > 0), no gradient graph;
    2. every visited source state (x, t) becomes a detached query with an interval s < t (native next node with
       probability --p-native, otherwise s ~ U(0, t));
    3. `updates_per_epoch` optimizer steps of the selected route's loss (opd_losses.py) on shuffled queries.

Teacher: FlowMap-GRPO MeanFlow (teacher_grpo/). Student: base MeanFlow + LoRA.
Evaluation: the protocol of Miao et al. (FID / P / R, 5K generated vs 2K real, classes
0-99) on the native deterministic sampler at 1, 2, 4, 8 steps, a validation split (3K other real images) for
checkpoint selection, and the mechanism diagnostics of opd_losses.diagnostics on a fixed probe set.
"""
from pathlib import Path
import argparse
import json
import math
import os
import time
from collections import defaultdict

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from opd_common import (CALLS, DEFAULT_CKPT, DEFAULT_FEATS, EVAL_KEYS, LATENT_SHAPE, NATIVE_NODES, RUN_ROOT,
                        TEACHER_LORA, InceptionFeatures, evaluate_model, load_base, load_teacher, load_vae,
                        make_student, next_nodes, output_path, parse_classes, rollout_states, rollout_states_cm, rollout_states_ode,
                        sample_intervals, sampler_name)
from opd_losses import FAMILIES, ROUTES, check_pairing, diagnostics, route_loss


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
    """Online W&B; the key is read in-process from WANDB_API_KEY_FILE and exported as WANDB_API_KEY only
    (wandb.login(key=...) is avoided: it rewrites ~/.netrc)."""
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


def save_checkpoint(run_dir, name, student, optimizer, lora_config, epoch, global_step, args, rng, best):
    state = {
        "lora": {k: v.cpu() for k, v in get_peft_model_state_dict(student).items()},
        "lora_config": lora_config,
        "epoch": epoch,
        "global_step": global_step,
        "args": vars(args),
        "best": best,
    }
    torch.save(state, os.path.join(run_dir, "checkpoints", f"{name}.pt"))
    tmp = os.path.join(run_dir, "checkpoints", "latest_state.tmp")
    torch.save({**state, "optimizer": optimizer.state_dict(), "rng": rng}, tmp)
    os.replace(tmp, os.path.join(run_dir, "checkpoints", "latest_state.pt"))


def main(args):
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False  # full fp32: the model is tiny and the derivatives are subtracted
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    cpu_gen = torch.Generator().manual_seed(args.seed)

    check_pairing(args.family, args.route)  # paper Algorithm 1, line 1
    if args.rollout_family is None:
        args.rollout_family = args.family
    if args.lam_roll is None:
        if args.rollout_family == "cm":  # native sCM sampler = exact re-noising
            args.lam_roll = 1.0
        else:  # MeanFlow: rollout noise tied to the kernel noise for the noisy map route, 0 otherwise
            args.lam_roll = args.lam if args.route == "map_noisy" else 0.0

    if args.rollout_solver == "velocity_ode" and (args.family != "mf" or args.rollout_family != "mf" or args.lam_roll != 0):
        raise ValueError("Velocity ODE control requires two-time MeanFlow and deterministic state acquisition")
    if args.ode_substeps < 1:
        raise ValueError("ode-substeps must be positive")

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
    teacher = load_teacher(args.teacher_lora, args.teacher_ckpt or args.ckpt,
                           use_ema=args.teacher_ema, device=device)
    student, lora_config = make_student(args.ckpt, args.lora_rank, args.lora_alpha, device=device,
                                        targets=args.lora_targets)
    if student.opd_latent_scale != teacher.opd_latent_scale:
        raise ValueError('Teacher and student must use the same latent scaling for shared-state OPD')
    if args.init_lora:  # control: start the student AT another adapter (e.g. the teacher's own LoRA)
        init = torch.load(args.init_lora, map_location="cpu", weights_only=False)
        assert init["lora_config"]["r"] == args.lora_rank and init["lora_config"]["lora_alpha"] == args.lora_alpha
        set_peft_model_state_dict(student, init["lora"])
        print(f"student initialised from {args.init_lora}")
    params = [p for p in student.parameters() if p.requires_grad]
    print(f"trainable LoRA params: {sum(p.numel() for p in params):,}")
    if args.behavior == "student":
        behavior, who = student, "student"
    elif args.behavior == "teacher":
        behavior, who = teacher, "teacher"
    elif args.behavior == "base":
        behavior, who = load_base(args.ckpt, device=device).requires_grad_(False), "teacher"
    else:
        raise ValueError(args.behavior)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay, eps=1e-8)
    vae, inception = load_vae(device=device), InceptionFeatures(device)
    reward_suite = None
    if args.reward_eval_config:
        from teacher_grpo.reward_suite import RewardSuite
        reward_args = argparse.Namespace(**json.loads(Path(args.reward_eval_config).read_text()))
        reward_suite = RewardSuite(reward_args,inception,bank['ref'][:, :reward_args.num_ref],device=device)

    nodes = list(NATIVE_NODES)
    K = len(nodes) - 1
    start_epoch, global_step = 0, 0
    best = {"val_fid": math.inf, "epoch": None}
    resume_rng = None
    if args.resume == "auto":
        latest = os.path.join(run_dir, "checkpoints", "latest_state.pt")
        args.resume = latest if os.path.isfile(latest) else None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        for key in ("route", "behavior", "lam", "lam_roll", "anchor_eps", "grad_rule", "weight_mode", "noisy_weight",
                    "source_target", "source_direction", "dest_query", "corr_grad", "deriv", "teacher_lora",
                    "teacher_ckpt", "teacher_ema", "ckpt",
                    "family", "rollout_family", "lambda_c", "rollout_solver", "ode_substeps",
                    "diag_frac", "p_native", "adaptive_p", "adaptive_eps"):
            if state["args"].get(key, getattr(args, key)) != getattr(args, key):
                raise ValueError(f"resume cannot change --{key.replace('_', '-')}: "
                                 f"{state['args'].get(key)} -> {getattr(args, key)}")
        set_peft_model_state_dict(student, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, global_step, best = state["epoch"], state["global_step"], state.get("best", best)
        resume_rng = state.get("rng")
        if resume_rng is not None:
            gen.set_state(resume_rng["gen"])
            cpu_gen.set_state(resume_rng["cpu_gen"])
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    sampler = ClassSampler(classes, cpu_gen)
    if resume_rng is not None:
        sampler.queue = list(resume_rng["sampler_queue"])

    def rng_state():
        return {"gen": gen.get_state(), "cpu_gen": cpu_gen.get_state(), "sampler_queue": list(sampler.queue)}

    def roll(model, z, y, generator, who_, family, acquisition=False):
        if acquisition and args.rollout_solver == "velocity_ode":
            return rollout_states_ode(model, z, y, nodes, substeps=args.ode_substeps, who=who_)
        if family == "cm":
            return rollout_states_cm(model, z, y, nodes, lam_roll=args.lam_roll, generator=generator, who=who_)
        return rollout_states(model, z, y, nodes, lam=args.lam_roll, eps=args.anchor_eps, generator=generator, who=who_)

    # fixed probe set for the mechanism diagnostics (same noise / classes at every evaluation)
    probe_gen = torch.Generator(device=device).manual_seed(args.eval_seed)
    probe_y = torch.tensor([classes[i % len(classes)] for i in range(args.probe_size)], device=device)
    probe_z = torch.randn(args.probe_size, *LATENT_SHAPE, device=device, generator=probe_gen)
    probe_s_rand = None

    def run_diagnostics(epoch):
        nonlocal probe_s_rand
        states, times, _ = roll(student, probe_z, probe_y, torch.Generator(device=device).manual_seed(args.eval_seed),
                                None, args.family)  # native rollout of the student's own family, fixed noise
        X = states.flatten(0, 1)
        T = times.unsqueeze(0).expand(args.probe_size, K).flatten()
        Y = probe_y.repeat_interleave(K)
        rec = {}
        # native intervals: per source node
        S_nat = torch.tensor(nodes[1:], device=device).unsqueeze(0).expand(args.probe_size, K).flatten()
        for chunk in range(0, len(X), args.train_batch_size):
            sl = slice(chunk, chunk + args.train_batch_size)
            d = diagnostics(student, teacher, X[sl], S_nat[sl], T[sl], Y[sl], deriv=args.deriv, fd_eta=args.fd_eta)
            for key, val in d.items():
                rec.setdefault(key, []).append(val)
        for key in rec:
            vals = torch.cat(rec[key])
            for k_, t_ in enumerate(nodes[:-1]):
                rec_t = vals[T == t_].mean()
                log({"epoch": epoch, f"diag_native/{key}/t{t_:.2f}": float(rec_t)}, global_step)
            log({"epoch": epoch, f"diag_native/{key}/mean": float(vals.mean())}, global_step)
        # random intervals (fixed draw)
        if probe_s_rand is None:
            probe_s_rand = torch.rand(T.shape, device=device, generator=probe_gen) * T
        rec = {}
        for chunk in range(0, len(X), args.train_batch_size):
            sl = slice(chunk, chunk + args.train_batch_size)
            d = diagnostics(student, teacher, X[sl], probe_s_rand[sl], T[sl], Y[sl], deriv=args.deriv, fd_eta=args.fd_eta)
            for key, val in d.items():
                rec.setdefault(key, []).append(val)
        for key in rec:
            log({"epoch": epoch, f"diag_random/{key}/mean": float(torch.cat(rec[key]).mean())}, global_step)

    def run_eval(epoch):
        tic = time.time()
        results = evaluate_model(student, vae, inception, bank, classes, args.eval_per_class, args.eval_steps,
                                 seed=args.eval_seed, grid_path=os.path.join(run_dir, "samples", f"epoch{epoch:04d}_{{name}}.png"),
                                 family=args.family, legacy5=args.eval_legacy5, reward_suite=reward_suite)
        for name, res in results.items():
            log({"epoch": epoch, **{f"eval_test_{name}/{k}": v for k, v in res["test"].items()},
                 **{f"eval_val_{name}/{k}": v for k, v in res["val"].items()}}, global_step)
            print(f"[eval epoch {epoch} {name}] test " + " ".join(f"{k}={res['test'][k]:.4f}" for k in EVAL_KEYS) +
                  f" | val fid={res['val']['fid']:.4f} recall={res['val']['recall']:.4f}", flush=True)
        if wandb is not None:
            wandb.log({"global_step": global_step, **{
                f"samples/{name}": wandb.Image(os.path.join(run_dir, "samples", f"epoch{epoch:04d}_{name}.png"),
                                               caption=f"epoch {epoch}, {name} deterministic, 8 classes x 8")
                for name in results}})
        run_diagnostics(epoch)
        sel = sampler_name(args.select_steps, args.family)
        if results[sel]["val"]["fid"] < best["val_fid"]:
            best.update(val_fid=results[sel]["val"]["fid"], epoch=epoch)
        with open(os.path.join(run_dir, "eval.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": epoch, "global_step": global_step, "results": results}) + "\n")
        log({"epoch": epoch, "eval_time": time.time() - tic, "best_epoch": best["epoch"] or 0,
             "best_val_fid": best["val_fid"]}, global_step)

    for i in range(K):
        print(f"  transition {i}: t={nodes[i]:.2f} -> {nodes[i + 1]:.2f}  "
              f"{'stochastic' if args.lam_roll > 0 and nodes[i + 1] > 0 else 'deterministic'} {args.rollout_family} rollout")
    print(f"family={args.family} route={args.route} behavior={args.behavior} rollout_family={args.rollout_family} "
          f"rollouts/epoch={args.rollouts_per_epoch} (x{K} states) updates/epoch={args.updates_per_epoch} "
          f"batch={args.train_batch_size} lr={args.lr}")

    for epoch in range(start_epoch, args.max_epochs):
        if epoch % args.eval_freq == 0 and not (epoch == 0 and args.skip_initial_eval):
            run_eval(epoch)
        if epoch % args.save_freq == 0 and epoch > start_epoch:
            save_checkpoint(run_dir, f"epoch{epoch:04d}", student, optimizer, lora_config, epoch, global_step, args,
                            rng_state(), best)

        # ------------------------------------------------------------------ behaviour rollouts (no graph)
        CALLS.reset()
        torch.cuda.reset_peak_memory_stats()
        tic = time.time()
        labels = torch.tensor(sampler.next(args.rollouts_per_epoch), device=device)
        z = torch.randn(len(labels), *LATENT_SHAPE, device=device, generator=gen)
        chunks = [roll(behavior, zb, yb, gen, who, args.rollout_family, acquisition=True)
                  for zb, yb in zip(z.split(args.sample_batch_size), labels.split(args.sample_batch_size))]
        states = torch.cat([c[0] for c in chunks])  # [R, K, C, H, W]
        times = chunks[0][1]
        X = states.flatten(0, 1)
        T = times.unsqueeze(0).expand(len(labels), K).flatten()
        Y = labels.repeat_interleave(K)
        if args.query_t_max < 1.0:  # boundary ablation: drop source states with t > t_max (e.g. the t = 1 noise states)
            keep = T <= args.query_t_max + 1e-6
            X, T, Y = X[keep], T[keep], Y[keep]
        if args.family == "cm":  # sCM interfaces: source at the endpoint (s = 0), map at the next behaviour time r
            S, R = torch.zeros_like(T), next_nodes(T, nodes)
        else:
            S, R = sample_intervals(T, nodes, args.p_native, args.diag_frac, generator=gen, s_min=args.s_min), None
        rollout_time = time.time() - tic

        # ------------------------------------------------------------------ optimisation
        tic = time.time()
        perm = torch.randperm(len(X), device=device, generator=gen)
        for update_idx in perm.chunk(args.updates_per_epoch):
            info = defaultdict(list)
            optimizer.zero_grad(set_to_none=True)
            for mb in update_idx.split(args.train_batch_size):
                loss, extra = route_loss(args.route, student, teacher, X[mb], S[mb], T[mb], Y[mb], args,
                                         r=None if R is None else R[mb])
                if args.adaptive_p > 0:  # MeanFlow's adaptive weighting: loss / sg[(loss + eps)^p] per sample
                    loss = loss / (loss.detach() + args.adaptive_eps) ** args.adaptive_p
                (loss.sum() / len(update_idx)).backward()
                info["loss"].append(loss.detach().mean())
                for key, val in extra.items():
                    info[key].append(val.mean())
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            global_step += 1
            step_log = {key: float(torch.stack(v).mean()) for key, v in info.items()}
            step_log["grad_norm"] = float(grad_norm)
            log({"epoch": epoch, **step_log}, global_step)
        train_time = time.time() - tic
        epoch_log = {"epoch": epoch, "rollout_time": rollout_time, "train_time": train_time,
                     "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                     "h_mean": float((T - S).mean()), **{f"calls/{k}": v for k, v in CALLS.snapshot().items()}}
        log(epoch_log, global_step)
        print(f"[epoch {epoch}] loss={step_log['loss']:.3e} grad={step_log['grad_norm']:.3f} "
              f"t_roll={rollout_time:.1f}s t_train={train_time:.1f}s mem={epoch_log['peak_mem_gib']:.1f}GiB "
              f"calls={CALLS.snapshot()}", flush=True)

    run_eval(args.max_epochs)
    save_checkpoint(run_dir, "final", student, optimizer, lora_config, args.max_epochs, global_step, args, rng_state(), best)
    with open(os.path.join(run_dir, "selected.json"), "w") as f:
        json.dump({"select": sampler_name(args.select_steps, args.family), **best}, f, indent=2)
    print(f"selected by validation FID ({args.select_steps}-step): epoch {best['epoch']} (val fid {best['val_fid']:.4f})")
    log_file.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # models
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--teacher-ckpt", default=None, help="Separate teacher backbone; defaults to --ckpt")
    p.add_argument("--teacher-lora", default=TEACHER_LORA)
    p.add_argument("--teacher-ema", action="store_true", help="merge the EMA LoRA weights instead of the raw ones")
    p.add_argument("--feats", default=DEFAULT_FEATS)
    p.add_argument("--reward-eval-config", help="Reward-suite teacher args.json; evaluate its frozen reward on generated student images")
    p.add_argument("--classes", default="0-99", help="the teacher was tuned on classes 0-99")
    p.add_argument("--init-lora", default=None,
                   help="initialise the student's LoRA from this checkpoint (e.g. the teacher's own adapter) instead of "
                        "the identity: tests whether an interface moves a teacher-initialised student away from the teacher")
    p.add_argument("--lora-targets", default=r".*blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)",
                   help="regex of LoRA target modules (default = the teacher's adapter structure)")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    # supervision route and its options
    p.add_argument("--route", choices=ROUTES, required=True,
                   help="source / dest = induced velocity supervision, map_det = deterministic flow-map supervision, "
                        "map_noisy = stochastic flow-map supervision (anchored Gaussian KL), "
                        "vc = decoupled velocity supervision with consistency penalty, diagonal = vc with lambda_c = 0")
    p.add_argument("--family", choices=FAMILIES, default="mf",
                   help="paper row: mf = MeanFlow two-time map (native map rollout, deterministic samplers); cm = sCM "
                        "fixed-endpoint map G = x - t u(x,t,0) (prediction + re-noising rollout and samplers). "
                        "With cm, --route source is the teacher-guided endpoint tangent, map_noisy the endpoint-anchor "
                        "KL, map_det = unweighted endpoint regression; dest / diagonal are rejected (mask)")
    p.add_argument("--rollout-family", choices=FAMILIES, default=None,
                   help="behaviour crossover control: collect states with the other family's native sampler while "
                        "keeping the loss interface of --family (default: same as --family)")
    p.add_argument("--rollout-solver", choices=["native", "velocity_ode"], default="native")
    p.add_argument("--ode-substeps", type=int, default=8, help="Euler substeps per native query interval; acquisition only")
    p.add_argument("--behavior", choices=["student", "teacher", "base"], default="student",
                   help="whose native rollout provides the states: student (on-policy), teacher / base (off-policy)")
    p.add_argument("--grad-rule", choices=["stop_correction", "stop_teacher", "exact"], default="stop_correction",
                   help="source / dest: eq. sgsrc / sgdst (default), keep derivative term, or exact residual gradient "
                        "(through the JVP derivative and, for dest, the teacher input; the JVP direction stays fixed)")
    p.add_argument("--weight-mode", choices=["map_unit", "unit"], default="map_unit",
                   help="source / dest weight: h^2/2 (map-unit, default) or 1 (unweighted velocity residual)")
    p.add_argument("--source-target", choices=["direct", "induced"], default="direct")
    p.add_argument("--source-direction", choices=["student", "teacher"], default="student")
    p.add_argument("--dest-query", choices=["student", "teacher"], default="student")
    p.add_argument("--deriv", choices=["jvp", "fd"], default="jvp")
    p.add_argument("--fd-eta", type=float, default=1e-3)
    p.add_argument("--anchor-eps", type=float, default=0.01, help="anchor length epsilon of the noisy map kernel")
    p.add_argument("--lam", type=float, default=0.4, help="lambda_kernel of the noisy map kernel")
    p.add_argument("--lam-roll", type=float, default=None,
                   help="lambda_roll of the behaviour sampler; default = --lam for mf/map_noisy, 0 for other mf routes, "
                        "1 (exact re-noising) for cm rollouts")
    p.add_argument("--noisy-weight", choices=["raw_kl", "unit_mean", "unweighted"], default="raw_kl")
    p.add_argument("--corr-grad", choices=["detached", "full"], default="detached")
    p.add_argument("--lambda-c", type=float, default=0.0,
                   help="route vc: weight of the student's source-consistency residual next to the unit-weight velocity "
                        "term (0 = velocity-only)")
    p.add_argument("--adaptive-p", type=float, default=0.0,
                   help="MeanFlow-style adaptive weighting: per-sample loss / sg[(loss + eps)^p]; p = 1 normalises "
                        "every sample's gradient and tames the heavy-tailed boundary residuals (0 = off)")
    p.add_argument("--adaptive-eps", type=float, default=1e-3)
    p.add_argument("--query-t-max", type=float, default=1.0,
                   help="boundary ablation: only source states with t <= this value become queries (0.75 drops t = 1)")
    p.add_argument("--s-min", type=float, default=0.0,
                   help="boundary ablation: random intervals draw s ~ U(s_min, t) instead of U(0, t) (native s unchanged)")
    p.add_argument("--p-native", type=float, default=0.5, help="probability that s is the native next node")
    p.add_argument("--diag-frac", type=float, default=0.0, help="fraction of zero-length (s = t) queries")
    # optimisation
    p.add_argument("--rollouts-per-epoch", type=int, default=256)
    p.add_argument("--sample-batch-size", type=int, default=256)
    p.add_argument("--updates-per-epoch", type=int, default=4)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-epochs", type=int, default=300)
    # evaluation / run control
    p.add_argument("--eval-freq", type=int, default=25)
    p.add_argument("--eval-steps", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--eval-legacy5", action="store_true", help="Also evaluate the grid linspace(1, 0.05, 5) followed by 0")
    p.add_argument("--select-steps", type=int, default=4)
    p.add_argument("--eval-per-class", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=1234)
    p.add_argument("--probe-size", type=int, default=256, help="fixed probe trajectories for the diagnostics")
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--save-freq", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for the latest one of this run")
    p.add_argument("--run-root", default=RUN_ROOT)
    p.add_argument("--run-name", required=True)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="flowmap_opd")
    p.add_argument("--wandb-entity", default=None)
    main(p.parse_args())
