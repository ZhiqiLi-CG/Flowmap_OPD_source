"""FlowMap-OPD on AnyFlow SD3.5-Medium: one student LoRA distilled from three task specialists (the SD3.5 FlowMap-GRPO
OCR / PickScore / GenEval EMA adapters, frozen) on the student's own native 5-step rollouts, prompts 1:1:1, each prompt
routed to the teacher of its task. Config: config/sd35_opd.py.

The method is the FLUX three-specialist FlowMap-OPD (flux/scripts/train_meanflow_flux_opd.py, opd_step_loss route
"vc"; flux/flow_grpo/opd.py). Each round the student rolls out 1152 trajectories with its deterministic
native sampler, the visited states are detached, and the first four source states of every trajectory
(train.timestep_fraction 0.8, as there) are supervised over two optimizer steps:
    loss = ||v_S(x, t) - v_T(x, t)||^2 + lambda_c ||u_S(x, t, r) + h sg[d_t u_S + (J_x u_S) v_S] - v_S(x, t)||^2,
v = u(x, t, t) the diagonal of the flow map (unit weight, as diagonal_loss there), h = t - r with r the next native
node w.p. p_native and uniform on (0, t) otherwise (sample_query_intervals, diag_frac 0), the derivative one
forward-mode JVP along (v_S, 1) in (x, t) at fixed r (their direction (v, 1, 1) in (x, t, h)), its output stopped;
u_S and v_S keep their gradients. Rewards are only logged.

Times: SD3.5 sigmas in [0, 1] after the static shift 3 (x_t = (1 - t) x_0 + t eps, x_r = x_t - (t - r) u), the network
gets 1000 t and 1000 r (flow_grpo/anyflow_sd35.anyflow_velocity), exactly as in the GRPO rollouts. The FLUX code works
in its own (dynamically shifted) sigmas the same way, so "uniform on (0, t)" is uniform in the network's sigma in both.

Everything else is the SD3.5 three-reward GRPO run's (scripts/train_sd35.py, imported, not copied): base model, prompt
sets and K-repeat sampler, rollout reward fns (monitoring only here), eval_three_tasks, training-state files, resume,
EMA, optimizer and warmup. Student and teachers are adapters of one PEFT model: "default" = student (trainable, F32),
"teacher_<task>" frozen (F32 copies of the saved EMA weights); a teacher forward switches the active adapter of the
LoRA layers without touching requires_grad, as the FLUX code does.
"""
import contextlib
import datetime
import os
import sys
import time
from collections import defaultdict
from concurrent import futures
from pathlib import Path

import numpy as np
import torch

STUDENT = "default"
# the LoRA layers of the GRPO runs and of the teachers: joint attention and both feed-forwards of every block
LORA_TARGETS = ["attn.to_k", "attn.to_q", "attn.to_v", "attn.to_out.0", "attn.add_k_proj", "attn.add_q_proj",
                "attn.add_v_proj", "attn.to_add_out", "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj",
                "ff_context.net.2"]


def teacher_name(task):
    return f"teacher_{task}"


def _bview(v, x):
    return v.reshape(-1, *([1] * (x.ndim - 1)))


def per_sample_sq(a, b):
    """Mean over the non-batch dims of (a - b)^2 in F32 (the FLUX code's convention)."""
    return ((a.float() - b.float()) ** 2).mean(dim=tuple(range(1, a.ndim)))


# ------------------------------------------------------------------------------------------------- adapters
def lora_config():
    from peft import LoraConfig

    return LoraConfig(r=64, lora_alpha=128, init_lora_weights="gaussian", target_modules=list(LORA_TARGETS))


def adapter_params(model, name):
    return [(n, p) for n, p in model.named_parameters() if f".{name}." in n]


@torch.no_grad()
def load_adapter_f32(model, name, lora_dir):
    """Adapter `name` <- lora_dir/adapter_model.safetensors into F32 tensors (peft 0.10 creates BF16 LoRA weights; the
    OCR / PickScore teachers were trained and saved in F32, GenEval in BF16). Returns (tensors, float64 checksum)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(os.path.join(lora_dir, "adapter_model.safetensors"))
    params = adapter_params(model, name)
    for _, p in params:
        p.data = p.data.to(torch.float32)
    result = set_peft_model_state_dict(model, state, adapter_name=name)
    unexpected = getattr(result, "unexpected_keys", [])
    if unexpected or len(state) != len(params):
        raise ValueError(f"{lora_dir}: {len(state)} tensors for {len(params)} weights of adapter {name}, "
                         f"unexpected {unexpected[:4]}")
    loaded = sum(float(p.double().sum()) for _, p in params)
    stored = sum(float(v.double().sum()) for v in state.values())
    if abs(loaded - stored) > 1e-6 * max(1.0, abs(stored)):
        raise ValueError(f"{lora_dir}: loaded checksum {loaded} != stored {stored}")
    return len(params), loaded


def switch_adapter(model, name):
    """Active adapter of every LoRA layer, without touching requires_grad (PeftModel.set_adapter would); FLUX
    flow_grpo/opd.py _switch_active."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            if name not in module.lora_A:
                raise KeyError(f"adapter {name!r} missing on {type(module).__name__}")
            module._active_adapter = [name]
    model.active_adapter = name
    model.base_model.active_adapter = name


@contextlib.contextmanager
def teacher_forward(model, task):
    switch_adapter(model, teacher_name(task))
    try:
        with torch.no_grad():
            yield
    finally:
        switch_adapter(model, STUDENT)


# --------------------------------------------------------------------------------------------- OPD terms
def teacher_velocity(peft, cond, x, t, task_ids, tasks):
    """v_T(x, t) = u_T(x, t, t) of each sample's own task teacher (FLUX apply_routed), F32, no gradient."""
    from flow_grpo.anyflow_sd35 import anyflow_velocity

    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    for tid in torch.unique(task_ids).tolist():
        idx = torch.nonzero(task_ids == tid).flatten()
        with teacher_forward(peft, tasks[tid]):
            out[idx] = anyflow_velocity(peft, x[idx], t[idx], t[idx], cond[0][idx], cond[1][idx])
    return out


def query_intervals(t, h_native, p_native):
    """FLUX flow_grpo/opd.py sample_query_intervals with diag_frac 0: h = the native interval w.p. p_native, else
    u t with u ~ U(0, 1), i.e. r = t - h uniform on (0, t) in the sigma the network sees. [B] sigma tensors."""
    u2 = torch.rand(t.shape, device=t.device)
    u3 = torch.rand(t.shape, device=t.device)
    native = u2 < p_native
    return torch.where(native, h_native, u3 * t), native


@contextlib.contextmanager
def math_sdpa():
    """Flash / memory-efficient attention have no forward-mode AD rule; the composite math path has."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # torch 2.1 (the GenEval environment)
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            yield
        return
    with sdpa_kernel(SDPBackend.MATH):
        yield


def dudt_along_v(peft, cond, x, t, r, v):
    """d/ds u(x + s v, t + s, r) at s = 0 = d_t u + (J_x u) v of the active adapter, one forward-mode JVP, no gradient
    (FLUX directional_derivative with direction (v, 1, 1) in (x, t, h = t - r): r fixed). Under no_grad diffusers skips
    activation checkpointing (torch.utils.checkpoint has no forward-AD rule)."""
    from flow_grpo.anyflow_sd35 import anyflow_velocity

    x = x.detach().float().contiguous()
    t = t.detach().float().contiguous().clone()   # expanded (stride-0) views break forward-mode AD
    r = r.detach().float().contiguous().clone()

    def u(x_, t_):
        return anyflow_velocity(peft, x_, t_, r, *cond)

    with torch.no_grad(), math_sdpa():
        _, d = torch.func.jvp(u, (x, t), (v.detach().float().contiguous(), torch.ones_like(t)))
    return d.float()


def opd_loss(transformer, peft, sample, j, tasks, opd):
    """Per-micro-batch FlowMap-OPD loss at the visited states of transition j (FLUX opd_step_loss, route vc).
    transformer: the DDP-wrapped student for the two differentiable forwards (one batched call); peft: the same
    model unwrapped, for the frozen teacher forwards and the stopped JVP."""
    from flow_grpo.anyflow_sd35 import anyflow_velocity

    x = sample["latents"][:, j]
    t = sample["t_sigmas"][:, j].float()
    r_native = sample["r_sigmas"][:, j].float()
    cond = (sample["prompt_embeds"], sample["pooled_prompt_embeds"])
    lam_c = float(opd.lambda_c)
    v_t = teacher_velocity(peft, cond, x, t, sample["task_ids"], tasks)
    out = {}
    if lam_c > 0:
        h, native = query_intervals(t, torch.clamp(t - r_native, min=0.0), float(opd.p_native))
        r = t - h
        # v_S = u_S(x, t, t) and u_S(x, t, r) in one student forward (both keep their gradients)
        both = anyflow_velocity(transformer, torch.cat([x, x]), torch.cat([t, t]), torch.cat([t, r]),
                                torch.cat([cond[0], cond[0]]), torch.cat([cond[1], cond[1]]))
        v_s, u_s = both.chunk(2)
        d = dudt_along_v(peft, cond, x, t, r, v_s.detach())
        cons = per_sample_sq(u_s + _bview(h, u_s) * d, v_s)
        out.update(r=r.detach(), native=native, h=h.detach(), jvp_rms=d.pow(2).mean().sqrt().detach())
    else:
        v_s = anyflow_velocity(transformer, x, t, t, *cond)
        cons = torch.zeros(x.shape[0], device=x.device)
    vel = per_sample_sq(v_s, v_t)
    loss = (vel + lam_c * cons).mean()
    out.update(vel=vel.detach(), cons=cons.detach(), t=t.detach())
    return loss, out


# ------------------------------------------------------------------------------------------------ training
def load_pipeline(config, accelerator):
    """train_sd35.main's model setup: SD3.5-Medium (BF16, VAE FP32), the two AnyFlow LoRAs folded in, frozen."""
    from diffusers import StableDiffusion3Pipeline

    pipeline = StableDiffusion3Pipeline.from_pretrained(config.pretrained.model, torch_dtype=torch.bfloat16)
    pipeline.vae.to(dtype=torch.float32)
    base.anyflow_sd35_transformer(pipeline.transformer, list(config.pretrained.anyflow_loras))
    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    pipeline.vae.requires_grad_(False)
    for text_encoder in text_encoders:
        text_encoder.requires_grad_(False)
        text_encoder.eval()
    pipeline.transformer.requires_grad_(False)
    pipeline.vae.eval()
    if accelerator.is_main_process:
        base.log_flowmap_schedule(config, pipeline)
    pipeline.vae.to(accelerator.device)
    for text_encoder in text_encoders:
        text_encoder.to(accelerator.device)
    pipeline.transformer.to(accelerator.device)
    return pipeline


def build_model(pipeline, config, resume_root):
    """Student adapter (fresh as in the GRPO runs: gaussian A, B = 0, cast to F32; or the resume checkpoint's raw
    LoRA) plus one frozen F32 adapter per teacher; only the student's LoRA weights train."""
    from peft import get_peft_model

    peft = get_peft_model(pipeline.transformer, lora_config())
    for task in config.opd.tasks:
        peft.add_adapter(teacher_name(task), lora_config())
    # peft 0.10 casts every adapter of a layer to the base layer's dtype (BF16) whenever an adapter is added, so the
    # F32 cast (train.lora_float32 of the GRPO runs) comes after all adds
    for n, p in peft.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(torch.float32)
    if resume_root is not None:
        load_adapter_f32(peft, STUDENT, Path(resume_root) / "lora")
    teachers = {task: (config.opd.teachers[task], *load_adapter_f32(peft, teacher_name(task), config.opd.teachers[task]))
                for task in config.opd.tasks}
    switch_adapter(peft, STUDENT)
    for n, p in peft.named_parameters():
        p.requires_grad_(f".{STUDENT}." in n and "lora_" in n)
    dtypes = {str(p.dtype) for n, p in peft.named_parameters() if "lora_" in n}
    if dtypes != {"torch.float32"}:
        raise RuntimeError(f"LoRA weights not all F32: {dtypes}")
    for task, (path, n, checksum) in teachers.items():  # unchanged by everything after its load
        now = sum(float(p.double().sum()) for _, p in adapter_params(peft, teacher_name(task)))
        if abs(now - checksum) > 1e-6 * max(1.0, abs(checksum)):
            raise RuntimeError(f"teacher {task} changed after loading: {checksum} -> {now}")
    if config.activation_checkpointing:
        peft.get_base_model().enable_gradient_checkpointing()
    pipeline.transformer = peft
    return peft, teachers


@torch.no_grad()
def adapter_check(peft, pipeline, config, tasks, device):
    """Each teacher changes the output, and switching back restores the student exactly (one state, t = 0.768)."""
    from flow_grpo.anyflow_sd35 import anyflow_velocity

    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn((1, *base.latent_shape(config, pipeline)), generator=gen, device=device)
    cond = base.compute_text_embeddings(['A sign that says "Hello World" on a wooden fence'], pipeline, config, device)
    t = torch.full((1,), 0.768, device=device)
    u0 = anyflow_velocity(peft, x, t, t, *cond)
    out = {}
    for task in tasks:
        with teacher_forward(peft, task):
            out[task] = anyflow_velocity(peft, x, t, t, *cond)
    u1 = anyflow_velocity(peft, x, t, t, *cond)
    diffs = {f"student_vs_{k}": float(per_sample_sq(u0, v)) for k, v in out.items()}
    diffs.update({f"{a}_vs_{b}": float(per_sample_sq(out[a], out[b])) for i, a in enumerate(tasks) for b in tasks[i + 1:]})
    if not torch.equal(u0, u1) or min(diffs.values()) <= 0:
        raise RuntimeError(f"adapter switching check failed: {diffs}, restore exact {torch.equal(u0, u1)}")
    return diffs


def save_ckpt(config, transformer, peft, optimizer, epoch, global_step, accelerator, ema, params):
    """train_sd35.save_ckpt with only the student adapter saved (save_pretrained would write the teachers too)."""
    root = os.path.join(config.save_dir, "checkpoints", f"checkpoint-{global_step}")
    os.makedirs(os.path.join(root, "lora"), exist_ok=True)
    if accelerator.is_main_process:
        peft.save_pretrained(os.path.join(root, "lora"), selected_adapters=[STUDENT])
        if config.train.ema:
            ema.copy_ema_to(params, store_temp=True)
            try:
                peft.save_pretrained(os.path.join(root, "lora_ema"), selected_adapters=[STUDENT])
            finally:
                ema.copy_temp_to(params)
    accelerator.wait_for_everyone()
    base.save_training_state(root, optimizer, epoch, global_step, accelerator, ema, config)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        base.prune_checkpoints(config.save_dir, config.num_checkpoint_limit, config)
    return root


def monitor_rewards(eval_reward_fns, images, prompts, metadata, task_ids, tasks):
    """Rollout rewards for logging only, with the eval scorers (no second copy of the models): each task's reward on
    its own prompts, PickScore on all; NaN where a reward does not apply."""
    n = len(prompts)
    out = {}
    for key in tasks:
        idx = list(range(n)) if key == "pickscore" else [i for i in range(n) if tasks[task_ids[i]] == key]
        vals = np.full(n, np.nan, dtype=np.float32)
        if idx:
            scores = eval_reward_fns[key](images[idx], [prompts[i] for i in idx], [metadata[i] for i in idx],
                                          only_strict=True)
            vals[idx] = np.asarray(scores[key], dtype=np.float32)
        out[key] = vals
    return out


def query_summary(t_all, r_all, native_all, nodes):
    """Per native source node: count, native share, r quantiles, and the deciles of r / t over the uniform draws."""
    lines, scalars = [], {}
    for j, tj in enumerate(nodes):
        sel = torch.isclose(t_all, torch.tensor(float(tj)), atol=1e-6)
        if not sel.any():
            continue
        t, r, nat = t_all[sel], r_all[sel], native_all[sel]
        q = torch.quantile(r, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])).tolist()
        uni = (r[~nat] / t[~nat]).clamp(0, 1 - 1e-6)
        hist = torch.bincount((uni * 10).long(), minlength=10).tolist() if uni.numel() else []
        native_r = r[nat].unique().tolist()
        lines.append(f"t={tj:.4f}: n {int(sel.sum())}, native {float(nat.float().mean()):.3f} (r {native_r}), "
                     f"r q05/25/50/75/95 {' '.join(f'{v:.3f}' for v in q)}, uniform r/t deciles {hist}")
        scalars[f"query_native_frac_t{j}"] = float(nat.float().mean())
        scalars[f"query_r_median_t{j}"] = q[2]
    return lines, scalars


def main(_):
    import wandb
    from accelerate import Accelerator
    from accelerate.utils import ProjectConfiguration, set_seed
    from torch.utils.data import DataLoader, Subset

    from flow_grpo.anyflow_sd35 import anyflow_flowmap_times
    from flow_grpo.ema import EMAModuleWrapper
    from flow_grpo.prompt_mix import ThreeTaskPromptDataset, prompt_task

    config = base.FLAGS.config
    opd = config.opd
    tasks = list(opd.tasks)
    logger, tqdm = base.logger, base.tqdm
    config.run_name = config.run_name + "_" + datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if config.prompt_fn != "three_tasks":
        raise ValueError("this trainer runs the three-task prompt mix (prompt_fn three_tasks)")
    if config.sample.flowmap_post_sde_noise_level != 0.0:
        raise ValueError("FlowMap-OPD collects states with the deterministic native sampler (rollout noise 0)")
    n_train = int(config.sample.num_steps * config.train.timestep_fraction)
    nb, bs = config.sample.num_batches_per_epoch, config.train.batch_size
    n_local = config.sample.train_batch_size * nb
    if n_local % bs:
        raise ValueError("sample.train_batch_size * sample.num_batches_per_epoch must be a multiple of train.batch_size")
    n_micro = n_local // bs
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        project_config=ProjectConfiguration(project_dir=os.path.join(config.logdir, config.run_name),
                                            automatic_checkpoint_naming=True, total_limit=config.num_checkpoint_limit),
        # gradient_accumulation_steps micro-batches x n_train transitions per optimizer step (train_sd35)
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * n_train,
    )
    if accelerator.is_main_process:
        os.environ["WANDB_DISABLE_GIT"] = "true"
        wandb.init(project="flow_grpo", name=config.run_name, config=config.to_dict())

    def say(message):
        # print, not the logger: loading the reward scorers (PaddleOCR, mmcv) silences INFO logging
        if accelerator.is_main_process:
            print(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {message}", flush=True)

    logger.info(f"\n{config}")
    resume_root = base.validate_resume_checkpoint(base.resolve_resume_checkpoint(config.resume_from),
                                                  config.train.lora_path, require_lora=True)
    base.validate_num_processes(config, accelerator.num_processes)
    if config.sample.guidance_scale != 1.0:
        raise ValueError("AnyFlow SD3.5 samples CFG-free; sample.guidance_scale must be 1.0")
    set_seed(config.seed, device_specific=True)
    # the GRPO runs' attention kernels (Flash + math) for every forward but the JVP (math only, see math_sdpa)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    device = accelerator.device

    pipeline = load_pipeline(config, accelerator)
    peft, teachers = build_model(pipeline, config, resume_root)
    for task, (path, n, checksum) in teachers.items():
        say(f"teacher[{task}]: {path} (step {Path(path).parent.name.split('-')[-1]}, {n} tensors, checksum {checksum:.6f})")
    student_params = [p for p in peft.parameters() if p.requires_grad]
    say(f"student: {len(student_params)} tensors, {sum(p.numel() for p in student_params) / 1e6:.2f} M params, "
        f"dtypes {sorted({str(p.dtype) for p in student_params})}, resume {resume_root}")
    say(f"adapter check (MSE of v at one state): {adapter_check(peft, pipeline, config, tasks, device)}")
    optimizer = torch.optim.AdamW(student_params, lr=config.train.learning_rate,
                                  betas=(config.train.adam_beta1, config.train.adam_beta2),
                                  weight_decay=config.train.adam_weight_decay, eps=config.train.adam_epsilon)

    mix = config.train_prompt_mix
    train_dataset = ThreeTaskPromptDataset(mix.ocr_dataset, mix.pickscore_dataset, mix.geneval_dataset,
                                           seed=int(mix.seed))
    say(f"training prompts: {train_dataset.composition()}")
    train_sampler = base.DistributedKRepeatSampler(
        dataset=train_dataset, batch_size=config.sample.train_batch_size, k=config.sample.num_image_per_prompt,
        num_replicas=accelerator.num_processes, rank=accelerator.process_index, seed=42)
    train_dataloader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=0,
                                  collate_fn=ThreeTaskPromptDataset.collate_fn)
    test_sets = {"ocr": base.TextPromptDataset(mix.ocr_dataset, "test"),
                 "pickscore": base.TextPromptDataset(mix.pickscore_dataset, "test"),
                 "geneval": base.GenevalPromptDataset(mix.geneval_dataset, "test")}
    limit = int(getattr(config, "eval_limit", 0) or 0)
    eval_dataloaders = {
        task: DataLoader(Subset(ds, range(min(limit, len(ds)))) if limit > 0 else ds,
                         batch_size=config.eval_batch_sizes[task], collate_fn=ThreeTaskPromptDataset.collate_fn,
                         shuffle=False, num_workers=8)
        for task, ds in test_sets.items()
    }
    reward_device = device
    if reward_device.type == "cuda" and reward_device.index is None:
        reward_device = torch.device("cuda", torch.cuda.current_device())
    # the eval scorers; on rollouts they only feed the logs (FLUX OPD: rewards never enter the update)
    _, eval_reward_fns = base.build_three_reward_fns(config, reward_device)

    transformer, optimizer, train_dataloader = accelerator.prepare(peft, optimizer, train_dataloader)
    eval_dataloaders = {task: accelerator.prepare(dl) for task, dl in eval_dataloaders.items()}
    ema = EMAModuleWrapper(student_params, decay=0.9, update_step_interval=8, device=device)
    epoch = global_step = 0
    if resume_root is not None:
        epoch, global_step = base.load_training_state(resume_root, optimizer, accelerator, ema, config)
        say(f"resumed {resume_root}: epoch {epoch}, step {global_step}")
    executor = futures.ThreadPoolExecutor(max_workers=1)   # the scorers are shared, stateful objects

    nodes = anyflow_flowmap_times(pipeline.scheduler, config.sample.num_steps, torch.device("cpu"), config.sample)
    native = torch.cat([nodes["t_sigmas"], nodes["r_sigmas"][-1:]]).tolist()
    say(f"native nodes (sigma, static shift {pipeline.scheduler.config.get('shift')}, terminal base sigma "
        f"{config.sample.flowmap_terminal_base_sigma}): {' '.join(f'{s:.6f}' for s in native)}; supervised source "
        f"nodes {' '.join(f'{s:.6f}' for s in native[:n_train])}")
    world, rank = accelerator.num_processes, accelerator.process_index
    say(f"***** {world * n_local} rollouts per round ({world} ranks x {config.sample.train_batch_size} x {nb}, "
        f"K {config.sample.num_image_per_prompt}), {n_micro} micro-batches of {bs} x {n_train} transitions, "
        f"{config.train.gradient_accumulation_steps * n_train} micro-steps per optimizer step; lambda_c "
        f"{opd.lambda_c}, p_native {opd.p_native}, lr {config.train.learning_rate} (warmup "
        f"{config.train.get('lr_warmup_steps', 0)})")
    train_iter = iter(train_dataloader)
    skip_hooks = resume_root is not None
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    stop = False

    while True:
        #################### EVAL / SAVE ####################
        pipeline.transformer.eval()
        if (not skip_hooks and base.should_run_full_eval(config, epoch, global_step)
                and not (epoch == 0 and config.skip_initial_eval)):
            start = time.time()
            for prefix, use_ema in base.full_eval_passes(config):
                base.eval_three_tasks(pipeline, eval_dataloaders, eval_reward_fns, config, accelerator, global_step,
                                      epoch, ema, student_params, use_ema, prefix)
            say(f"eval at step {global_step}: {time.time() - start:.0f} s")
        if not skip_hooks and base.should_save_checkpoint(config, epoch, global_step):
            root = save_ckpt(config, transformer, peft, optimizer, epoch, global_step, accelerator, ema, student_params)
            say(f"saved {root}")
        skip_hooks = False
        if stop or (max_train_steps > 0 and global_step >= max_train_steps):
            break

        #################### ROLLOUT (student, native deterministic sampler) ####################
        start = time.time()
        rollouts, pending = [], []
        for i in tqdm(range(nb), desc=f"Epoch {epoch}: sampling", disable=not accelerator.is_local_main_process,
                      position=0):
            train_sampler.set_epoch(epoch * nb + i)
            prompts, metadata = next(train_iter)
            embeds = base.compute_text_embeddings(prompts, pipeline, config, device)
            with torch.no_grad():
                images, latents, _, times = base.generate_images(pipeline, embeds, config, config.sample.num_steps,
                                                                 config.sample.flowmap_post_sde_noise_level)
            n = len(prompts)
            task_ids = torch.as_tensor([tasks.index(prompt_task(m)) for m in metadata], device=device)
            rollouts.append({
                "latents": latents[:, :n_train].contiguous(),          # detached visited states x_{t_j}
                "t_sigmas": times["t_sigmas"][:n_train].to(device).repeat(n, 1),
                "r_sigmas": times["r_sigmas"][:n_train].to(device).repeat(n, 1),
                "prompt_embeds": embeds[0], "pooled_prompt_embeds": embeds[1], "task_ids": task_ids,
            })
            # scored in the background while the student trains; collected after the round
            pending.append((executor.submit(monitor_rewards, eval_reward_fns, images, prompts, metadata,
                                            task_ids.tolist(), tasks), task_ids))
            time.sleep(0)
        if epoch % 10 == 0 and accelerator.is_main_process:
            wandb.log({"images": base.wandb_images(images, [f"{p:.100}" for p in prompts])}, step=global_step)
        del images
        samples = {k: torch.cat([s[k] for s in rollouts]) for k in rollouts[0]}
        del rollouts
        perm = torch.randperm(n_local, device=device)
        samples = {k: v[perm] for k, v in samples.items()}
        rollout_s = time.time() - start

        #################### TRAINING (several updates per buffer) ####################
        pipeline.transformer.train()
        info, queries = defaultdict(list), defaultdict(list)
        task_sum = torch.zeros(len(tasks), device=device)
        task_cnt = torch.zeros(len(tasks), device=device)
        step_start = time.time()
        for b in tqdm(range(n_micro), desc=f"Epoch {epoch}: training", disable=not accelerator.is_local_main_process,
                      position=0):
            sample = {k: v[b * bs:(b + 1) * bs] for k, v in samples.items()}
            for j in range(n_train):
                with accelerator.accumulate(transformer):
                    loss, terms = opd_loss(transformer, peft, sample, j, tasks, opd)
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        norm = accelerator.clip_grad_norm_(transformer.parameters(), config.train.max_grad_norm)
                        info["grad_norm"].append(torch.as_tensor(norm, device=device).float())
                        for group in optimizer.param_groups:
                            group["lr"] = base.warmup_lr(config, global_step)
                    optimizer.step()
                    optimizer.zero_grad()
                info["loss"].append(loss.detach().float())
                info["loss_vel"].append(terms["vel"].mean())
                info["loss_cons"].append(terms["cons"].mean())        # unweighted residual; loss = vel + lambda_c cons
                info[f"loss_vel_t{j}"].append(terms["vel"].mean())
                info[f"loss_cons_t{j}"].append(terms["cons"].mean())
                for tid in range(len(tasks)):
                    sel = sample["task_ids"] == tid
                    task_sum[tid] += terms["vel"][sel].sum()
                    task_cnt[tid] += sel.sum()
                if "r" in terms:
                    info["query_h_mean"].append(terms["h"].mean())
                    info["query_native_frac"].append(terms["native"].float().mean())
                    info["jvp_rms"].append(terms["jvp_rms"])
                    for key in ("t", "r", "native"):
                        queries[key].append(terms[key])
                if accelerator.sync_gradients:
                    log = accelerator.reduce({k: torch.stack(v).mean() for k, v in info.items()}, reduction="mean")
                    sums = accelerator.reduce(torch.stack([task_sum, task_cnt]), reduction="sum")
                    log = {k: float(v) for k, v in log.items()}
                    for tid, task in enumerate(tasks):
                        if sums[1, tid] > 0:
                            log[f"loss_vel_{task}"] = float(sums[0, tid] / sums[1, tid])
                    train_s = time.time() - step_start
                    log.update({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "time_rollout_s": rollout_s,
                                "time_update_s": train_s,
                                "max_mem_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30})
                    say(f"step {global_step}: " + ", ".join(f"{k} {v:.4g}" for k, v in sorted(log.items())))
                    if accelerator.is_main_process:
                        wandb.log(log, step=global_step)
                    global_step += 1
                    info = defaultdict(list)
                    task_sum.zero_()
                    task_cnt.zero_()
                    step_start = time.time()
                    if base.should_update_ema(config, accelerator):
                        ema.step(student_params, base.ema_optimization_index(global_step))
                    if max_train_steps > 0 and global_step >= max_train_steps:
                        stop = True
                        break
            if stop:
                break
        del samples

        #################### MONITORING: rollout rewards, (t, r) queries ####################
        start = time.time()
        results = [(fut.result(), tids) for fut, tids in pending]
        reward_wait_s = time.time() - start
        tids = accelerator.gather(torch.cat([t for _, t in results]))
        reward_log = {"time_reward_wait_s": reward_wait_s}
        for tid, task in enumerate(tasks):
            vals = accelerator.gather(torch.as_tensor(np.concatenate([res[task] for res, _ in results]),
                                                      device=device).float())
            sel = (tids == tid) & torch.isfinite(vals)
            if sel.any():
                reward_log[f"reward_{task}_on_{task}_prompts"] = float(vals[sel].mean())
            if task == "pickscore":
                reward_log["reward_pickscore_all"] = float(vals[torch.isfinite(vals)].mean())
            reward_log[f"task_frac_{task}"] = float((tids == tid).float().mean())
        if queries:
            q = {k: accelerator.gather(torch.cat(v).float()).cpu() for k, v in queries.items()}
            lines, scalars = query_summary(q["t"], q["r"], q["native"].bool(), native[:n_train])
            reward_log.update(scalars)
            say(f"round {epoch} (t, r) queries, {q['t'].numel()} draws:\n  " + "\n  ".join(lines))
        say(f"round {epoch} rollout rewards: " + ", ".join(f"{k} {v:.4g}" for k, v in sorted(reward_log.items())))
        if accelerator.is_main_process:
            wandb.log({"epoch": epoch, **reward_log}, step=global_step)
        epoch += 1
    executor.shutdown(wait=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from absl import app

    import train_sd35 as base  # noqa: E402  (defines --config; puts the repo on sys.path)

    app.run(main)
