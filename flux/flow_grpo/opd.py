"""FlowMap-OPD on top of the Flow-Map GRPO MeanFlow trainer.

The optimisation kernel is the trainer's own `post_flow_sde` transition (Flow-Map GRPO's local anchor with
epsilon = h and lambda = the rollout noise level). For a source state x_t the student and the frozen teacher each
define a Gaussian transition N(mean_i, std^2 I) with the same std, so the on-policy distillation loss per transition is
the Gaussian KL
    KL(K_S || K_T) = ||mean_S - mean_T||^2 / (2 std^2)            (paper eq. kl)
where mean_i = x_r^i - h a^2/(1-r) (x_r^i + (1-r) v_i(x_r^i, r)),  x_r^i = x_t - (t-r) u_i(x_t, r, t):
each model's own map destination and its own instantaneous velocity there. `std` is shared by construction.

The teacher is the GRPO-trained LoRA loaded as a second adapter ("teacher") on the same PeftModel; switching adapters
for the teacher forward touches only the layers' active-adapter attribute, never `requires_grad`, so the DDP-wrapped
student adapter is unaffected.
"""
import contextlib

import torch
from peft.tuners.tuners_utils import BaseTunerLayer

TEACHER_ADAPTER = "teacher"
STUDENT_ADAPTER = "default"


def _peft(transformer):
    return transformer.module if hasattr(transformer, "module") else transformer


def load_teacher_adapter(peft_transformer, teacher_lora_path):
    """Attach the frozen teacher LoRA next to the trainable student adapter and make the student active again."""
    peft_transformer.load_adapter(teacher_lora_path, adapter_name=TEACHER_ADAPTER, is_trainable=False)
    peft_transformer.set_adapter(STUDENT_ADAPTER)
    freeze_teacher(peft_transformer)
    n_teacher = sum(p.numel() for n, p in peft_transformer.named_parameters() if f".{TEACHER_ADAPTER}." in n)
    if n_teacher == 0:
        raise RuntimeError("teacher adapter has no parameters; check the LoRA path")
    return n_teacher


def freeze_teacher(peft_transformer):
    for name, param in peft_transformer.named_parameters():
        if f".{TEACHER_ADAPTER}." in name or f".{TEACHER_ADAPTER}_" in name:
            param.requires_grad_(False)


def teacher_adapter_name(task):
    return f"{TEACHER_ADAPTER}_{task}"


def load_teacher_adapters(peft_transformer, teacher_paths):
    """Three-specialist consolidation (paper Sec. 7.4): attach one frozen adapter per task next to the trainable
    student adapter ("teacher_<task>"), make the student active again. Returns {task: n_params}."""
    counts = {}
    for task, path in teacher_paths.items():
        name = teacher_adapter_name(task)
        peft_transformer.load_adapter(path, adapter_name=name, is_trainable=False)
        counts[task] = sum(p.numel() for n, p in peft_transformer.named_parameters() if f".{name}." in n)
        if counts[task] == 0:
            raise RuntimeError(f"teacher adapter {name!r} has no parameters; check {path}")
    peft_transformer.set_adapter(STUDENT_ADAPTER)
    freeze_teacher(peft_transformer)
    return counts


def _switch_active(peft_transformer, adapter_name):
    """Set the active adapter on every LoRA layer WITHOUT touching requires_grad (unlike PeftModel.set_adapter)."""
    for module in peft_transformer.modules():
        if isinstance(module, BaseTunerLayer):
            if adapter_name not in module.lora_A:  # a layer without this adapter would silently fall back
                raise KeyError(f"adapter {adapter_name!r} missing on {type(module).__name__}")
            module._active_adapter = [adapter_name]
    peft_transformer.active_adapter = adapter_name
    peft_transformer.base_model.active_adapter = adapter_name


@contextlib.contextmanager
def teacher_forward(transformer, adapter_name=TEACHER_ADAPTER):
    """Inside this block every transformer call uses the frozen teacher adapter, without gradients."""
    peft_transformer = _peft(transformer)
    _switch_active(peft_transformer, adapter_name)
    try:
        with torch.no_grad():
            yield
    finally:
        _switch_active(peft_transformer, STUDENT_ADAPTER)


def opd_transition_loss(mean_student, mean_teacher, std, weight_mode="raw_kl"):
    """Per-sample Gaussian KL between the student's and the teacher's post-flow SDE transitions (shared std).
    Squared norms are means over the non-batch dims (the trainer's kl_loss convention); `std` broadcasts as (B,1,1).
    weight_mode: raw_kl = 1/(2 std^2) (paper eq. kl); unweighted = 1/2 ||mean_S - mean_T||^2."""
    d2 = ((mean_student.float() - mean_teacher.detach().float()) ** 2).mean(dim=tuple(range(1, mean_student.ndim)), keepdim=True)
    if weight_mode == "raw_kl":
        loss = d2 / (2 * std.float() ** 2)
    elif weight_mode == "unweighted":
        loss = 0.5 * d2
    else:
        raise ValueError(f"unknown weight_mode {weight_mode!r}")
    return loss.reshape(loss.shape[0])


def compute_diagonal_velocity(transformer, pipeline, sample, j, guidance_scale):
    """Instantaneous (diagonal) velocity v_hat(x_t, t) = u(x_t, t, t) of the currently active adapter at the source
    state of transition j: the MeanFlow network called with target time = source time (timestep2 = 0).
    Mirrors meanflow_compute_log_prob's handling of the batch/time tensors."""
    from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_transformer_forward

    latents = sample["latents"][:, j]
    batch_size = latents.shape[0]
    t_sigma = sample["t_sigmas"]
    t_sigma = t_sigma[j].expand(batch_size) if t_sigma.ndim == 1 else t_sigma[:, j]
    transformer_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    if transformer_config.guidance_embeds:
        guidance = torch.full([batch_size], guidance_scale, device=latents.device, dtype=torch.float32).to(latents.dtype)
    else:
        guidance = None
    return meanflow_transformer_forward(
        transformer, latents, t_sigma, t_sigma, guidance, sample["prompt_embeds"], sample["pooled_prompt_embeds"],
        sample["text_ids"], sample["image_ids"],
    )


def diagonal_loss(v_student, v_teacher):
    """Per-sample ||v_hat_S - v_hat_T||^2 (mean over the non-batch dims; unit weight)."""
    d2 = ((v_student.float() - v_teacher.detach().float()) ** 2).mean(dim=tuple(range(1, v_student.ndim)))
    return d2


# ------------------------------------------------------------------------------------------ generic query forward
def _guidance_for(transformer, batch_size, guidance_scale, device, dtype):
    transformer_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    if transformer_config.guidance_embeds:
        return torch.full([batch_size], guidance_scale, device=device, dtype=torch.float32).to(dtype)
    return None


def model_u(transformer, sample, x, t, h, guidance_scale):
    """Average velocity u(x, t, h) of the active adapter with the sample's conditioning; t, h are [B] sigma tensors.
    The network receives timestep = t and timestep2 = h (= t - r), exactly like the rollout / log-prob code."""
    from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_transformer_forward

    guidance = _guidance_for(transformer, x.shape[0], guidance_scale, x.device, x.dtype)
    return meanflow_transformer_forward(
        transformer, x, t, t - h, guidance, sample["prompt_embeds"], sample["pooled_prompt_embeds"],
        sample["text_ids"], sample["image_ids"],
    )


def source_time(sample, j):
    """(t_j, native h_j = t_j - r_j) of transition j as [B] tensors."""
    batch_size = sample["latents"].shape[0]
    t = sample["t_sigmas"]; t = t[j].expand(batch_size) if t.ndim == 1 else t[:, j]
    r = sample["r_sigmas"]; r = r[j].expand(batch_size) if r.ndim == 1 else r[:, j]
    return t.float(), torch.clamp(t - r, min=0.0).float()


def sample_query_intervals(t, h_native, diag_frac, p_native, generator=None):
    """Paper Sec. 7.1 'Time queries': conditional on a source time t, the interval end r is the next rollout node with
    probability p_native and uniform on (0, t) otherwise; `diag_frac` of the queries are replaced by diagonal anchors
    h = 0 (source-induced recipe). Returns h ([B], sigma units); s = t - h."""
    u1 = torch.rand(t.shape, device=t.device, generator=generator)
    u2 = torch.rand(t.shape, device=t.device, generator=generator)
    u3 = torch.rand(t.shape, device=t.device, generator=generator)
    h = torch.where(u2 < p_native, h_native, u3 * t)
    h = torch.where(u1 < diag_frac, torch.zeros_like(h), h)
    return h


@contextlib.contextmanager
def _no_activation_checkpointing(transformer):
    """torch.utils.checkpoint has no forward-mode AD rule: switch it off around a JVP (which runs under no_grad)."""
    mods = [m for m in _peft(transformer).modules() if getattr(m, "gradient_checkpointing", False)]
    for m in mods:
        m.gradient_checkpointing = False
    try:
        yield
    finally:
        for m in mods:
            m.gradient_checkpointing = True


@contextlib.contextmanager
def _math_sdpa():
    """Flash / memory-efficient attention kernels have no JVP rule; use the composite math path."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        yield


def directional_derivative(transformer, sample, x, t, h, direction, guidance_scale, method="jvp", eta=1e-3):
    """Same-point directional derivative of u at (x, t, h) along `direction` in (x, t, h) coordinates
    (paper App. 'Exact and stopped-JVP updates'): source = (v_hat, 1, 1) [d_t u + J_x u v_hat], destination = (0, 0, -1)
    [d_s u = -d_h u]. Always detached (stopped JVP); forward-mode AD needs no activation memory, so checkpointing and
    fused attention are switched off only inside this call. method="fd": one-sided finite difference with one extra
    forward, the step signed inward at the t = 1 boundary."""
    tx, tt, th = direction
    x, t, h = x.contiguous(), t.contiguous().clone(), h.contiguous().clone()  # expanded (stride-0) views break forward-mode AD
    tx = tx.detach().to(x.dtype) if torch.is_tensor(tx) else torch.full_like(x, float(tx))
    tt = torch.full_like(t, float(tt)) if not torch.is_tensor(tt) else tt.to(t.dtype)
    th = torch.full_like(h, float(th)) if not torch.is_tensor(th) else th.to(h.dtype)
    x = x.detach()

    def f(x_, t_, h_):
        return model_u(transformer, sample, x_, t_, h_, guidance_scale)

    # bf16 weights: forward-mode AD returns float32 tangents from layer norms, which then hit bf16 matmuls; autocast casts
    # them back at every matmul (the LoRA trainer itself runs the plain forwards without autocast, so enable it here only
    # for half-precision weights; the fp32 test path stays exact).
    wdtype = next(_peft(transformer).parameters()).dtype
    amp = torch.autocast("cuda", dtype=wdtype) if wdtype in (torch.bfloat16, torch.float16) else contextlib.nullcontext()
    with torch.no_grad():
        if method == "jvp":
            with _no_activation_checkpointing(transformer), _math_sdpa(), amp:
                _, d = torch.func.jvp(f, (x, t, h), (tx, tt, th))
            return d.detach().to(torch.float32)
        if method == "fd":
            sign = torch.where(t + eta * tt > 1.0, -1.0, 1.0)  # stay inside t <= 1
            sign = torch.where((h + eta * th * sign < 0) & (th != 0), -sign, sign)  # and inside h >= 0
            e = (sign * eta).to(t.dtype)
            with amp:
                u0 = f(x, t, h)
                u1 = f(x + e.view(-1, *([1] * (x.ndim - 1))) * tx, t + e * tt, h + e * th)
            return ((u1.float() - u0.float()) / e.view(-1, *([1] * (x.ndim - 1)))).detach()
    raise ValueError(method)


def per_sample_sq(a, b):
    return ((a.float() - b.float()) ** 2).mean(dim=tuple(range(1, a.ndim)))


def apply_routed(fn, transformer, sample, task_ids, tasks):
    """Evaluate fn(sub_sample) under the teacher adapter of each task present in the minibatch and re-assemble the
    per-sample outputs in the original order (frozen teachers, no gradients)."""
    out = None
    for tid in torch.unique(task_ids).tolist():
        idx = torch.nonzero(task_ids == tid).flatten()
        sub = {k: (v[idx] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == task_ids.shape[0] else v)
               for k, v in sample.items()}
        with teacher_forward(transformer, teacher_adapter_name(tasks[tid])):
            res = fn(sub)
        if out is None:
            out = torch.empty((task_ids.shape[0], *res.shape[1:]), device=res.device, dtype=res.dtype)
        out[idx] = res
    return out


def map_det_loss(psi_student, psi_teacher):
    """Deterministic map regression 1/2 ||psi_S - psi_T||^2 (per-sample mean over dims)."""
    return 0.5 * per_sample_sq(psi_student, psi_teacher.detach())


def adaptive_weight(loss, p=1.0, eps=1e-6):
    """MeanFlow's per-example adaptive weighting loss / sg[(loss + eps)^p]."""
    if p <= 0:
        return loss
    return loss / (loss.detach() + eps) ** p

