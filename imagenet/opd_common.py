"""
FlowMap-OPD on MeanFlow SiT (ImageNet-256, class-conditional): shared pieces.

Paper conventions: reverse-generation time, t = 1 is noise, s = 0 is data, h = t - s >= 0,
    F_theta^{s<-t}(x) = x - h u_theta(x, s, t),        diagonal  v_hat_theta(x, t) = u_theta(x, t, t).
The SiT MeanFlow network is called as  model(x, t, h, y)  with h = t - s  (MeanFlow-PyTorch convention), so
    d/dt |_s = d/dt |_h + d/dh,        d/ds |_t = -d/dh.
Hence the paper's JVP directions in (x, s, t) coordinates become, in the network's (x, t, h) coordinates,
    source      (v_hat, 0, 1)  ->  (v_hat, 1, 1)
    destination (0, 1, 0)      ->  (0, 0, -1)
(tests/test_opd.py checks both against an analytic affine flow).

Teacher = base MeanFlow + a FlowMap-GRPO LoRA (teacher_grpo/); student = base MeanFlow + a fresh
LoRA with the same target modules, initialised to the identity (B = 0) so the student starts exactly at the base model.
"""
import math
import os
import sys

import torch

DIVERSITY_GRPO_DIR = os.environ.get("DIVERSITY_GRPO_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "teacher_grpo"))
if DIVERSITY_GRPO_DIR not in sys.path:
    sys.path.insert(0, DIVERSITY_GRPO_DIR)
from common import (DEFAULT_CKPT, DEFAULT_FEATS, MEANFLOW_REPO, InceptionFeatures, decode_latents, load_vae,  # noqa: E402,F401
                    output_path, parse_classes)

TEACHER_LORA = "runs/teachers/XL2_mmd/checkpoints/epoch0175.pt"
RUN_ROOT = "runs/students"
LORA_TARGETS = r".*blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"
NATIVE_NODES = (1.0, 0.75, 0.5, 0.25, 0.0)  # four native map transitions
LATENT_SHAPE = (4, 32, 32)


class Calls:
    """Network-call accounting (paper Sec. 6 / App. 'Computation accounting'): samples processed per call type."""

    KEYS = ("student_fwd", "student_jvp", "teacher_fwd", "teacher_jvp")

    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = {k: 0 for k in self.KEYS}

    def add(self, key, n):
        self.counts[key] += int(n)

    def snapshot(self):
        return dict(self.counts)


CALLS = Calls()


# --------------------------------------------------------------------------------------------- models
def _velocity_output(module, inputs, output):
    """Pretrained SiT double heads return velocity followed by unused variance."""
    return output.chunk(2, dim=1)[0]


def build_sit(model_name="SiT-B/4", fused_attn=False, double_head=False):
    """fused_attn=False: timm's explicit softmax attention, which forward-mode AD (torch.func.jvp) supports."""
    from models.sit_meanflow import SiT_models

    model = SiT_models[model_name](input_size=32, num_classes=1000, use_cfg=True, encoder_depth=0,
                                  fused_attn=fused_attn, qk_norm=False)
    if double_head:
        # zhuyu-cs/MeanFlow issue #10: preserve the SiT velocity + variance head.
        model.out_channels *= 2
        head = model.final_layer.linear
        model.final_layer.linear = torch.nn.Linear(head.in_features, 2 * head.out_features)
        model.register_forward_hook(_velocity_output)
    return model


def checkpoint_state(ckpt):
    """Read tensor-only checkpoints and recognize the actual backbone, never guess from filenames."""
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if "ema" in state:
        state = state["ema"]
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a tensor state dict or its 'ema' entry")
    hidden, _, patch, _ = state["x_embedder.proj.weight"].shape
    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    names = {(768, 12, 4): "SiT-B/4", (768, 12, 2): "SiT-B/2",
             (1024, 24, 2): "SiT-L/2", (1152, 28, 2): "SiT-XL/2"}
    name = names.get((hidden, depth, patch))
    if name is None:
        raise ValueError(f"Unsupported backbone {(hidden, depth, patch)}")
    # zhuyu encodes (t-r) under r_embedder; our identical module is named h_embedder.
    external = any(k.startswith("r_embedder.") for k in state)
    if external and any(k.startswith("h_embedder.") for k in state):
        raise ValueError("Ambiguous time embedding keys")
    state = {k.replace("r_embedder.", "h_embedder.", 1) if k.startswith("r_embedder.") else k: v
             for k, v in state.items()}
    return state, name, external


def load_base(ckpt=DEFAULT_CKPT, model_name=None, device="cuda", fused_attn=False):
    state, inferred, external = checkpoint_state(ckpt)
    if model_name is not None and model_name != inferred:
        raise ValueError(f"Requested {model_name}, but checkpoint contains {inferred}")
    patch = state["x_embedder.proj.weight"].shape[-1]
    channels = state["final_layer.linear.weight"].shape[0] // (patch * patch)
    if channels not in (4, 8):
        raise ValueError(f"Unsupported output channels: {channels}")
    model = build_sit(inferred, fused_attn, double_head=channels == 8)
    model.load_state_dict(state, strict=True)
    model.opd_model_name = inferred
    model.opd_double_head = channels == 8
    model.opd_checkpoint_source = "zhuyu" if external else "haoyizhu"
    model.opd_latent_scale = 0.18125 if external else 0.18215
    model.opd_eval_batch_size = 500 if inferred == "SiT-B/4" else (64 if inferred == "SiT-B/2" else 16)
    return model.to(device).eval()


def decoder_for_model(vae, model):
    """The shared evaluator divides by .18215; respect the external release's .18125."""
    from types import SimpleNamespace
    scale = getattr(model, "opd_latent_scale", 0.18215)
    return vae if scale == 0.18215 else SimpleNamespace(decode=lambda z: vae.decode(z * (0.18215 / scale)))


def load_teacher(lora=TEACHER_LORA, ckpt=DEFAULT_CKPT, use_ema=False, device="cuda"):
    """Base MeanFlow with the diversity-GRPO LoRA merged in (raw weights by default), frozen."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    model = load_base(ckpt, device=device)
    if lora and str(lora).lower() != "none":
        state = torch.load(lora, map_location="cpu", weights_only=False)
        model = get_peft_model(model, LoraConfig(**state["lora_config"]))
        set_peft_model_state_dict(model, state["lora"])
        if use_ema and state.get("ema") is not None:
            trainable = [p for p in model.parameters() if p.requires_grad]
            for p, e in zip(trainable, state["ema"], strict=True):
                p.data.copy_(e)
        model = model.merge_and_unload().to(device)
    return model.eval().requires_grad_(False)


def make_student(ckpt=DEFAULT_CKPT, rank=64, alpha=128, device="cuda", targets=LORA_TARGETS):
    """Base MeanFlow + fresh LoRA (same target modules as the teacher's adapter, so the teacher lies in the student's
    hypothesis class). peft's 'gaussian' init keeps B = 0: the student starts as the base model."""
    from peft import LoraConfig, get_peft_model

    model = load_base(ckpt, device=device)
    model.requires_grad_(False)
    lora_config = dict(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets)
    model = get_peft_model(model, LoraConfig(**lora_config))
    model.eval()  # SiT has no dropout / norm statistics; eval() only disables label dropout
    return model, lora_config


def load_student_checkpoint(path, ckpt=DEFAULT_CKPT, device="cuda", merge=True):
    """Student checkpoint written by train_flowmap_opd.py -> model for evaluation."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    state = torch.load(path, map_location="cpu", weights_only=False)
    model = load_base(ckpt, device=device)
    model = get_peft_model(model, LoraConfig(**state["lora_config"]))
    set_peft_model_state_dict(model, state["lora"])
    if merge:
        model = model.merge_and_unload().to(device)
    return model.eval().requires_grad_(False)


# --------------------------------------------------------------------------------------------- time coordinates
def _b(v, ref):
    """scalar / [B] -> [B] tensor on ref's device, in ref's floating dtype (fp32 in training, fp64 in the tests)."""
    dtype = ref.dtype if ref.is_floating_point() else torch.float32
    v = torch.as_tensor(v, device=ref.device, dtype=dtype)
    return v.expand(ref.shape[0]) if v.ndim == 0 else v


def _b4(v, x):
    return _b(v, x).view(-1, *([1] * (x.ndim - 1)))


def u_call(model, x, s, t, y, who=None):
    """Average velocity u(x, s, t | y) = model(x, t, h = t - s, y)."""
    s, t = _b(s, x), _b(t, x)
    if who:
        CALLS.add(f"{who}_fwd", x.shape[0])
    return model(x, t, t - s, y)


def v_call(model, x, t, y, who=None):
    """Diagonal (instantaneous) velocity v_hat(x, t) = u(x, t, t)."""
    return u_call(model, x, t, t, y, who)


def F_map(x, s, t, u):
    """F^{s<-t}(x) = x - (t - s) u."""
    return x - _b4(_b(t, x) - _b(s, x), x) * u


def u_jvp(model, x, s, t, y, direction, vhat=None, method="jvp", eta=1e-3, who=None):
    """Primal u(x, s, t) and one directional derivative at the SAME query point (paper App. 'Default: same-point
    input JVPs').

      direction="source":  D = d_t u + J_x u vhat   (tangent (vhat, 0, 1) in (x, s, t) = (vhat, 1, 1) in (x, t, h))
      direction="dest":    D = d_s u                (tangent (0, 1, 0)    in (x, s, t) = (0, 0, -1)  in (x, t, h))

    The direction `vhat` is always treated as a constant (detached): even the exact residual gradient differentiates
    through u and its derivative at a FIXED characteristic direction (paper App.: "the direction b is fixed").
    method="jvp": torch.func.jvp (forward-mode AD).  method="fd": the paper's optional one-sided finite difference that
    re-uses the primal and makes ONE extra perturbed query with a signed step chosen inward at the domain boundary
    (t + eta <= 1 for the source direction, s + eta <= t for the destination direction); first order, never two-sided.
    """
    s, t = _b(s, x), _b(t, x)
    h = t - s
    if direction == "source":
        assert vhat is not None, "source direction needs the characteristic direction vhat"
        tx, tt, th = vhat.detach(), torch.ones_like(t), torch.ones_like(h)
    elif direction == "dest":
        tx, tt, th = torch.zeros_like(x), torch.zeros_like(t), -torch.ones_like(h)
    else:
        raise ValueError(direction)

    def f(x_, t_, h_):
        return model(x_, t_, h_, y)

    if method == "jvp":
        if who:
            CALLS.add(f"{who}_jvp", x.shape[0])
        return torch.func.jvp(f, (x, t, h), (tx, tt, th))
    if method == "fd":
        if who:
            CALLS.add(f"{who}_fwd", 2 * x.shape[0])
        u = f(x, t, h)
        if direction == "source":
            sign = torch.where(t + eta > 1.0, -1.0, 1.0)  # step back along the characteristic at t = 1
        else:
            sign = torch.where(h < eta, -1.0, 1.0)  # s + eta must not pass t; otherwise use s - eta
        e = sign * eta
        u2 = f(x + e.view(-1, 1, 1, 1) * tx, t + e * tt, h + e * th)
        return u, (u2 - u) / e.view(-1, 1, 1, 1)
    raise ValueError(method)


# --------------------------------------------------------------------------------------------- behaviour sampling
@torch.no_grad()
def rollout_states(model, z, y, nodes=NATIVE_NODES, lam=0.0, eps=0.01, generator=None, who=None):
    """Native few-step map rollout on `nodes` (1 = t_0 > ... > t_K = 0). Returns
        states [B, K, C, H, W]  (the source state entering transition k),  times [K],  final sample [B, C, H, W].
    lam > 0: every interior transition (s > 0) is stochasticised with the paper's anchored kernel (eq. asfmc)
        y = F(x, s, t),   x_s = y - eps lam^2 [y / (1 - s) + v(y, s)] + lam sqrt(2 eps s / (1 - s)) xi,
    using the SAME model's diagonal for v; the last transition (s = 0) stays deterministic.
    With eps = h and lam = a this is exactly the `post_flow_sde` kernel of flowmap_policy.py (checked in the tests)."""
    x = z.float()
    states = []
    for i in range(len(nodes) - 1):
        t, s = nodes[i], nodes[i + 1]
        states.append(x)
        u = u_call(model, x, s, t, y, who)
        y_det = F_map(x, s, t, u)
        if lam > 0 and s > 0:
            v = v_call(model, y_det, s, y, who)
            c = eps * lam ** 2
            mean = y_det - c * (y_det / (1 - s) + v)
            std = lam * math.sqrt(2 * eps * s / (1 - s))
            x = mean + std * torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
        else:
            x = y_det
    times = torch.tensor(nodes[:-1], device=z.device, dtype=torch.float32)
    return torch.stack(states, 1), times, x


@torch.no_grad()
def rollout_states_ode(model, z, y, nodes=NATIVE_NODES, substeps=8, who=None):
    """Euler integration of the diagonal velocity; retain only native query nodes.

    substeps is per native interval (32 evaluations on the four-step grid).
    The retained state count and times equal map rollout; deployment is unchanged.
    """
    if substeps < 1 or any(t <= r for t, r in zip(nodes[:-1], nodes[1:])):
        raise ValueError("ODE rollout needs positive substeps and decreasing nodes")
    x = z.float()
    states = []
    for t, r in zip(nodes[:-1], nodes[1:]):
        states.append(x)
        dt = (r - t) / substeps
        for k in range(substeps):
            x = x + dt * v_call(model, x, t + k * dt, y, who)
    return torch.stack(states, 1), torch.tensor(nodes[:-1], device=z.device, dtype=torch.float32), x


def G_call(model, x, t, y, who=None):
    """Fixed-endpoint map G(x, t) = x - t u(x, t, 0): the sCM instance of the paper's second row, realised with the same
    MeanFlow network by fixing its target time to 0 (the `cm_t0` convention of teacher_grpo/flowmap_policy.py)."""
    t_ = _b(t, x)
    return x - _b4(t_, x) * u_call(model, x, torch.zeros_like(t_), t_, y, who)


@torch.no_grad()
def rollout_states_cm(model, z, y, nodes=NATIVE_NODES, lam_roll=1.0, generator=None, who=None):
    """Native sCM rollout (paper eq. cmbehavior) on the rectified path alpha_r = 1 - r, beta_r = r:
        X_r = (1 - r) G(X_t, t) + lam_roll * r * xi   (r > 0),      X_0 = G(X_t, t)  (last step, no re-noising).
    lam_roll = 1 is exact re-noising = the `cm_t0` kernel of flowmap_policy.py (c = 1); lam_roll = 0 gives the
    deterministic transition means (1 - r) G. Same return layout as rollout_states."""
    x = z.float()
    states = []
    for i in range(len(nodes) - 1):
        t, r = nodes[i], nodes[i + 1]
        states.append(x)
        G = G_call(model, x, t, y, who)
        if r > 0:
            x = (1 - r) * G + lam_roll * r * torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
        else:
            x = G
    times = torch.tensor(nodes[:-1], device=z.device, dtype=torch.float32)
    return torch.stack(states, 1), times, x


def next_nodes(t, nodes=NATIVE_NODES):
    """The native next behaviour time r for every source node t."""
    nodes_t = torch.tensor(nodes, device=t.device, dtype=t.dtype)
    idx = (t[:, None] - nodes_t[None]).abs().argmin(1)
    return nodes_t[idx + 1]


def sample_intervals(t, nodes=NATIVE_NODES, p_native=0.5, diag_frac=0.0, generator=None, s_min=0.0):
    """Destination time s for every source time t (t is a node). With probability p_native s is the native next node;
    otherwise s ~ U(s_min, t) (interval-length coverage, paper Sec. 6 'queried at additional interval lengths';
    s_min = 0 by default). A `diag_frac` fraction gets s = t (zero-length query), so s < t holds only for diag_frac = 0."""
    nodes_t = torch.tensor(nodes, device=t.device, dtype=torch.float32)
    idx = (t[:, None] - nodes_t[None]).abs().argmin(1)
    s_native = nodes_t[idx + 1]
    r = torch.rand(t.shape, device=t.device, generator=generator)
    lo = torch.clamp(torch.full_like(t, float(s_min)), max=t)  # never above t (native s for t = .25 is 0 anyway)
    s_uniform = lo + torch.rand(t.shape, device=t.device, generator=generator) * (t - lo)
    s = torch.where(r < p_native, s_native, s_uniform)
    if diag_frac > 0:
        s = torch.where(torch.rand(t.shape, device=t.device, generator=generator) < diag_frac, t, s)
    return s


# --------------------------------------------------------------------------------------------- evaluation
EVAL_KEYS = ("fid", "precision", "recall", "density", "coverage", "vendi")


def eval_samplers(steps_list, legacy5=False, device="cuda", family="mf", terminal_sigma=None):
    """Native samplers on uniform grids linspace(1, 0, n + 1), as (name, schedule, noise_level):
    family "mf": deterministic MeanFlow map steps ("{n}step"); family "cm": the sCM prediction + exact re-noising
    sampler ("{n}step_cm", flowmap_policy kernel cm_t0 with noise level 1; n = 1 is the same deterministic endpoint
    for both families). `legacy5` adds the 5-step grid linspace(1, .05, 5) + 0.
    An explicit terminal_sigma uses linspace(1, terminal_sigma, n) + 0 for each n;
    omitting it preserves the original uniform-to-zero schedules."""
    from flowmap_policy import flowmap_schedule

    samplers = []
    for n in steps_list:
        if terminal_sigma is None:
            nodes = torch.linspace(1, 0, n + 1).tolist()
        else:
            if not 0 < terminal_sigma < 1:
                raise ValueError('terminal_sigma must lie in (0, 1)')
            nodes = ([1., 0.] if n == 1 else
                     torch.cat([torch.linspace(1, terminal_sigma, n), torch.zeros(1)]).tolist())
        if family == "mf" or n == 1:
            samplers.append((f"{n}step", flowmap_schedule(device=device, nodes=nodes), 0.0))
        elif family == "cm":
            samplers.append((f"{n}step_cm", flowmap_schedule(device=device, nodes=nodes, kernel="cm_t0"), 1.0))
        else:
            raise ValueError(family)
    if legacy5:
        samplers.append(("5step_legacy", flowmap_schedule(5, 0.05, 1.0, device=device), 0.0))
    return samplers


def sampler_name(n, family="mf"):
    return f"{n}step" if (family == "mf" or n == 1) else f"{n}step_cm"


@torch.no_grad()
def evaluate_model(model, vae, inception, bank, classes, per_class, steps_list, seed=1234, legacy5=False,
                   grid_path=None, family="mf", terminal_sigma=None, reward_suite=None):
    """Evaluation protocol of Miao et al.: 50 generated / class (5K for classes 0-99) vs 20 held-out real / class
    (test, 2K) and, for checkpoint selection, the other 30 held-out real / class (val, 3K); FID + improved P/R (k=3)
    pooled over classes, plus density / coverage / Vendi as supplementary numbers. Same pipeline for base, teacher and
    every student."""
    from torchvision.utils import save_image

    from evaluate import PAPER_REAL_PER_CLASS, diversity_metrics, generate_features

    out = {}
    for name, sched, noise_level in eval_samplers(steps_list, legacy5, device=next(model.parameters()).device,
                                                family=family, terminal_sigma=terminal_sigma):
        observer = inception
        if reward_suite is not None:
            from teacher_grpo.reward_suite import EvaluationFeatures
            labels=torch.tensor(classes,device=next(model.parameters()).device).repeat_interleave(per_class)
            observer=EvaluationFeatures(inception,reward_suite,labels)
        feats, grid = generate_features(model, decoder_for_model(vae, model), observer, classes, per_class, sched, noise_level=noise_level,
                                        seed=seed, grid_classes=8 if grid_path else 0,
                                        batch_size=getattr(model, "opd_eval_batch_size", 500))
        test = diversity_metrics(feats, bank, classes, PAPER_REAL_PER_CLASS)
        val = diversity_metrics(feats, bank, classes, slice(PAPER_REAL_PER_CLASS, None))
        if reward_suite is not None: test.update(observer.summary())
        out[name] = {"test": test, "val": {k: val[k] for k in EVAL_KEYS}}
        if grid_path and grid is not None:
            save_image(grid, grid_path.format(name=name), nrow=8, padding=2)
    return out
