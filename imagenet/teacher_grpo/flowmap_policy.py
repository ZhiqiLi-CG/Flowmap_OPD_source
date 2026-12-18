"""
FlowMap-GRPO stochastic policy for the SiT MeanFlow model.

Port of FlowMap-GRPO (https://github.com/ZhiqiLi-CG/FlowMap-GRPO), kernel `post_flow_sde`.

Adaptation to this base model (SiT-B/4 MeanFlow, ImageNet 256 latents):
  * Same time convention (noise = 1, data = 0) and the same linear path z_t = (1 - t) x + t e, so the
    score identity  eps_hat = x_r + (1 - r) v_r  behind the ODE->SDE correction carries over unchanged.
  * The network is called as model(x, t, h = t - r, y); the instantaneous velocity is h = 0.
  * No Flux dynamic time shift: SiT MeanFlow was trained on un-shifted t, so nodes are used as-is
    (`time_shift` = 1; the static shift formula is kept as an option).
  * Latents are (4, 32, 32); log-probs are averaged over these dims like in the reference code.

Noise ablations (kernel `post_flow_gaussian`):
  * scheduled_noise: the directional drift correction of the post-flow SDE is removed, every stochastic step keeps
    its original standard deviation:  x_next = x_r + sigma_i eps_i,  sigma_i = a sqrt(2 h r / (1 - r)).
  * constant_noise: no drift either, and all stochastic steps share sigma = sqrt(mean_i sigma_i^2) (same total
    injected variance), or an explicit `fixed_noise_std`. "Constant" is the standard deviation; eps_i is drawn
    independently at every step.
Both keep the deterministic last step and the deterministic evaluation of the control.
  * drift + constant noise (kernel post_flow_sde with gaussian_noise_mode="constant"; separates the two
    factors that constant_noise changes at once): the drift correction of the control is kept
    unchanged, coefficient h a^2 / (1 - r) included, and only the injected noise uses the shared sigma above.
    Together with the control, scheduled_noise and constant_noise this gives the 2 x 2 design
    {drift correction: yes / no} x {noise std: scheduled / constant}.

MeanFlow used as a consistency model (kernel `cm_t0`):
the target time of the network is fixed to 0, so f(x_t, t) = x_t - t u(x_t, t, 0) is a consistency function (with r = 0
the MeanFlow identity u = v - t du/dt is exactly the consistency condition d/dt f = 0), and a transition is the usual
multi-step consistency sampling step -- jump to the clean estimate, then re-noise with FRESH noise to the next node:
    x0_hat = x_t - t u_theta(x_t, t, 0),    x_r = (1 - r) x0_hat + c r eps    (c = cm_noise_level, 1 = exact re-noising).
This is the linear-path analogue of the sCM kernel of FlowMap-GRPO. The policy is
N((1 - r) x0_hat, (c r)^2 I); no drift correction is involved and one network call per transition is enough.
Its noise ablation mirrors constant_noise above (gaussian_noise_mode="constant"): same mean, but all stochastic steps
share sigma = sqrt(mean_i (c r_i)^2) -- the same total injected variance, no longer the exact re-noising of each node.
"""
import math

import torch


def _stds_on_nodes(sched, noise_level, gaussian_noise_mode="scheduled", fixed_noise_std=None):
    """Per-transition standard deviations of the post_flow_gaussian ablation kernel (0 on deterministic steps)."""
    if noise_level is None or not math.isfinite(noise_level) or noise_level < 0:
        raise ValueError("post_flow_gaussian needs a finite, nonnegative noise_level")
    r = sched["r"]
    stds = noise_level * torch.sqrt(torch.clamp(2 * sched["h"] * r / (1 - r), min=0.0))
    stds = torch.where(sched["valid"], stds, torch.zeros_like(stds))
    if gaussian_noise_mode == "constant":
        constant = (stds[sched["valid"]].square().mean().sqrt() if fixed_noise_std is None
                    else torch.as_tensor(float(fixed_noise_std)))
        if not bool(torch.isfinite(constant)) or constant <= 0:
            raise ValueError("fixed noise standard deviation must be finite and positive")
        stds = torch.where(sched["valid"], constant.to(stds), torch.zeros_like(stds))
    elif gaussian_noise_mode != "scheduled":
        raise ValueError("gaussian noise mode must be scheduled or constant")
    elif fixed_noise_std is not None:
        raise ValueError("fixed_noise_std can only be set in constant mode")
    return stds


KERNELS = ("post_flow_sde", "post_flow_gaussian", "cm_t0")


def flowmap_schedule(num_steps=5, terminal_sigma=0.05, time_shift=1.0, device="cuda", kernel="post_flow_sde",
                     noise_level=None, gaussian_noise_mode="scheduled", fixed_noise_std=None, cm_noise_level=1.0,
                     nodes=None):
    """
    Fixed nodes linspace(1, terminal, num_steps) followed by 0, as in prepare_flowmap_timesteps with
    randomize_nodes=False. Every transition whose target r > 0 is stochastic; the last one (-> 0) is a
    deterministic MeanFlow step and is excluded from the GRPO loss.

    kernel="post_flow_gaussian" (ablation) additionally returns the per-transition standard deviations
    "gaussian_stds" (0 on deterministic steps); `noise_level` is then required.
    """
    if nodes is not None:  # explicit node list 1 = t_0 > ... > t_N = 0 (e.g. a consistency-sampling grid)
        nodes = torch.as_tensor(nodes, dtype=torch.float32)
        assert nodes[0] == 1 and nodes[-1] == 0 and torch.all(nodes[:-1] > nodes[1:]), "nodes must decrease from 1 to 0"
    elif num_steps == 1:
        nodes = torch.tensor([1.0, 0.0], dtype=torch.float32)
    else:
        assert 0.0 < terminal_sigma < 1.0
        nodes = torch.cat([torch.linspace(1.0, terminal_sigma, num_steps), torch.zeros(1)]).float()
    if time_shift != 1.0:
        nodes = time_shift * nodes / (1.0 + (time_shift - 1.0) * nodes)
    t, r = nodes[:-1].to(device), nodes[1:].to(device)
    sched = {"t": t, "r": r, "h": torch.clamp(t - r, min=0.0), "valid": r > 0, "kernel": kernel}
    if kernel == "post_flow_gaussian":
        sched["gaussian_stds"] = _stds_on_nodes(sched, noise_level, gaussian_noise_mode, fixed_noise_std)
    elif kernel == "cm_t0":
        if not math.isfinite(cm_noise_level) or cm_noise_level <= 0:
            raise ValueError("cm_noise_level must be finite and positive")
        sched["cm_noise_level"] = float(cm_noise_level)
        stds = torch.where(sched["valid"], cm_noise_level * r, torch.zeros_like(r))  # exact re-noising: std = c r
        if gaussian_noise_mode == "constant":
            constant = (stds[sched["valid"]].square().mean().sqrt() if fixed_noise_std is None
                        else torch.as_tensor(float(fixed_noise_std)))
            if not bool(torch.isfinite(constant)) or constant <= 0:
                raise ValueError("fixed noise standard deviation must be finite and positive")
            stds = torch.where(sched["valid"], constant.to(stds), torch.zeros_like(stds))
        elif gaussian_noise_mode != "scheduled":
            raise ValueError("noise mode must be scheduled or constant")
        elif fixed_noise_std is not None:
            raise ValueError("fixed_noise_std can only be set in constant mode")
        sched["cm_stds"] = stds
    elif kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    elif gaussian_noise_mode == "constant":  # post_flow_sde: keep the drift correction, share one noise std
        sched["sde_stds"] = _stds_on_nodes(sched, noise_level, "constant", fixed_noise_std)
    elif gaussian_noise_mode != "scheduled":
        raise ValueError("noise mode must be scheduled or constant")
    elif fixed_noise_std is not None:
        raise ValueError("fixed_noise_std can only be set in constant mode")
    return sched


def random_node_schedule(batch, num_steps=5, generator=None, device="cuda", min_gap=1e-3, kernel="post_flow_sde",
                         gaussian_noise_mode="scheduled", fixed_noise_std=None, cm_noise_level=1.0, node_min=0.0):
    """Per-sample random grids (FlowMap-OPD paper, teacher training: "four independent uniform draws in (0, 1),
    sorted between the fixed endpoints 1 and 0"). Returns t / r / h of shape [num_steps, B]; as with the fixed grid,
    every transition with target r > 0 is stochastic and the last one (-> 0) is a deterministic MeanFlow step.
    Grids with an adjacent gap below `min_gap` are redrawn (rejection): a zero-length stochastic transition has zero
    variance and an almost-zero one makes the log-density ratio ill-conditioned.
    kernel="cm_t0" (sCM teacher): the same random grids for the consistency kernel; the re-noising std of a transition
    is cm_noise_level * r with the per-sample target time r ("cm_stds" of shape [num_steps, B]).
    node_min > 0 draws the interior times uniformly on [node_min, 1) instead of (0, 1): the consistency kernel's
    re-noising std equals r, so an interior node at r -> 0 makes the transition log-density ill-conditioned; node_min = 0.05 is the terminal
    node of the fixed grid (terminal_sigma)."""
    if kernel not in ("post_flow_sde", "cm_t0") or gaussian_noise_mode != "scheduled" or fixed_noise_std is not None:
        raise ValueError("random nodes are implemented for the post_flow_sde / cm_t0 kernels with scheduled noise only")
    if num_steps < 2 or not 0 < min_gap < 1.0 / num_steps:
        raise ValueError("random nodes need num_steps >= 2 and 0 < min_gap < 1 / num_steps")
    if not 0.0 <= node_min < 0.5:
        raise ValueError("node_min must be in [0, 0.5)")
    n_int = num_steps - 1
    def draw(n):  # sorted (descending) interior times, uniform on [node_min, 1)
        u = torch.rand(n, n_int, device=device, generator=generator)
        return torch.sort(node_min + (1.0 - node_min) * u, dim=1, descending=True).values
    interior = draw(batch)
    nodes = torch.cat([torch.ones(batch, 1, device=device), interior, torch.zeros(batch, 1, device=device)], dim=1)
    for _ in range(1000):
        gaps = nodes[:, :-1] - nodes[:, 1:]
        bad = gaps[:, :-1].min(dim=1).values < min_gap if node_min > 0 else gaps.min(dim=1).values < min_gap
        if not bool(bad.any()):
            break
        nodes[bad, 1:-1] = draw(int(bad.sum()))
    else:
        raise RuntimeError("could not draw node grids with the requested minimum gap")
    t, r = nodes[:, :-1].t().contiguous(), nodes[:, 1:].t().contiguous()  # [num_steps, B]
    valid = torch.tensor([True] * n_int + [False], device=device)
    sched = {"t": t, "r": r, "h": t - r, "valid": valid, "kernel": kernel, "per_sample": True, "node_min": float(node_min)}
    if kernel == "cm_t0":
        if not math.isfinite(cm_noise_level) or cm_noise_level <= 0:
            raise ValueError("cm_noise_level must be finite and positive")
        sched["cm_noise_level"] = float(cm_noise_level)
        sched["cm_stds"] = torch.where(valid[:, None], cm_noise_level * r, torch.zeros_like(r))  # [num_steps, B]
    return sched


def _bt(value, x):
    """scalar / [B] time -> [B, 1, 1, 1] float32 on x's device."""
    value = torch.as_tensor(value, device=x.device, dtype=torch.float32)
    if value.ndim == 0:
        value = value.expand(x.shape[0])
    return value.reshape(-1, *([1] * (x.ndim - 1)))


def model_u(model, x, t, r, y):
    """Average velocity u_{t->r}(x_t | y). t, r: scalar tensors or [B]."""
    b = x.shape[0]
    t = torch.as_tensor(t, device=x.device, dtype=torch.float32).expand(b)
    r = torch.as_tensor(r, device=x.device, dtype=torch.float32).expand(b)
    return model(x, t, t - r, y)


def post_flow_sde_step(u, v_self, x, t, r, h, noise_level, prev_sample=None, generator=None, std_override=None):
    """
    MeanFlow flow-map step t -> r followed by an ODE->SDE (Langevin) correction at r.

      x_r  = x_t + (r - t) u_{t->r}(x_t)
      mean = x_r - h a^2 / (1 - r) * (x_r + (1 - r) sg[v_r(x_r)])
      std  = a sqrt(2 h r / (1 - r))
    """
    u, x, v_self = u.float(), x.float(), v_self.detach().float()
    t, r, h = _bt(t, x), _bt(r, x), _bt(h, x)
    if not torch.all((t > r) & (r > 0) & (r < 1) & (t <= 1) & (h >= 0)):
        raise ValueError("post-flow SDE expects 1 >= t > r > 0 and h >= 0")

    x_r = x + (r - t) * u
    one_minus_r = torch.clamp(1 - r, min=1e-6)
    mean = x_r - h * (noise_level**2) / one_minus_r * (x_r + one_minus_r * v_self)
    std = noise_level * torch.sqrt(torch.clamp(2 * h * r / one_minus_r, min=0.0))
    if std_override is not None:  # ablation: the drift above is untouched, only the injected noise changes
        std = _bt(std_override, x)
    if torch.any(std <= 0):
        raise ValueError("post-flow SDE has zero variance; skip deterministic steps for log-prob training")

    if prev_sample is None:
        noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
        prev_sample = mean + std * noise

    log_prob = (
        -((prev_sample.detach().float() - mean) ** 2) / (2 * std**2)
        - torch.log(std)
        - math.log(math.sqrt(2 * math.pi))
    )
    return prev_sample, log_prob.mean(dim=tuple(range(1, log_prob.ndim))), mean, std


def gaussian_step(u, x, t, r, noise_std, prev_sample=None, generator=None):
    """MeanFlow flow-map step t -> r followed by centred Gaussian noise, without the SDE drift (ablation).

    `noise_std` is the actual standard deviation of this transition, not the noise level a.
    """
    u, x = u.float(), x.float()
    t, r, std = _bt(t, x), _bt(r, x), _bt(noise_std, x)
    if not torch.all((1 >= t) & (t > r) & (r >= 0)):
        raise ValueError("Gaussian transition expects 1 >= t > r >= 0")
    if not torch.isfinite(std).all() or torch.any(std <= 0):
        raise ValueError("zero-variance transitions are excluded from log-prob training")
    mean = x + (r - t) * u
    if prev_sample is None:
        noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
        prev_sample = mean + std * noise
    log_prob = (
        -0.5 * ((prev_sample.detach().float() - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)
    )
    return prev_sample, log_prob.mean(dim=tuple(range(1, log_prob.ndim))), mean, std


def cm_t0_step(u0, x, t, r, noise_level=1.0, prev_sample=None, generator=None, std=None):
    """Consistency-style transition t -> r. `u0` is the average velocity queried with target time 0.

    The standard deviation is noise_level * r (reference implementation) unless `std` overrides it (noise ablation)."""
    u0, x = u0.float(), x.float()
    t, r = _bt(t, x), _bt(r, x)
    if not torch.all((t >= r) & (r >= 0) & (t <= 1)):
        raise ValueError("cm_t0 expects denoising times 1 >= t >= r >= 0")
    mean = (1 - r) * (x - t * u0)
    std = noise_level * r if std is None else _bt(std, x)
    if torch.any(std <= 0):
        raise ValueError("cm_t0 has zero variance; skip deterministic r = 0 steps for log-prob training")
    if prev_sample is None:
        noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
        prev_sample = mean + std * noise
    log_prob = (
        -((prev_sample.detach().float() - mean) ** 2) / (2 * std**2) - torch.log(std) - math.log(math.sqrt(2 * math.pi))
    )
    return prev_sample, log_prob.mean(dim=tuple(range(1, log_prob.ndim))), mean, std


def transition(model, x, y, t, r, h, noise_level, prev_sample=None, generator=None, correction="v_inst",
               gaussian_std=None, cm_std=None, sde_std=None):
    """One stochastic transition (used for both rollout and log-prob re-evaluation).

    `gaussian_std` (from a post_flow_gaussian schedule) selects the drift-free ablation kernel; it needs one network
    call per transition instead of two.

    `correction` selects the velocity inside the Langevin drift and exists for ablations only (training always uses
    "v_inst"): "v_inst" = instantaneous velocity v(x_r, r) as in flowmap_grpo, "u" = reuse the average velocity
    u_{t->r}(x_t), "zero" = v := 0, "none" = no drift correction at all (flow-map step + noise).
    """
    if cm_std is not None:  # consistency kernel: the network always targets time 0
        u0 = model_u(model, x, t, torch.zeros((), device=x.device), y)
        return cm_t0_step(u0, x, t, r, prev_sample=prev_sample, generator=generator, std=cm_std)
    u = model_u(model, x, t, r, y)
    if gaussian_std is not None:
        return gaussian_step(u, x, t, r, gaussian_std, prev_sample=prev_sample, generator=generator)
    x_r = x.float() + (_bt(r, x) - _bt(t, x)) * u.float()
    if correction == "v_inst":
        with torch.no_grad():
            v_self = model_u(model, x_r.detach(), r, r, y)
    elif correction == "u":
        v_self = u.detach()
    elif correction == "zero":
        v_self = torch.zeros_like(u)
    elif correction == "none":  # x_r + (1 - r) v = 0  <=>  mean = x_r
        v_self = -x_r.detach() / torch.clamp(1 - _bt(r, x), min=1e-6)
    else:
        raise ValueError(correction)
    return post_flow_sde_step(u, v_self, x, t, r, h, noise_level, prev_sample=prev_sample, generator=generator,
                              std_override=sde_std)


def _gaussian_std(sched, i):
    return sched["gaussian_stds"][i] if sched.get("kernel") == "post_flow_gaussian" else None


def _cm_std(sched, i):
    return sched["cm_stds"][i] if sched.get("kernel") == "cm_t0" else None


def _sde_std(sched, i):
    return sched["sde_stds"][i] if "sde_stds" in sched else None


@torch.no_grad()
def rollout(model, z, y, sched, noise_level, generator=None, correction="v_inst"):
    """
    Stochastic rollout. Returns the final latents and, for the stochastic transitions only,
    latents / next_latents [B, S, C, H, W] and log_probs [B, S].
    """
    x = z.float()
    latents, next_latents, log_probs, times = [], [], [], []
    for i in range(len(sched["t"])):
        t, r, h = sched["t"][i], sched["r"][i], sched["h"][i]
        if bool(sched["valid"][i]) and noise_level > 0:
            x_next, logp, _, _ = transition(model, x, y, t, r, h, noise_level, generator=generator,
                                            correction=correction, gaussian_std=_gaussian_std(sched, i),
                                            cm_std=_cm_std(sched, i), sde_std=_sde_std(sched, i))
            latents.append(x)
            next_latents.append(x_next)
            log_probs.append(logp)
            if sched.get("per_sample"):  # random grids: the transition times travel with the buffer
                times.append(torch.stack([t, r, h], dim=1))
        else:
            x_next = x + (_bt(r, x) - _bt(t, x)) * model_u(model, x, t, r, y).float()
        x = x_next
    out = {"final": x}
    if latents:
        out.update(
            latents=torch.stack(latents, 1), next_latents=torch.stack(next_latents, 1), log_probs=torch.stack(log_probs, 1)
        )
        if times:
            tr_h = torch.stack(times, 1)  # [B, S, 3]
            out.update(t=tr_h[..., 0], r=tr_h[..., 1], h=tr_h[..., 2])
    return out


@torch.no_grad()
def sample_deterministic(model, z, y, sched):
    """Deterministic MeanFlow sampling on the same nodes (noise level 0); num_steps=1 is plain 1-NFE."""
    return rollout(model, z, y, sched, noise_level=0.0)["final"]


def compute_log_prob(model, sample, j, sched, noise_level):
    """Re-evaluate log K_theta(x_next | x_t) of stochastic transition j under the current parameters."""
    idx = torch.nonzero(sched["valid"]).flatten()[j]
    if "t" in sample:  # per-sample random grids (random_node_schedule): times stored by rollout()
        t, r, h = sample["t"][:, j], sample["r"][:, j], sample["h"][:, j]
        cm_std = sched["cm_noise_level"] * r if sched.get("kernel") == "cm_t0" else None  # std = c r per sample
    else:
        t, r, h = sched["t"][idx], sched["r"][idx], sched["h"][idx]
        cm_std = _cm_std(sched, idx)
    return transition(
        model,
        sample["latents"][:, j],
        sample["labels"],
        t,
        r,
        h,
        noise_level,
        prev_sample=sample["next_latents"][:, j],
        gaussian_std=_gaussian_std(sched, idx),
        cm_std=cm_std,
        sde_std=_sde_std(sched, idx),
    )
