# Copied from https://github.com/kvablack/ddpo-pytorch/blob/main/ddpo_pytorch/diffusers_patch/ddim_with_logprob.py
# We adapt it from flow to flow matching.

import math
from typing import Optional, Union
import torch

from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler


def _as_batch_time(value, sample: torch.FloatTensor) -> torch.FloatTensor:
    batch_shape = (sample.shape[0], *([1] * (sample.ndim - 1)))
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=sample.device, dtype=torch.float32)
    value = value.to(device=sample.device, dtype=torch.float32)
    if value.ndim == 0:
        value = value.expand(sample.shape[0])
    return value.reshape(batch_shape)


def sde_step_with_logprob(
    self: FlowMatchEulerDiscreteScheduler,
    model_output: torch.FloatTensor,
    timestep: Union[float, torch.FloatTensor],
    sample: torch.FloatTensor,
    noise_level: float = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
    sde_type: Optional[str] = 'sde',
    return_sqrt_dt: Optional[bool] = False,
):
    """
    Predict the sample from the previous timestep by reversing the SDE. This function propagates the flow
    process from the learned model outputs (most often the predicted velocity).

    Args:
        model_output (`torch.FloatTensor`):
            The direct output from learned flow model.
        timestep (`float`):
            The current discrete timestep in the diffusion chain.
        sample (`torch.FloatTensor`):
            A current instance of a sample created by the diffusion process.
        generator (`torch.Generator`, *optional*):
            A random number generator.
    """
    # bf16 can overflow here when compute prev_sample_mean, we must convert all variable to fp32
    model_output=model_output.float()
    sample=sample.float()
    if prev_sample is not None:
        prev_sample=prev_sample.float()

    step_index = [self.index_for_timestep(t) for t in timestep]
    prev_step_index = [step+1 for step in step_index]
    sigma = self.sigmas[step_index].view(-1, *([1] * (len(sample.shape) - 1)))
    sigma_prev = self.sigmas[prev_step_index].view(-1, *([1] * (len(sample.shape) - 1)))
    sigma_max = self.sigmas[1].item()
    dt = sigma_prev - sigma

    if sde_type == 'sde':
        std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma)))*noise_level

        # our sde
        prev_sample_mean = sample*(1+std_dev_t**2/(2*sigma)*dt)+model_output*(1+std_dev_t**2*(1-sigma)/(2*sigma))*dt

        if prev_sample is None:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-1*dt) * variance_noise

        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * ((std_dev_t * torch.sqrt(-1*dt))**2))
            - torch.log(std_dev_t * torch.sqrt(-1*dt))
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
    
    elif sde_type == 'cps':
        std_dev_t = sigma_prev  * math.sin(noise_level * math.pi / 2) # sigma_t in paper
        pred_original_sample = sample - sigma * model_output # predicted x_0 in paper
        noise_estimate = sample + model_output * (1 - sigma) # predicted x_1 in paper
        prev_sample_mean = pred_original_sample * (1 - sigma_prev) + noise_estimate * torch.sqrt(sigma_prev**2 - std_dev_t**2)

        if prev_sample is None:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + std_dev_t * variance_noise

        # remove all constants
        log_prob = -((prev_sample.detach() - prev_sample_mean) ** 2)

    # mean along all but batch dimension
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    
    if return_sqrt_dt:
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, torch.sqrt(-1*dt)
    return prev_sample, log_prob, prev_sample_mean, std_dev_t



def meanflow_renoise_step_with_logprob(
    model_output: torch.FloatTensor,
    sample: torch.FloatTensor,
    t: Union[float, torch.FloatTensor],
    r: Union[float, torch.FloatTensor],
    s: Union[float, torch.FloatTensor],
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
    variance_noise: Optional[torch.FloatTensor] = None,
):
    """One MeanFlow overshoot-and-renoise transition.

    Alibaba MeanFlow uses noise=1 and data=0, so denoising times satisfy
    t > r > s. model_output must be predicted for t -> s, i.e. the
    transformer should receive timestep=t and timestep2=t-s.
    """
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    batch_shape = (sample.shape[0], *([1] * (sample.ndim - 1)))
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=sample.device, dtype=torch.float32)
    if not torch.is_tensor(r):
        r = torch.tensor(r, device=sample.device, dtype=torch.float32)
    if not torch.is_tensor(s):
        s = torch.tensor(s, device=sample.device, dtype=torch.float32)

    t = t.to(device=sample.device, dtype=torch.float32)
    r = r.to(device=sample.device, dtype=torch.float32)
    s = s.to(device=sample.device, dtype=torch.float32)
    if t.ndim == 0:
        t = t.expand(sample.shape[0])
    if r.ndim == 0:
        r = r.expand(sample.shape[0])
    if s.ndim == 0:
        s = s.expand(sample.shape[0])
    t = t.reshape(batch_shape)
    r = r.reshape(batch_shape)
    s = s.reshape(batch_shape)

    if not torch.all((t > r) & (r > s)):
        raise ValueError("MeanFlow renoise expects denoising times t > r > s under noise=1,data=0 convention")

    x_s = sample + (s - t) * model_output
    coef_x = (1 - r) / (1 - s)
    std_dev_t = (r - s) / (1 - s)
    prev_sample_mean = coef_x * x_s

    if prev_sample is None:
        if variance_noise is None:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
        else:
            variance_noise = variance_noise.to(device=model_output.device, dtype=model_output.dtype)
        prev_sample = prev_sample_mean + std_dev_t * variance_noise

    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t ** 2))
        - torch.log(std_dev_t)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, std_dev_t



def meanflow_post_flow_sde_step_with_logprob(
    model_output: torch.FloatTensor,
    self_velocity: torch.FloatTensor,
    sample: torch.FloatTensor,
    t: Union[float, torch.FloatTensor],
    r: Union[float, torch.FloatTensor],
    h: Union[float, torch.FloatTensor],
    noise_level: float = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
):
    """MeanFlow flow-map step followed by ODE-to-SDE correction.

    Time convention is noise=1, data=0. model_output is u_{t->r}(x_t).
    self_velocity is u_{r->r}(x_r) and is treated as stop-gradient.
    h is an external positive step-size schedule, not necessarily t-r.
    """
    if noise_level < 0.0:
        raise ValueError("MeanFlow post-flow SDE expects non-negative noise_level")

    model_output = model_output.float()
    self_velocity = self_velocity.detach().float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    t = _as_batch_time(t, sample)
    r = _as_batch_time(r, sample)
    h = _as_batch_time(h, sample)

    if not torch.all((t > r) & (r >= 0) & (r < 1) & (t <= 1) & (h >= 0)):
        raise ValueError("MeanFlow post-flow SDE expects 1 >= t > r >= 0, r < 1, and h >= 0")

    x_r = sample + (r - t) * model_output
    one_minus_r = torch.clamp(1 - r, min=1e-6)
    prev_sample_mean = x_r - h * (noise_level**2) / one_minus_r * (x_r + one_minus_r * self_velocity)
    step_std = noise_level * torch.sqrt(torch.clamp(2 * h * r / one_minus_r, min=0.0))

    if torch.any(step_std <= 0):
        if prev_sample is None and torch.all(step_std == 0):
            prev_sample = prev_sample_mean
            log_prob = torch.zeros(sample.shape[0], device=sample.device, dtype=torch.float32)
            return prev_sample, log_prob, prev_sample_mean, step_std
        raise ValueError("MeanFlow post-flow SDE has zero variance; skip deterministic steps for log-prob training")

    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + step_std * variance_noise

    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (step_std**2))
        - torch.log(step_std)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, step_std



def meanflow_endpoint_sde_step_with_logprob(
    model_output: torch.FloatTensor,
    sample: torch.FloatTensor,
    t: Union[float, torch.FloatTensor],
    r: Union[float, torch.FloatTensor],
    s: Union[float, torch.FloatTensor],
    noise_level: float = 0.7,
    detach_m1: bool = True,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
):
    """MeanFlow endpoint-SDE transition.

    Time convention is noise=1, data=0. The transformer output is the average
    velocity for t -> s. We first predict the cleaner anchor x_s, extrapolate
    the same secant line to the noise endpoint m_1, then sample x_r.
    """
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    t = _as_batch_time(t, sample)
    r = _as_batch_time(r, sample)
    s = _as_batch_time(s, sample)

    if not torch.all((t > r) & (r > s) & (s >= 0) & (t <= 1)):
        raise ValueError("MeanFlow endpoint-SDE expects denoising times 1 >= t > r > s >= 0")

    x_s = sample + (s - t) * model_output
    m_1 = sample + (1 - t) * model_output
    if detach_m1:
        m_1 = m_1.detach()

    k = (r - s) / (1 - s)
    prev_sample_mean = (1 - k) * x_s + k * (1 - noise_level**2 / 2) * m_1
    step_std = noise_level * torch.sqrt(torch.clamp(k * s, min=0.0))
    if torch.any(step_std <= 0):
        if prev_sample is None and torch.all(step_std == 0):
            prev_sample = prev_sample_mean
            log_prob = torch.zeros(sample.shape[0], device=sample.device, dtype=torch.float32)
            return prev_sample, log_prob, prev_sample_mean, step_std
        raise ValueError("MeanFlow endpoint-SDE has zero variance; use noise_level > 0 for stochastic log-prob training")

    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + step_std * variance_noise

    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (step_std**2))
        - torch.log(step_std)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, step_std



def meanflow_cm_t0_step_with_logprob(
    model_output: torch.FloatTensor,
    sample: torch.FloatTensor,
    t: Union[float, torch.FloatTensor],
    r: Union[float, torch.FloatTensor],
    noise_level: float = 1.0,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
):
    """MeanFlow consistency-style transition with target t -> 0.

    Time convention is noise=1, data=0. The transformer output is the average
    velocity queried with target time 0. We use it to estimate the clean endpoint
    and then sample x_r = (1-r) * x0_hat + noise_level * r * eps.
    """
    if noise_level < 0.0:
        raise ValueError("MeanFlow cm_t0 expects non-negative noise_level")

    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    t = _as_batch_time(t, sample)
    r = _as_batch_time(r, sample)

    if not torch.all((t >= r) & (r >= 0) & (t <= 1)):
        raise ValueError("MeanFlow cm_t0 expects denoising times 1 >= t >= r >= 0")

    x0_hat = sample - t * model_output
    prev_sample_mean = (1 - r) * x0_hat
    step_std = noise_level * r

    if torch.any(step_std <= 0):
        if prev_sample is None and torch.all(step_std == 0):
            prev_sample = prev_sample_mean
            log_prob = torch.zeros(sample.shape[0], device=sample.device, dtype=torch.float32)
            return prev_sample, log_prob, prev_sample_mean, step_std
        raise ValueError("MeanFlow cm_t0 has zero variance; skip deterministic r=0 steps for log-prob training")

    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + step_std * variance_noise

    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (step_std**2))
        - torch.log(step_std)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, step_std



def flow_sde_step_with_logprob_from_sigmas(
    model_output: torch.FloatTensor,
    sample: torch.FloatTensor,
    sigma: Union[float, torch.FloatTensor],
    sigma_next: Union[float, torch.FloatTensor],
    noise_level: float = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
):
    """Flow ODE-to-SDE transition for explicit sigma values.

    This is the same drift/noise formula as sde_step_with_logprob(..., sde_type="sde"),
    but it does not require sigma and sigma_next to be entries in scheduler.sigmas.
    """
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    batch_shape = (sample.shape[0], *([1] * (sample.ndim - 1)))
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(sigma, device=sample.device, dtype=torch.float32)
    if not torch.is_tensor(sigma_next):
        sigma_next = torch.tensor(sigma_next, device=sample.device, dtype=torch.float32)

    sigma = sigma.to(device=sample.device, dtype=torch.float32)
    sigma_next = sigma_next.to(device=sample.device, dtype=torch.float32)
    if sigma.ndim == 0:
        sigma = sigma.expand(sample.shape[0])
    if sigma_next.ndim == 0:
        sigma_next = sigma_next.expand(sample.shape[0])
    sigma = sigma.reshape(batch_shape)
    sigma_next = sigma_next.reshape(batch_shape)

    if not torch.all((sigma > sigma_next) & (sigma > 0) & (sigma < 1)):
        raise ValueError("flow_sde_step_with_logprob_from_sigmas expects 1 > sigma > sigma_next >= 0")

    dt = sigma_next - sigma
    std_dev_t = torch.sqrt(sigma / (1 - sigma)) * noise_level
    prev_sample_mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )

    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-dt) * variance_noise

    step_std = std_dev_t * torch.sqrt(-dt)
    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (step_std**2))
        - torch.log(step_std)
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device, dtype=torch.float32)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, std_dev_t
