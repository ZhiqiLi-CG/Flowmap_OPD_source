from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps

from .sd3_sde_with_logprob import (
    flow_sde_step_with_logprob_from_sigmas,
    meanflow_cm_t0_step_with_logprob,
    meanflow_endpoint_sde_step_with_logprob,
    meanflow_post_flow_sde_step_with_logprob,
    meanflow_renoise_step_with_logprob,
)


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def shift_base_sigmas(scheduler, base_sigmas: torch.Tensor, mu: Optional[float]) -> torch.Tensor:
    base_sigmas = base_sigmas.to(dtype=torch.float32)
    if getattr(scheduler.config, "use_dynamic_shifting", False):
        if mu is None:
            raise ValueError("mu is required when scheduler.use_dynamic_shifting=True")
        return scheduler.time_shift(mu, 1.0, base_sigmas)

    shift = scheduler.config.get("shift", 1.0)
    return shift * base_sigmas / (1 + (shift - 1) * base_sigmas)


def prepare_flowmap_deltas(flowmap_delta, num_steps: int, device, allow_terminal_zero: bool = False) -> torch.Tensor:
    if torch.is_tensor(flowmap_delta):
        deltas = flowmap_delta.to(device=device, dtype=torch.float32).flatten()
    elif isinstance(flowmap_delta, (list, tuple)):
        deltas = torch.tensor(flowmap_delta, device=device, dtype=torch.float32).flatten()
    else:
        deltas = torch.tensor([float(flowmap_delta)], device=device, dtype=torch.float32)

    if deltas.numel() == 1:
        deltas = deltas.expand(num_steps)
    elif allow_terminal_zero and deltas.numel() == num_steps - 1:
        deltas = torch.cat([deltas, torch.zeros(1, device=device, dtype=torch.float32)])
    elif deltas.numel() != num_steps:
        expected = f"{num_steps - 1} or {num_steps}" if allow_terminal_zero else str(num_steps)
        raise ValueError(f"flowmap_delta must be a scalar or have length {expected}, got {deltas.numel()}")
    if torch.any(deltas < 0):
        raise ValueError("flowmap_delta values must be non-negative")
    return deltas


def prepare_flowmap_ks(flowmap_k, num_steps: int, device, allow_terminal_zero: bool = False) -> torch.Tensor:
    if torch.is_tensor(flowmap_k):
        ks = flowmap_k.to(device=device, dtype=torch.float32).flatten()
    elif isinstance(flowmap_k, (list, tuple)):
        ks = torch.tensor(flowmap_k, device=device, dtype=torch.float32).flatten()
    else:
        ks = torch.tensor([float(flowmap_k)], device=device, dtype=torch.float32)

    if ks.numel() == 1:
        if allow_terminal_zero:
            ks = torch.cat([ks.expand(num_steps - 1), torch.zeros(1, device=device, dtype=torch.float32)])
        else:
            ks = ks.expand(num_steps)
    elif allow_terminal_zero and ks.numel() == num_steps - 1:
        ks = torch.cat([ks, torch.zeros(1, device=device, dtype=torch.float32)])
    elif ks.numel() != num_steps:
        expected = f"{num_steps - 1} or {num_steps}" if allow_terminal_zero else str(num_steps)
        raise ValueError(f"flowmap_k must be a scalar or have length {expected}, got {ks.numel()}")
    if torch.any((ks < 0) | (ks >= 1)):
        raise ValueError("flowmap_k values must be in [0, 1)")
    return ks


def prepare_flowmap_sde_hs(
    scheduler,
    device,
    mu: Optional[float],
    num_steps: int,
    flowmap_sde_h_schedule=None,
    flowmap_sde_h_num_steps: int = 6,
    default_h_sigmas: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if flowmap_sde_h_schedule is None:
        if default_h_sigmas is None:
            raise ValueError("default_h_sigmas must be provided when flowmap_sde_h_schedule is None")
        hs = default_h_sigmas.to(device=device, dtype=torch.float32).flatten()
    elif torch.is_tensor(flowmap_sde_h_schedule):
        hs = flowmap_sde_h_schedule.to(device=device, dtype=torch.float32).flatten()
    elif isinstance(flowmap_sde_h_schedule, (list, tuple)):
        hs = torch.tensor(flowmap_sde_h_schedule, device=device, dtype=torch.float32).flatten()
    else:
        hs = torch.tensor([float(flowmap_sde_h_schedule)], device=device, dtype=torch.float32)

    if hs.numel() == 1:
        hs = hs.expand(num_steps)
    elif hs.numel() == num_steps - 1:
        hs = torch.cat([hs, torch.zeros(1, device=device, dtype=torch.float32)])
    elif hs.numel() >= num_steps:
        hs = hs[:num_steps]
    else:
        raise ValueError(f"flowmap_sde_h_schedule must be scalar or have at least {num_steps - 1} values, got {hs.numel()}")
    if torch.any(hs < 0):
        raise ValueError("flowmap_sde_h_schedule values must be non-negative")
    return hs


def unshift_base_sigmas(scheduler, shifted_sigmas: torch.Tensor, mu: Optional[float]) -> torch.Tensor:
    shifted_sigmas = shifted_sigmas.to(dtype=torch.float32)
    lo = torch.zeros_like(shifted_sigmas)
    hi = torch.ones_like(shifted_sigmas)
    for _ in range(40):
        mid = (lo + hi) * 0.5
        shifted_mid = shift_base_sigmas(scheduler, mid, mu).to(device=shifted_sigmas.device, dtype=torch.float32)
        lo = torch.where(shifted_mid < shifted_sigmas, mid, lo)
        hi = torch.where(shifted_mid >= shifted_sigmas, mid, hi)
    return (lo + hi) * 0.5


def prepare_flowmap_timesteps(
    scheduler,
    num_inference_steps: int,
    device,
    image_seq_len: int,
    flowmap_delta: float,
    flowmap_k: Optional[float] = None,
    randomize_nodes: bool = False,
    min_node_gap: float = 0.0,
    final_step_mode: str = "deterministic",
    final_sde_delta: Optional[float] = None,
    terminal_base_sigma: Optional[float] = None,
    flowmap_sde_h_schedule=None,
    flowmap_sde_h_num_steps: int = 6,
    flowmap_kernel_type: str = "renoise",
):
    if randomize_nodes:
        if min_node_gap < 0:
            raise ValueError("min_node_gap must be non-negative")
        if min_node_gap * num_inference_steps >= 1.0:
            raise ValueError("min_node_gap is too large for num_inference_steps")
        free_mass = 1.0 - min_node_gap * num_inference_steps
        raw = np.random.exponential(scale=1.0, size=num_inference_steps).astype(np.float32)
        gaps = min_node_gap + free_mass * raw / raw.sum()
        base_nodes = np.concatenate([[1.0], 1.0 - np.cumsum(gaps)]).astype(np.float32)
        base_nodes[-1] = 0.0
        base_sigmas_np = base_nodes[:-1]
    else:
        terminal = 1.0 / num_inference_steps if terminal_base_sigma is None else float(terminal_base_sigma)
        if terminal <= 0.0 or terminal >= 1.0:
            raise ValueError("terminal_base_sigma must be in (0, 1)")
        base_sigmas_np = np.linspace(1.0, terminal, num_inference_steps, dtype=np.float32)
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    timesteps, num_inference_steps = retrieve_timesteps(
        scheduler,
        num_inference_steps,
        device,
        sigmas=base_sigmas_np,
        mu=mu,
    )

    base_sigmas = torch.tensor(
        list(base_sigmas_np) + [0.0],
        device=device,
        dtype=torch.float32,
    )
    shifted_sigmas = scheduler.sigmas.to(device=device, dtype=torch.float32)[: num_inference_steps + 1]

    base_t_sigmas = base_sigmas[:-1]
    r_base_sigmas = base_sigmas[1:].clone()
    t_sigmas = shifted_sigmas[:-1]
    r_sigmas = shifted_sigmas[1:].clone()
    flowmap_deltas = None
    flowmap_ks = None
    if flowmap_k is None:
        flowmap_deltas = prepare_flowmap_deltas(
            flowmap_delta,
            num_inference_steps,
            device,
            allow_terminal_zero=(final_step_mode == "deterministic"),
        )
    else:
        flowmap_ks = prepare_flowmap_ks(
            flowmap_k,
            num_inference_steps,
            device,
            allow_terminal_zero=(final_step_mode == "deterministic"),
        )

    if final_step_mode in ("final_tail_sde", "final_tail_ode"):
        if final_sde_delta is None:
            if flowmap_deltas is None:
                raise ValueError("final_sde_delta must be set when using flowmap_k with final-tail modes")
            final_sde_delta = float(flowmap_deltas[-1].item())
        else:
            final_sde_delta = final_sde_delta
        if final_sde_delta <= 0 or final_sde_delta >= 1:
            raise ValueError("final_sde_delta must be in (0, 1)")
        tail_base_sigma = torch.tensor(float(final_sde_delta), device=device, dtype=torch.float32)
        final_t_base_sigma = base_t_sigmas[-1]
        if not bool(tail_base_sigma < final_t_base_sigma):
            raise ValueError("final_sde_delta must be smaller than the fourth flowmap step's start sigma")
        tail_sigma = shift_base_sigmas(scheduler, tail_base_sigma.reshape(1), mu).to(device=device, dtype=torch.float32)[0]
        r_base_sigmas[-1] = tail_base_sigma
        r_sigmas[-1] = tail_sigma
    elif final_step_mode != "deterministic":
        raise ValueError(f"unknown flowmap final_step_mode: {final_step_mode}")

    if flowmap_ks is None:
        s_base_sigmas = torch.clamp(r_base_sigmas - flowmap_deltas, min=0.0)
        if final_step_mode in ("final_tail_sde", "final_tail_ode"):
            s_base_sigmas[-1] = 0.0
        valid_mask = s_base_sigmas < r_base_sigmas
        s_sigmas = shift_base_sigmas(scheduler, s_base_sigmas, mu).to(device=device, dtype=torch.float32)
        s_sigmas = torch.where(valid_mask, s_sigmas, r_sigmas)
    else:
        valid_mask = flowmap_ks > 0
        safe_denom = torch.clamp(1.0 - flowmap_ks, min=1e-6)
        s_sigmas = (r_sigmas - flowmap_ks) / safe_denom
        invalid = valid_mask & ((s_sigmas < 0) | (s_sigmas >= r_sigmas))
        if torch.any(invalid):
            bad = torch.nonzero(invalid, as_tuple=False).flatten().tolist()
            raise ValueError(f"flowmap_k must be smaller than shifted r_sigma for stochastic steps; bad indices: {bad}")
        s_sigmas = torch.where(valid_mask, s_sigmas, r_sigmas)
        s_base_sigmas = unshift_base_sigmas(scheduler, s_sigmas, mu).to(device=device, dtype=torch.float32)
        s_base_sigmas = torch.where(valid_mask, s_base_sigmas, r_base_sigmas)
        flowmap_deltas = torch.clamp(r_base_sigmas - s_base_sigmas, min=0.0)

    final_sde_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
    final_sde_tail_base_sigmas = r_base_sigmas.clone()
    final_sde_tail_sigmas = r_sigmas.clone()
    if final_step_mode in ("final_tail_sde", "final_tail_ode"):
        data_sigma = torch.zeros(1, device=device, dtype=torch.float32)
        base_t_sigmas = torch.cat([base_t_sigmas, r_base_sigmas[-1:].clone()])
        r_base_sigmas = torch.cat([r_base_sigmas, data_sigma])
        s_base_sigmas = torch.cat([s_base_sigmas, data_sigma])
        t_sigmas = torch.cat([t_sigmas, r_sigmas[-1:].clone()])
        r_sigmas = torch.cat([r_sigmas, data_sigma])
        s_sigmas = torch.cat([s_sigmas, data_sigma])
        valid_mask = torch.cat([valid_mask, torch.zeros(1, device=device, dtype=torch.bool)])
        final_sde_mask = torch.cat([final_sde_mask, torch.ones(1, device=device, dtype=torch.bool)])
        final_sde_tail_base_sigmas = torch.cat([final_sde_tail_base_sigmas, base_t_sigmas[-1:].clone()])
        final_sde_tail_sigmas = torch.cat([final_sde_tail_sigmas, t_sigmas[-1:].clone()])
        final_timestep = (t_sigmas[-1:] * 1000.0).to(device=device, dtype=timesteps.dtype)
        timesteps = torch.cat([timesteps, final_timestep])

    if flowmap_kernel_type == "post_flow_sde":
        valid_mask = (r_sigmas > 0) & (~final_sde_mask)
        s_sigmas = r_sigmas.clone()
        s_base_sigmas = r_base_sigmas.clone()
        flowmap_deltas = torch.zeros_like(r_base_sigmas)

    h_sigmas = prepare_flowmap_sde_hs(
        scheduler,
        device,
        mu,
        len(t_sigmas),
        flowmap_sde_h_schedule=flowmap_sde_h_schedule,
        flowmap_sde_h_num_steps=flowmap_sde_h_num_steps,
        default_h_sigmas=torch.clamp(t_sigmas - r_sigmas, min=0.0),
    )
    h_sigmas = torch.where(valid_mask, h_sigmas, torch.zeros_like(h_sigmas))

    flowmap_times = {
        "mu": mu,
        "base_t_sigmas": base_t_sigmas,
        "base_r_sigmas": r_base_sigmas,
        "base_s_sigmas": s_base_sigmas,
        "base_flowmap_deltas": flowmap_deltas,
        "flowmap_ks": torch.where(valid_mask, (r_sigmas - s_sigmas) / torch.clamp(1.0 - s_sigmas, min=1e-6), torch.zeros_like(r_sigmas)),
        "t_sigmas": t_sigmas,
        "r_sigmas": r_sigmas,
        "s_sigmas": s_sigmas,
        "h_sigmas": h_sigmas,
        "valid_mask": valid_mask,
        "final_sde_mask": final_sde_mask,
        "final_sde_tail_base_sigmas": final_sde_tail_base_sigmas,
        "final_sde_tail_sigmas": final_sde_tail_sigmas,
        "timesteps": timesteps,
    }
    return timesteps, num_inference_steps, flowmap_times


def meanflow_transformer_forward(
    transformer,
    latents: torch.FloatTensor,
    t_sigma: torch.FloatTensor,
    target_sigma: torch.FloatTensor,
    guidance: Optional[torch.FloatTensor],
    prompt_embeds: torch.FloatTensor,
    pooled_prompt_embeds: torch.FloatTensor,
    text_ids: torch.FloatTensor,
    image_ids: torch.FloatTensor,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
):
    batch_size = latents.shape[0]
    t_sigma = t_sigma.to(device=latents.device, dtype=torch.float32)
    target_sigma = target_sigma.to(device=latents.device, dtype=torch.float32)
    if t_sigma.ndim == 0:
        t_sigma = t_sigma.expand(batch_size)
    if target_sigma.ndim == 0:
        target_sigma = target_sigma.expand(batch_size)

    timestep = (t_sigma * 1000.0).to(latents.dtype)
    target_timestep = (target_sigma * 1000.0).to(latents.dtype)
    if text_ids.ndim == 3:
        text_ids = text_ids[0]
    if image_ids.ndim == 3:
        image_ids = image_ids[0]

    return transformer(
        hidden_states=latents,
        timestep=timestep.flatten() / 1000.0,
        timestep2=(timestep - target_timestep).flatten() / 1000.0,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        joint_attention_kwargs=joint_attention_kwargs,
        return_dict=False,
    )[0]


def meanflow_final_tail_sde_transition_with_logprob(
    transformer,
    latents: torch.FloatTensor,
    t_sigma: torch.FloatTensor,
    guidance: Optional[torch.FloatTensor],
    prompt_embeds: torch.FloatTensor,
    pooled_prompt_embeds: torch.FloatTensor,
    text_ids: torch.FloatTensor,
    image_ids: torch.FloatTensor,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    noise_level: float = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
):
    data_sigma = torch.zeros_like(t_sigma, device=latents.device, dtype=torch.float32)
    model_tail = meanflow_transformer_forward(
        transformer,
        latents,
        t_sigma,
        t_sigma,
        guidance,
        prompt_embeds,
        pooled_prompt_embeds,
        text_ids,
        image_ids,
        joint_attention_kwargs,
    )
    return flow_sde_step_with_logprob_from_sigmas(
        model_tail,
        latents,
        t_sigma,
        data_sigma,
        noise_level=noise_level,
        prev_sample=prev_sample,
        generator=generator,
    )


def meanflow_compute_log_prob(
    transformer,
    pipeline,
    sample,
    j: int,
    guidance_scale: float,
    final_sde_noise_level: float = 0.7,
    flowmap_kernel_type: str = "renoise",
    flowmap_endpoint_noise_level: float = 0.7,
    flowmap_endpoint_detach_m1: bool = True,
    flowmap_post_sde_noise_level: Optional[float] = None,
):
    latents = sample["latents"][:, j]
    batch_size = latents.shape[0]

    def time_at(key):
        value = sample[key]
        if value.ndim == 1:
            return value[j].expand(batch_size)
        return value[:, j]

    valid_mask = time_at("valid_mask") if "valid_mask" in sample else torch.ones(batch_size, device=latents.device, dtype=torch.bool)
    if "final_sde_mask" in sample:
        final_sde_mask = time_at("final_sde_mask")
    else:
        final_sde_mask = torch.zeros(batch_size, device=latents.device, dtype=torch.bool)
    if not torch.all(valid_mask | final_sde_mask):
        raise ValueError("flow-map GRPO logprob is only defined for stochastic steps; skip deterministic steps")

    device = latents.device
    dtype = latents.dtype
    t_sigma = time_at("t_sigmas")
    r_sigma = time_at("r_sigmas")
    s_sigma = time_at("s_sigmas")
    h_sigma = time_at("h_sigmas") if "h_sigmas" in sample else torch.clamp(t_sigma - r_sigma, min=0.0)
    transformer_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    if transformer_config.guidance_embeds:
        guidance = torch.full([batch_size], guidance_scale, device=device, dtype=torch.float32).to(dtype)
    else:
        guidance = None

    if torch.all(final_sde_mask):
        return meanflow_final_tail_sde_transition_with_logprob(
            transformer,
            latents,
            t_sigma,
            guidance,
            sample["prompt_embeds"],
            sample["pooled_prompt_embeds"],
            sample["text_ids"],
            sample["image_ids"],
            noise_level=final_sde_noise_level,
            prev_sample=sample["next_latents"][:, j],
        )
    if not torch.all(valid_mask):
        raise ValueError("mixed valid/final-sde masks are not supported within one timestep batch")

    if flowmap_kernel_type == "cm_t0":
        model_target_sigma = torch.zeros_like(t_sigma)
    elif flowmap_kernel_type == "post_flow_sde":
        model_target_sigma = r_sigma
    else:
        model_target_sigma = s_sigma
    model_pred = meanflow_transformer_forward(
        transformer,
        latents,
        t_sigma,
        model_target_sigma,
        guidance,
        sample["prompt_embeds"],
        sample["pooled_prompt_embeds"],
        sample["text_ids"],
        sample["image_ids"],
    )
    if flowmap_kernel_type == "post_flow_sde":
        batch_shape = (latents.shape[0], *([1] * (latents.ndim - 1)))
        x_r = latents.float() + (r_sigma.reshape(batch_shape) - t_sigma.reshape(batch_shape)) * model_pred.float()
        with torch.no_grad():
            self_velocity = meanflow_transformer_forward(
                transformer,
                x_r.detach().to(dtype=latents.dtype),
                r_sigma,
                r_sigma,
                guidance,
                sample["prompt_embeds"],
                sample["pooled_prompt_embeds"],
                sample["text_ids"],
                sample["image_ids"],
            )
        return meanflow_post_flow_sde_step_with_logprob(
            model_pred,
            self_velocity,
            latents,
            t_sigma,
            r_sigma,
            h_sigma,
            noise_level=flowmap_post_sde_noise_level if flowmap_post_sde_noise_level is not None else flowmap_endpoint_noise_level,
            prev_sample=sample["next_latents"][:, j],
        )
    if flowmap_kernel_type == "cm_t0":
        return meanflow_cm_t0_step_with_logprob(
            model_pred,
            latents,
            t_sigma,
            r_sigma,
            noise_level=flowmap_endpoint_noise_level,
            prev_sample=sample["next_latents"][:, j],
        )
    if flowmap_kernel_type == "endpoint_sde":
        return meanflow_endpoint_sde_step_with_logprob(
            model_pred,
            latents,
            t_sigma,
            r_sigma,
            s_sigma,
            noise_level=flowmap_endpoint_noise_level,
            detach_m1=flowmap_endpoint_detach_m1,
            prev_sample=sample["next_latents"][:, j],
        )
    if flowmap_kernel_type != "renoise":
        raise ValueError(f"unknown flowmap_kernel_type: {flowmap_kernel_type}")
    return meanflow_renoise_step_with_logprob(
        model_pred,
        latents,
        t_sigma,
        r_sigma,
        s_sigma,
        prev_sample=sample["next_latents"][:, j],
    )


@torch.no_grad()
def meanflow_pipeline_with_logprob(
    self,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 4,
    guidance_scale: float = 3.5,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 512,
    flowmap_delta: float = 0.01,
    flowmap_k: Optional[float] = None,
    flowmap_random_nodes: bool = False,
    flowmap_min_node_gap: float = 0.0,
    flowmap_terminal_base_sigma: Optional[float] = None,
    flowmap_final_step_target_self: bool = False,
    flowmap_final_step_mode: str = "deterministic",
    flowmap_final_sde_delta: Optional[float] = None,
    flowmap_final_sde_noise_level: float = 0.7,
    flowmap_correlated_noise: bool = False,
    flowmap_kernel_type: str = "renoise",
    flowmap_endpoint_noise_level: float = 0.7,
    flowmap_endpoint_detach_m1: bool = True,
    flowmap_post_sde_noise_level: Optional[float] = None,
    flowmap_sde_h_schedule=None,
    flowmap_sde_h_num_steps: int = 6,
):
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor
    self.check_inputs(
        prompt,
        prompt_2,
        height,
        width,
        num_inference_steps=num_inference_steps,
        timesteps=None,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        max_sequence_length=max_sequence_length,
    )

    self._guidance_scale = guidance_scale
    self._joint_attention_kwargs = joint_attention_kwargs
    self._interrupt = False

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device
    lora_scale = self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
    prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        lora_scale=lora_scale,
    )

    num_channels_latents = self.transformer.config.in_channels // 4
    latents, latent_image_ids = self.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )

    timesteps, num_inference_steps, flowmap_times = prepare_flowmap_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        latents.shape[1],
        flowmap_delta,
        flowmap_k=flowmap_k,
        randomize_nodes=flowmap_random_nodes,
        min_node_gap=flowmap_min_node_gap,
        final_step_mode=flowmap_final_step_mode,
        final_sde_delta=flowmap_final_sde_delta,
        terminal_base_sigma=flowmap_terminal_base_sigma,
        flowmap_sde_h_schedule=flowmap_sde_h_schedule,
        flowmap_sde_h_num_steps=flowmap_sde_h_num_steps,
        flowmap_kernel_type=flowmap_kernel_type,
    )
    num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
    self._num_timesteps = len(timesteps)

    if self.transformer.config.guidance_embeds:
        guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
        guidance = guidance.expand(latents.shape[0]).to(prompt_embeds.dtype)
    else:
        guidance = None

    correlated_variance_noise = latents.float() if flowmap_correlated_noise else None
    all_latents = [latents]
    all_log_probs = []
    self.scheduler.set_begin_index(0)
    total_flow_steps = len(flowmap_times["t_sigmas"])
    with self.progress_bar(total=total_flow_steps) as progress_bar:
        for i in range(total_flow_steps):
            if self.interrupt:
                continue

            t_sigma = flowmap_times["t_sigmas"][i]
            r_sigma = flowmap_times["r_sigmas"][i]
            s_sigma = flowmap_times["s_sigmas"][i]
            latents_dtype = latents.dtype

            if bool(flowmap_times["valid_mask"][i].item()):
                if flowmap_kernel_type == "cm_t0":
                    model_target_sigma = torch.zeros_like(t_sigma)
                elif flowmap_kernel_type == "post_flow_sde":
                    model_target_sigma = r_sigma
                else:
                    model_target_sigma = s_sigma
                model_pred = meanflow_transformer_forward(
                    self.transformer,
                    latents,
                    t_sigma,
                    model_target_sigma,
                    guidance,
                    prompt_embeds,
                    pooled_prompt_embeds,
                    text_ids,
                    latent_image_ids,
                    self.joint_attention_kwargs,
                )
                if flowmap_kernel_type == "cm_t0":
                    latents, log_prob, _, _ = meanflow_cm_t0_step_with_logprob(
                        model_pred,
                        latents,
                        t_sigma,
                        r_sigma,
                        noise_level=flowmap_endpoint_noise_level,
                        generator=generator,
                    )
                elif flowmap_kernel_type == "endpoint_sde":
                    latents, log_prob, _, _ = meanflow_endpoint_sde_step_with_logprob(
                        model_pred,
                        latents,
                        t_sigma,
                        r_sigma,
                        s_sigma,
                        noise_level=flowmap_endpoint_noise_level,
                        detach_m1=flowmap_endpoint_detach_m1,
                        generator=generator,
                    )
                elif flowmap_kernel_type == "post_flow_sde":
                    batch_shape = (latents.shape[0], *([1] * (latents.ndim - 1)))
                    time_shape = (1, *([1] * (latents.ndim - 1)))
                    r_b = r_sigma.to(device=latents.device, dtype=torch.float32).reshape(time_shape).expand(batch_shape)
                    t_b = t_sigma.to(device=latents.device, dtype=torch.float32).reshape(time_shape).expand(batch_shape)
                    x_r = latents.float() + (r_b - t_b) * model_pred.float()
                    post_noise_level = flowmap_post_sde_noise_level if flowmap_post_sde_noise_level is not None else flowmap_endpoint_noise_level
                    if post_noise_level == 0:
                        latents = x_r.to(dtype=latents_dtype)
                        log_prob = torch.zeros(latents.shape[0], device=device, dtype=torch.float32)
                    else:
                        self_velocity = meanflow_transformer_forward(
                            self.transformer,
                            x_r.detach().to(dtype=latents_dtype),
                            r_sigma,
                            r_sigma,
                            guidance,
                            prompt_embeds,
                            pooled_prompt_embeds,
                            text_ids,
                            latent_image_ids,
                            self.joint_attention_kwargs,
                        )
                        latents, log_prob, _, _ = meanflow_post_flow_sde_step_with_logprob(
                            model_pred,
                            self_velocity,
                            latents,
                            t_sigma,
                            r_sigma,
                            flowmap_times["h_sigmas"][i],
                            noise_level=post_noise_level,
                            generator=generator,
                        )
                elif flowmap_kernel_type == "renoise":
                    latents, log_prob, _, _ = meanflow_renoise_step_with_logprob(
                        model_pred,
                        latents,
                        t_sigma,
                        r_sigma,
                        s_sigma,
                        generator=generator,
                        variance_noise=correlated_variance_noise,
                    )
                else:
                    raise ValueError(f"unknown flowmap_kernel_type: {flowmap_kernel_type}")
            elif bool(flowmap_times["final_sde_mask"][i].item()):
                model_pred = meanflow_transformer_forward(
                    self.transformer,
                    latents,
                    t_sigma,
                    t_sigma,
                    guidance,
                    prompt_embeds,
                    pooled_prompt_embeds,
                    text_ids,
                    latent_image_ids,
                    self.joint_attention_kwargs,
                )
                if flowmap_final_step_mode == "final_tail_ode":
                    latents = (latents.float() + (r_sigma - t_sigma) * model_pred.float()).to(model_pred.dtype)
                    log_prob = torch.zeros(latents.shape[0], device=device, dtype=torch.float32)
                else:
                    latents, log_prob, _, _ = flow_sde_step_with_logprob_from_sigmas(
                        model_pred,
                        latents,
                        t_sigma,
                        r_sigma,
                        noise_level=flowmap_final_sde_noise_level,
                        generator=generator,
                    )
            else:
                if flowmap_kernel_type == "cm_t0":
                    model_pred = meanflow_transformer_forward(
                        self.transformer,
                        latents,
                        t_sigma,
                        torch.zeros_like(t_sigma),
                        guidance,
                        prompt_embeds,
                        pooled_prompt_embeds,
                        text_ids,
                        latent_image_ids,
                        self.joint_attention_kwargs,
                    )
                    latents, log_prob, _, _ = meanflow_cm_t0_step_with_logprob(
                        model_pred,
                        latents,
                        t_sigma,
                        r_sigma,
                        noise_level=flowmap_endpoint_noise_level,
                        generator=generator,
                    )
                else:
                    target_sigma = (
                        t_sigma
                        if flowmap_final_step_target_self and i == num_inference_steps - 1
                        else r_sigma
                    )
                    model_pred = meanflow_transformer_forward(
                        self.transformer,
                        latents,
                        t_sigma,
                        target_sigma,
                        guidance,
                        prompt_embeds,
                        pooled_prompt_embeds,
                        text_ids,
                        latent_image_ids,
                        self.joint_attention_kwargs,
                    )
                    latents = (latents.float() + (r_sigma - t_sigma) * model_pred.float()).to(model_pred.dtype)
                    log_prob = torch.zeros(latents.shape[0], device=device, dtype=torch.float32)

            if latents.dtype != latents_dtype:
                latents = latents.to(latents_dtype)
            all_latents.append(latents)
            all_log_probs.append(log_prob)

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(self, i, timesteps[i], callback_kwargs)
                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

            progress_bar.update()

    if output_type == "latent":
        image = latents
    else:
        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        latents = latents.to(dtype=self.vae.dtype)
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)

    self.maybe_free_model_hooks()
    return image, all_latents, latent_image_ids, text_ids, all_log_probs, flowmap_times
