"""AnyFlow SD3.5-Medium flow-map rollout and replay log-probs for FlowMap-GRPO.

Image counterpart of ``anyflow_wan.py``: the same post_flow_sde kernel on every step but the last, which is the
deterministic flow-map jump to r = 0, with the Flux transition math (``prepare_flowmap_timesteps``,
``meanflow_post_flow_sde_step_with_logprob``). The base is MeanFlowNFT's SD3.5 flow-map policy: SD3.5-Medium with the
AnyFlow pretraining and on-policy LoRAs folded into the weights in that order and the r-time ``delta_embedder``
(gate 0.25), static shift 3, CFG-free. It predicts the average velocity u_{t->r}(x_t) on latents [B, 16, H/8, W/8]
with time noise = 1, data = 0. The flow-map embedding is MeanFlowNFT's (third_party/MeanFlowNFT); the prompt encoding
below is copied verbatim from MeanFlowNFT (branch main, 222300f, meanflownft/models/sd35.py), whose module also pulls
in torch.distributed.device_mesh, which the GenEval environment's torch 2.1 lacks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from diffusers.utils.torch_utils import randn_tensor
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "MeanFlowNFT"))
from meanflownft.models.sd35_flowmap import setup_flowmap_for_sd3, with_r_timestep  # noqa: E402

from .diffusers_patch.meanflow_flux_pipeline_with_logprob import prepare_flowmap_timesteps  # noqa: E402
from .diffusers_patch.sd3_sde_with_logprob import meanflow_post_flow_sde_step_with_logprob  # noqa: E402

__all__ = [
    "encode_prompts_sd35",
    "anyflow_sd35_transformer",
    "decode_sd35_latents",
    "anyflow_flowmap_times",
    "anyflow_rollout_with_logprob",
    "anyflow_compute_log_prob",
]

# --- MeanFlowNFT SD3.5 prompt encoding (verbatim) ---


@torch.no_grad()
def encode_prompt_clip(
    text_encoder: CLIPTextModelWithProjection,
    tokenizer: CLIPTokenizer,
    prompts: list[str],
    device: torch.device,
    max_length: int = 77,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompts using a CLIP text encoder.

    Args:
        text_encoder: CLIP text encoder model.
        tokenizer: Corresponding CLIP tokenizer.
        prompts: List of text prompts.
        device: Target device.
        max_length: Max token sequence length.

    Returns:
        Tuple of (hidden_states, pooled_output):
        - hidden_states: [B, seq_len, dim] from second-to-last layer
        - pooled_output: [B, dim] pooled CLS embedding
    """
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    outputs = text_encoder(
        text_inputs.input_ids.to(device),
        output_hidden_states=True,
    )
    # Use second-to-last hidden state (standard for CLIP conditioning)
    hidden_states = outputs.hidden_states[-2].to(dtype=text_encoder.dtype, device=device)
    pooled_output = outputs[0]
    return hidden_states, pooled_output


@torch.no_grad()
def encode_prompt_t5(
    text_encoder: T5EncoderModel,
    tokenizer: T5TokenizerFast,
    prompts: list[str],
    device: torch.device,
    max_length: int = 128,
) -> torch.Tensor:
    """Encode prompts using a T5 text encoder.

    Args:
        text_encoder: T5 encoder model.
        tokenizer: Corresponding T5 tokenizer.
        prompts: List of text prompts.
        device: Target device.
        max_length: Max token sequence length.

    Returns:
        Encoder hidden states: [B, seq_len, dim].
    """
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    outputs = text_encoder(text_inputs.input_ids.to(device))
    return outputs[0].to(dtype=text_encoder.dtype, device=device)


@torch.no_grad()
def encode_prompts_sd35(
    prompts: list[str],
    text_encoders: list,
    tokenizers: list,
    device: torch.device,
    max_sequence_length: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompts using the full SD3.5 text encoder stack (2xCLIP + T5).

    Follows the SD3.5 conditioning format: CLIP hidden states are concatenated
    along the feature dim, then padded and concatenated with T5 along the
    sequence dim. Pooled CLIP outputs are concatenated for the pooled projection.

    Args:
        prompts: List of text prompts.
        text_encoders: [clip_encoder_1, clip_encoder_2, t5_encoder].
        tokenizers: [clip_tokenizer_1, clip_tokenizer_2, t5_tokenizer].
        device: Target device.
        max_sequence_length: T5 token sequence length (default 128 matches the
            MeanFlowNFT historical default; SD3 pipeline uses 256). The output
            ``prompt_embeds`` will have shape ``[B, 77 + max_sequence_length, dim]``
            (CLIP is always padded to 77 by the model architecture). Callers
            consuming pre-generated SD3 pipeline data should pass ``256`` so
            the on-the-fly uncond / eval encoding matches the dataset's
            ``prompt_embeds`` sequence length.

    Returns:
        Tuple of (prompt_embeds, pooled_prompt_embeds):
        - prompt_embeds: [B, 77 + max_sequence_length, dim] combined text embeddings
        - pooled_prompt_embeds: [B, pooled_dim] pooled embeddings
    """
    # Encode with both CLIP models
    clip_embeds_list = []
    pooled_list = []
    for encoder, tokenizer in zip(text_encoders[:2], tokenizers[:2]):
        hidden, pooled = encode_prompt_clip(encoder, tokenizer, prompts, device)
        clip_embeds_list.append(hidden)
        pooled_list.append(pooled)

    # Concatenate CLIP hidden states along feature dimension
    clip_embeds = torch.cat(clip_embeds_list, dim=-1)
    pooled_embeds = torch.cat(pooled_list, dim=-1)

    # Encode with T5
    t5_embeds = encode_prompt_t5(
        text_encoders[2], tokenizers[2], prompts, device,
        max_length=max_sequence_length,
    )

    # Pad CLIP embeddings to match T5 feature dimension, then concatenate along sequence dim
    clip_embeds = torch.nn.functional.pad(
        clip_embeds,
        (0, t5_embeds.shape[-1] - clip_embeds.shape[-1]),
    )
    prompt_embeds = torch.cat([clip_embeds, t5_embeds], dim=-2)

    return prompt_embeds, pooled_embeds




# MeanFlowNFT configs/meanflow_nft/sd35m_meanflow_nft.yaml: flowmap_model and generator_lora (rank 32, alpha 64)
ANYFLOW_GATE = 0.25
ANYFLOW_DELTATIME_TYPE = "r"
ANYFLOW_LORA_SCALE = 64 / 32


@torch.no_grad()
def anyflow_sd35_transformer(transformer, lora_paths):
    """Turn a diffusers SD3Transformer2DModel into the AnyFlow SD3.5 policy, as MeanFlowNFT's setup does: wrap the time
    embedding with the r-time delta_embedder (setup_flowmap_for_sd3), then fold each generator_ema.pt in order
    (W += alpha / r * B @ A, MeanFlowNFT's pre_merge_paths followed by merge_before_training) and load its
    delta_embedder, so the last file's delta_embedder is the one used."""
    setup_flowmap_for_sd3(transformer, gate_value=ANYFLOW_GATE, deltatime_type=ANYFLOW_DELTATIME_TYPE)
    params = dict(transformer.named_parameters())
    for path in lora_paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        merged = 0
        for key, lora_a in state.items():
            if ".lora_A.default.weight" not in key:
                continue
            lora_b = state[key.replace(".lora_A.", ".lora_B.")]
            weight = params[key.replace(".lora_A.default.weight", ".weight")]
            delta = ANYFLOW_LORA_SCALE * (lora_b.float() @ lora_a.float())
            weight.copy_((weight.float() + delta.to(weight.device)).to(weight.dtype))
            merged += 1
        delta_embedder = {k: v for k, v in state.items() if ".delta_embedder." in k}
        for key, value in delta_embedder.items():
            params[key].copy_(value.to(params[key].dtype))
        if merged != sum(".lora_B." in k for k in state) or len(delta_embedder) != 4:
            raise ValueError(f"unexpected AnyFlow checkpoint layout in {path}")
    return transformer


def decode_sd35_latents(vae, latents):
    """Latents [B, 16, H/8, W/8] -> images [B, 3, H, W] in [0, 1] (FP32)."""
    latents = latents.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
    images = vae.decode(latents, return_dict=False)[0]
    return (images.float() / 2 + 0.5).clamp(0, 1)


def anyflow_flowmap_times(scheduler, num_steps, device, sample_config):
    """Flow-map nodes of the sample config on SD3.5's static-shift scheduler (shift 3)."""
    if sample_config.flowmap_kernel_type != "post_flow_sde" or sample_config.flowmap_final_step_mode != "deterministic":
        raise NotImplementedError("the AnyFlow SD3.5 port implements the post_flow_sde kernel with a deterministic last step")
    if scheduler.config.get("use_dynamic_shifting", False):
        raise ValueError("AnyFlow SD3.5 uses SD3.5's static shift; the scheduler must not shift dynamically")
    _, _, flowmap_times = prepare_flowmap_timesteps(
        scheduler=scheduler,
        num_inference_steps=num_steps,
        device=device,
        image_seq_len=0,  # only feeds the dynamic shift, which the static-shift scheduler ignores
        flowmap_delta=sample_config.flowmap_delta,
        randomize_nodes=sample_config.flowmap_random_nodes,
        min_node_gap=sample_config.flowmap_min_node_gap,
        final_step_mode=sample_config.flowmap_final_step_mode,
        terminal_base_sigma=sample_config.flowmap_terminal_base_sigma,
        flowmap_sde_h_schedule=sample_config.flowmap_sde_h_schedule,
        flowmap_sde_h_num_steps=sample_config.flowmap_sde_h_num_steps,
        flowmap_kernel_type=sample_config.flowmap_kernel_type,
    )
    return flowmap_times


def anyflow_velocity(transformer, latents, t_sigma, r_sigma, prompt_embeds, pooled_prompt_embeds):
    """u_{t->r}(x_t) in fp32. Rollout and replay both pass through here, so the network always sees the same
    contiguous BF16 input (CFG-free under BF16 autocast, as in MeanFlowNFT)."""
    batch_size = latents.shape[0]
    timesteps = (t_sigma.to(device=latents.device, dtype=torch.float32) * 1000.0).reshape(-1).expand(batch_size)
    r_timesteps = (r_sigma.to(device=latents.device, dtype=torch.float32) * 1000.0).reshape(-1).expand(batch_size)
    with torch.autocast("cuda", dtype=torch.bfloat16), with_r_timestep(transformer, r_timesteps):
        velocity = transformer(
            hidden_states=latents.to(torch.bfloat16).contiguous(),
            timestep=timesteps,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            return_dict=False,
        )[0]
    return velocity.float()


@torch.no_grad()
def anyflow_rollout_with_logprob(
    transformer, prompt_embeds, pooled_prompt_embeds, flowmap_times, latent_shape, post_sde_noise_level, generator=None
):
    """Run the chain from x_1 ~ N(0, I). Returns the FP32 states [B, T + 1, C, H, W] (each transition's input and
    output, the exact action whose log-prob is stored) and the log-probs [B, T] (0 on deterministic transitions)."""
    batch_size = prompt_embeds.shape[0]
    device = prompt_embeds.device
    latents = randn_tensor((batch_size, *latent_shape), generator=generator, device=device, dtype=torch.float32)
    all_latents, all_log_probs = [latents], []
    for i in range(len(flowmap_times["t_sigmas"])):
        t_sigma = flowmap_times["t_sigmas"][i]
        r_sigma = flowmap_times["r_sigmas"][i]
        model_pred = anyflow_velocity(transformer, latents, t_sigma, r_sigma, prompt_embeds, pooled_prompt_embeds)
        x_r = latents + (r_sigma - t_sigma) * model_pred
        if bool(flowmap_times["valid_mask"][i].item()) and post_sde_noise_level > 0:
            self_velocity = anyflow_velocity(transformer, x_r, r_sigma, r_sigma, prompt_embeds, pooled_prompt_embeds)
            latents, log_prob, _, _ = meanflow_post_flow_sde_step_with_logprob(
                model_pred,
                self_velocity,
                latents,
                t_sigma,
                r_sigma,
                flowmap_times["h_sigmas"][i],
                noise_level=post_sde_noise_level,
                generator=generator,
            )
        else:
            latents = x_r
            log_prob = torch.zeros(batch_size, device=device, dtype=torch.float32)
        all_latents.append(latents)
        all_log_probs.append(log_prob)
    return torch.stack(all_latents, dim=1), torch.stack(all_log_probs, dim=1)


def anyflow_compute_log_prob(transformer, sample, j, post_sde_noise_level):
    """Replay transition j of stored rollouts under the current weights (cf. meanflow_compute_log_prob)."""
    latents = sample["latents"][:, j]
    if not torch.all(sample["valid_mask"][:, j]):
        raise ValueError("flow-map GRPO logprob is only defined for stochastic steps; skip deterministic steps")
    t_sigma = sample["t_sigmas"][:, j]
    r_sigma = sample["r_sigmas"][:, j]
    embeds = (sample["prompt_embeds"], sample["pooled_prompt_embeds"])
    model_pred = anyflow_velocity(transformer, latents, t_sigma, r_sigma, *embeds)
    batch_shape = (latents.shape[0], *([1] * (latents.ndim - 1)))
    x_r = latents + (r_sigma.reshape(batch_shape) - t_sigma.reshape(batch_shape)) * model_pred
    with torch.no_grad():
        self_velocity = anyflow_velocity(transformer, x_r.detach(), r_sigma, r_sigma, *embeds)
    return meanflow_post_flow_sde_step_with_logprob(
        model_pred,
        self_velocity,
        latents,
        t_sigma,
        r_sigma,
        sample["h_sigmas"][:, j],
        noise_level=post_sde_noise_level,
        prev_sample=sample["latents"][:, j + 1],
    )
