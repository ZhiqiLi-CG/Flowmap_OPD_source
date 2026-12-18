"""Runtime controls for the GenEval configuration of the MeanFlow GRPO trainer."""

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import random

import numpy as np

from flow_grpo.geneval_scorer import GenEvalScorer


def enabled(config):
    return getattr(config, "geneval_runtime_version", None) == 1


def validate_schedule(config, num_processes):
    if num_processes != config.expected_num_processes:
        raise ValueError("GPU/process count does not match expected_num_processes; use the matching 4/8-GPU config")
    if config.sample.train_batch_size != config.train.batch_size:
        raise ValueError("GenEval rollout and training batch sizes must match")
    if config.sample.num_steps != 5 or config.sample.num_train_steps != 4:
        raise ValueError("This GenEval baseline uses 5 sampling steps and 4 stochastic training steps")
    if config.train.num_inner_epochs != 1:
        raise ValueError("This baseline requires one training pass per rollout round")
    batch = num_processes * config.sample.train_batch_size
    if batch % config.sample.num_image_per_prompt:
        raise ValueError("Global rollout batch must be divisible by the prompt group size")
    rounds = config.sample.num_batches_per_epoch
    accum = config.train.gradient_accumulation_steps
    if accum <= 0 or rounds <= 0 or rounds % accum:
        raise ValueError("Rollout round must contain a whole number of optimizer steps")
    updates = rounds // accum
    if config.max_train_steps <= 0 or config.max_train_steps % updates:
        raise ValueError(f"max_train_steps must be a positive multiple of {updates}; checkpoints are saved between rollout rounds")
    if config.eval_freq <= 0 or config.save_freq <= 0:
        raise ValueError("eval_freq and save_freq must be positive rollout-round intervals")
    if dict(config.reward_fn) != {"geneval": 1.0} or config.prompt_fn != "geneval":
        raise ValueError("GenEval baseline requires geneval metadata and reward weight 1.0")
    if config.sample.flowmap_kernel_type != "post_flow_sde":
        raise ValueError("MeanFlow GenEval inherits the OCR post_flow_sde kernel")
    if config.sample.flowmap_random_nodes or config.sample.flowmap_final_step_mode != "deterministic":
        raise ValueError("MeanFlow GenEval requires fixed nodes and a deterministic final step")
    if config.sample.flowmap_post_sde_noise_level <= 0 or config.sample.flowmap_eval_post_sde_noise_level != 0:
        raise ValueError("MeanFlow GenEval requires stochastic training and deterministic evaluation")
    if config.train.timestep_fraction != 0.8:
        raise ValueError("MeanFlow GenEval optimizes the first four transitions")
    return updates


def dataset_fingerprint(train_metadata, test_metadata):
    """Identify the loaded records, including their order, independently of path."""
    fingerprint = {"version": 1}
    for split, records in (("train", train_metadata), ("test", test_metadata)):
        digest = hashlib.sha256()
        for record in records:
            digest.update(json.dumps(record, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8"))
            digest.update(b"\n")
        fingerprint[split] = {"rows": len(records), "sha256": digest.hexdigest()}
    return fingerprint


def validate_resume_state(state, config, num_processes, dataset_fingerprint=None):
    if state.get("geneval_runtime_version") != 1:
        raise ValueError("Full resume requires a checkpoint from this GenEval branch; use LORA_PATH for weights-only initialization")
    if state.get("num_processes") != num_processes:
        raise ValueError("Full resume requires the original GPU/process count")
    old = state["config"]
    if old.get("geneval_model_type") != "meanflow" or config.geneval_model_type != "meanflow":
        raise ValueError("Full resume requires a MeanFlow GenEval checkpoint")
    current = config.to_dict()
    for key in ("seed", "resolution", "mixed_precision"):
        if key not in old or old[key] != current[key]:
            raise ValueError(f"Full resume cannot change {key}")
    saved_dataset = state.get("geneval_dataset_fingerprint")
    if not isinstance(saved_dataset, Mapping) or saved_dataset.get("version") != 1:
        raise ValueError("Full resume requires a saved dataset fingerprint; use LORA_PATH for older checkpoints")
    if not isinstance(dataset_fingerprint, Mapping) or dataset_fingerprint.get("version") != 1:
        raise ValueError("Full resume requires a dataset fingerprint of the loaded train/test records")
    if saved_dataset != dataset_fingerprint:
        raise ValueError("Full resume cannot change dataset records or their order (train/test); use LORA_PATH to start a new run")
    for section, keys in {
        "sample": ("num_steps", "num_train_steps", "train_batch_size", "num_image_per_prompt", "num_batches_per_epoch", "guidance_scale", "same_latent", "global_std", "flowmap_kernel_type", "flowmap_post_sde_noise_level", "flowmap_final_step_mode", "flowmap_random_nodes", "flowmap_min_node_gap", "flowmap_sde_h_schedule", "flowmap_sde_h_num_steps", "flowmap_terminal_base_sigma", "max_sequence_length"),
        "train": ("batch_size", "gradient_accumulation_steps", "num_inner_epochs", "ema", "beta", "clip_range", "learning_rate", "timestep_fraction", "adv_clip_max", "adam_beta1", "adam_beta2", "adam_weight_decay", "adam_epsilon", "max_grad_norm"),
    }.items():
        for key in keys:
            if key not in old[section] or old[section][key] != current[section][key]:
                raise ValueError(f"Full resume cannot change {section}.{key}")
    updates = validate_schedule(config, num_processes)
    if state["global_step"] % updates or state["epoch"] != state["global_step"] // updates:
        raise ValueError("GenEval checkpoint must be at a complete rollout-round boundary")


def validate_resume_payload(state, config, optimizer, ema):
    """Validate Adam/EMA before loading either object or changing live RNG state."""
    import torch

    def invalid(detail):
        raise ValueError(f"Invalid GenEval resume checkpoint: {detail}")

    def tensor_matches(value, parameter, name):
        if not torch.is_tensor(value) or value.shape != parameter.shape:
            invalid(f"{name} tensor is missing or has the wrong shape")
        if not value.is_floating_point() or not torch.isfinite(value).all().item():
            invalid(f"{name} must contain finite floating-point values")

    step = state.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        invalid("global_step must be a nonnegative integer")
    if config.train.ema:
        saved_ema = state.get("ema")
        if not isinstance(saved_ema, Mapping) or ema is None:
            invalid("EMA state is required when train.ema=True")
        values = saved_ema.get("ema_parameters")
        if not isinstance(values, (list, tuple)) or len(values) != len(ema.ema_parameters):
            invalid("EMA parameter count does not match the current model")
        decay = saved_ema.get("decay")
        if isinstance(decay, bool) or not isinstance(decay, Real) or not math.isfinite(decay) or decay != ema.decay:
            invalid("EMA decay is missing or does not match the current EMA")
        for index, (value, parameter) in enumerate(zip(values, ema.ema_parameters)):
            tensor_matches(value, parameter, f"EMA parameter {index}")

    # This baseline uses PyTorch AdamW. Other optimizers have different state
    # schemas and must not silently bypass full-resume integrity checks.
    base_optimizer = getattr(optimizer, "optimizer", optimizer)
    if not isinstance(base_optimizer, torch.optim.AdamW):
        invalid("full resume validation requires this baseline's PyTorch AdamW optimizer")
    saved_optimizer = state.get("optimizer")
    if not isinstance(saved_optimizer, Mapping):
        invalid("AdamW optimizer state is required")
    groups = saved_optimizer.get("param_groups")
    moments = saved_optimizer.get("state")
    if not isinstance(groups, list) or len(groups) != len(base_optimizer.param_groups) or not isinstance(moments, Mapping):
        invalid("AdamW parameter groups or state mapping are missing or incompatible")
    parameters = []
    for group, current in zip(groups, base_optimizer.param_groups):
        ids = group.get("params") if isinstance(group, Mapping) else None
        if not isinstance(ids, (list, tuple)) or len(ids) != len(current["params"]):
            invalid("AdamW parameter group size does not match the current model")
        if any(isinstance(key, bool) or not isinstance(key, int) for key in ids):
            invalid("AdamW parameter IDs must be integers")
        # load_state_dict replaces these options as well as the moments. The
        # saved config alone cannot detect a corrupted optimizer param_group.
        for option in ("lr", "betas", "eps", "weight_decay", "amsgrad", "maximize",
                       "foreach", "capturable", "differentiable", "fused"):
            if option in current and (option not in group or group[option] != current[option]):
                invalid(f"AdamW {option} is missing or does not match the current optimizer")
        parameters.extend((key, parameter, group.get("amsgrad", False)) for key, parameter in zip(ids, current["params"]))
    ids = [key for key, _, _ in parameters]
    if len(set(ids)) != len(ids) or not set(moments).issubset(ids):
        invalid("AdamW state contains duplicate or unknown parameter IDs")
    if step == 0:
        # Adam lazily creates its moments on the first optimizer update.
        if any(moments.values()):
            invalid("AdamW moments must be uninitialized at global_step=0")
        return
    for key, parameter, amsgrad in parameters:
        value = moments.get(key)
        if not isinstance(value, Mapping):
            invalid(f"AdamW state for parameter {key} is missing after training")
        for name in ("exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if amsgrad else ()):
            tensor_matches(value.get(name), parameter, f"AdamW {name} for parameter {key}")
            if name != "exp_avg" and (value[name] < 0).any().item():
                invalid(f"AdamW {name} for parameter {key} must be nonnegative")
        counter = value.get("step")
        if torch.is_tensor(counter):
            if counter.numel() != 1:
                invalid(f"AdamW step for parameter {key} must be scalar")
            counter = counter.item()
        if (isinstance(counter, bool) or not isinstance(counter, Real)
                or not math.isfinite(counter) or counter != int(counter) or not 0 < counter <= step):
            invalid(f"AdamW step for parameter {key} must be between 1 and global_step")


def validate_resume_rng(state):
    """Try saved RNG states on private generators, without changing live RNGs."""
    import torch

    if not isinstance(state, Mapping) or not {"python", "numpy", "torch", "cuda"}.issubset(state):
        raise ValueError("Invalid GenEval resume RNG: Python, NumPy, Torch and CUDA entries are required")
    try:
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(state["numpy"])
        torch.Generator(device="cpu").set_state(state["torch"])
        cuda_states = state["cuda"]
        if cuda_states is not None:
            if not isinstance(cuda_states, (list, tuple)) or any(
                not torch.is_tensor(value) or value.dtype != torch.uint8
                or value.device.type != "cpu" or value.ndim != 1 for value in cuda_states
            ):
                raise ValueError("CUDA RNG states must be a list of CPU byte tensors")
        if torch.cuda.is_available():
            if cuda_states is None or len(cuda_states) != torch.cuda.device_count():
                raise ValueError("CUDA RNG state is required for each visible device")
            for index, value in enumerate(cuda_states):
                torch.Generator(device=f"cuda:{index}").set_state(value)
    except (TypeError, ValueError, RuntimeError, IndexError, OverflowError) as error:
        raise ValueError(f"Invalid GenEval resume RNG: {error}") from error


def evaluation_metrics(all_rewards, prefix):
    metrics = {}
    category_keys = {f"{tag}_{suffix}" for tag in GenEvalScorer.REQUIRED_KEYS
                     for suffix in ("accuracy", "strict_accuracy")}
    for key, values in all_rewards.items():
        values = np.asarray(values)
        # -10 is a sentinel only in per-category arrays; a continuous reward
        # can legitimately equal -10 after overcounting and must be retained.
        valid = values[values != -10] if key in category_keys else values
        if valid.size:
            metrics[f"{prefix}_reward_{key}"] = float(valid.mean())
    for suffix, output_name in (("accuracy", "geneval_overall"), ("strict_accuracy", "geneval_strict_overall")):
        keys = [f"{prefix}_reward_{tag}_{suffix}" for tag in GenEvalScorer.REQUIRED_KEYS]
        # A subset of categories must not be reported as the six-category score.
        if all(key in metrics for key in keys):
            metrics[f"{prefix}_{output_name}"] = float(np.mean([metrics[key] for key in keys]))
    return metrics


def setup_wandb(config, wandb):
    mode = os.environ.get("WANDB_MODE", config.wandb.mode)
    if mode != "online":
        raise ValueError("GenEval training requires WANDB_MODE=online")
    key = os.environ.get("WANDB_API_KEY", "").strip()
    key_file = Path(config.wandb.api_key_file).expanduser()
    if not key and key_file.is_file():
        key = key_file.read_text().strip()
    if not key:
        raise ValueError("Set WANDB_API_KEY or WANDB_API_KEY_FILE for online W&B logging")
    if not wandb.login(key=key, relogin=True, verify=True):
        raise RuntimeError("W&B login verification failed")
    wandb_dir = Path(config.save_dir) / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        entity=config.wandb.entity, project=config.wandb.project,
        name=config.run_name, config=config.to_dict(), mode="online", dir=str(wandb_dir),
    )
    if run is None or getattr(run, "offline", False):
        raise RuntimeError("W&B did not establish an online run")
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")
    return run
