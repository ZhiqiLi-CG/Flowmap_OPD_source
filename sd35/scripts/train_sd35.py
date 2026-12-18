"""FlowMap-GRPO on AnyFlow SD3.5-Medium (MeanFlowNFT's SD3.5 flow-map policy) with our task rewards (GenEval, OCR,
PickScore; flow_grpo/rewards.py) and per-prompt advantages, as on the meanflow_*_flowmap_grpo branches. The GRPO loop,
sampler, checkpointing, resume and EMA are those of scripts/train_wan.py; the base model is flow_grpo/anyflow_sd35.py."""
from collections import defaultdict
import contextlib
import os
import shutil
import datetime
from concurrent import futures
import time
import json
import tempfile
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers.utils.torch_utils import is_compiled_module
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.anyflow_sd35 import (
    anyflow_compute_log_prob,
    anyflow_flowmap_times,
    anyflow_rollout_with_logprob,
    anyflow_sd35_transformer,
    decode_sd35_latents,
    encode_prompts_sd35,
)
import flow_grpo.rewards
from diffusers import StableDiffusion3Pipeline
import torch

import wandb
from functools import partial
import tqdm
from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file as load_safetensors
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.prompt_mix import GENEVAL_TASK, ThreeTaskPromptDataset, prompt_task
from flow_grpo.reward_mixing import mix_rewards

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/sd35.py", "Training configuration.")

logger = get_logger(__name__)


class TextPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {"_dataset_index": idx}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        metadata = dict(self.metadatas[idx])
        metadata["_dataset_index"] = idx
        return {"prompt": self.prompts[idx], "metadata": metadata}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


PROMPT_DATASETS = {"general_ocr": TextPromptDataset, "geneval": GenevalPromptDataset}


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size  # Batch size per replica
        self.k = k                    # Number of repetitions per sample
        self.num_replicas = num_replicas  # Total number of replicas
        self.rank = rank              # Current replica rank
        self.seed = seed              # Random seed for synchronization

        # Compute the number of unique samples needed per iteration
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k  # Number of unique samples
        self.epoch = 0

    def __iter__(self):
        while True:
            # Generate a deterministic random sequence to ensure all replicas are synchronized
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)

            # Randomly select m unique samples
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()

            # Repeat each sample k times to generate n*b total samples
            repeated_indices = [idx for idx in indices for _ in range(self.k)]

            # Shuffle to ensure uniform distribution
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]

            # Split samples to each replica
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])

            # Return current replica's sample indices
            yield per_card_samples[self.rank]

    def set_epoch(self, epoch):
        self.epoch = epoch  # Used to synchronize random state across epochs


def compute_text_embeddings(prompts, pipeline, config, device):
    """MeanFlowNFT's SD3.5 conditioning: (prompt_embeds [B, 77 + T5 tokens, 4096], pooled_prompt_embeds [B, 2048])."""
    return encode_prompts_sd35(
        prompts,
        [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3],
        [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3],
        device,
        max_sequence_length=config.sample.max_sequence_length,
    )

def calculate_zero_std_ratio(prompts, gathered_rewards):
    """
    Calculate the proportion of unique prompts whose reward standard deviation is zero.

    Args:
        prompts: List of prompts.
        gathered_rewards: Dictionary containing rewards, must include the key 'ori_avg'.

    Returns:
        zero_std_ratio: Proportion of prompts with zero standard deviation.
        prompt_std_devs: Mean standard deviation across all unique prompts.
    """
    # Convert prompt list to NumPy array
    prompt_array = np.array(prompts)

    # Get unique prompts and their group information
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array,
        return_inverse=True,
        return_counts=True
    )

    # Group rewards for each prompt
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)

    # Calculate standard deviation for each group
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])

    # Calculate the ratio of zero standard deviation
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)

    return zero_std_ratio, prompt_std_devs.mean()


def build_reward_fn(config, device):
    """Our task scorers (flow_grpo/rewards.py), as the meanflow_*_flowmap_grpo branches use them."""
    score_fn = flow_grpo.rewards.multi_score(device, dict(config.reward_fn))

    def reward_fn(images, prompts, metadata, only_strict=True):
        # the current CUDA device is per thread; the async reward worker must score on this rank's GPU
        torch.cuda.set_device(device)
        # only_strict matters for GenEval only: training needs the strict reward, eval also the per-category accuracy
        scores, _ = score_fn(images, prompts, metadata, only_strict=only_strict)
        # lists or CUDA tensors, depending on the scorer
        return {key: torch.as_tensor(value, dtype=torch.float32).cpu().numpy() for key, value in scores.items()}

    return reward_fn


def build_three_reward_fns(config, device):
    """(rollout reward_fn, {task: eval reward_fn}), one scorer instance per reward. On a rollout a reward is scored on
    the prompts it is defined for and NaN elsewhere: PickScore on all, OCR on OCR prompts, GenEval on GenEval prompts."""
    weights = dict(config.reward_fn)
    score_fns = flow_grpo.rewards.build_score_fns(device, weights)

    def rollout_reward_fn(images, prompts, metadata, only_strict=True):
        torch.cuda.set_device(device)
        rewards = {name: score_fns[name](images, prompts, metadata)[0] for name in ("ocr", "pickscore")}
        geneval = torch.full((len(prompts),), float("nan"), dtype=torch.float32)
        selected = [i for i, meta in enumerate(metadata) if prompt_task(meta) == GENEVAL_TASK]
        if selected:
            scores = score_fns["geneval"](
                images[selected], [prompts[i] for i in selected], [metadata[i] for i in selected], only_strict
            )[0]
            geneval[selected] = torch.as_tensor(scores, dtype=torch.float32).cpu()
        rewards["geneval"] = geneval
        rewards = {name: torch.as_tensor(value, dtype=torch.float32).cpu().numpy() for name, value in rewards.items()}
        # raw weighted sum, only logged: the advantages are built from the normalised mix
        rewards["avg"] = np.nansum([weights[name] * rewards[name] for name in weights], axis=0).astype(np.float32)
        return rewards

    def eval_reward_fn(task):
        score_fn = flow_grpo.rewards.multi_score_from_fns({task: score_fns[task]}, {task: 1.0})

        def reward_fn(images, prompts, metadata, only_strict=True):
            torch.cuda.set_device(device)
            scores, _ = score_fn(images, prompts, metadata, only_strict=only_strict)
            return {key: torch.as_tensor(value, dtype=torch.float32).cpu().numpy() for key, value in scores.items()}

        return reward_fn

    return rollout_reward_fn, {task: eval_reward_fn(task) for task in weights}


def latent_shape(config, pipeline):
    vae_s = 2 ** (len(pipeline.vae.config.block_out_channels) - 1)
    return (pipeline.transformer.config.in_channels, config.resolution // vae_s, config.resolution // vae_s)


def log_flowmap_schedule(config, pipeline):
    flowmap_times = anyflow_flowmap_times(pipeline.scheduler, config.sample.num_steps, torch.device("cpu"), config.sample)
    noise_level = config.sample.flowmap_post_sde_noise_level
    r_sigmas = flowmap_times["r_sigmas"]
    step_stds = noise_level * torch.sqrt(
        torch.clamp(2 * flowmap_times["h_sigmas"] * r_sigmas / torch.clamp(1 - r_sigmas, min=1e-6), min=0.0)
    )
    logger.info("  Flowmap schedule (post_flow_sde, SD3.5 static shift):")
    for step_idx in range(len(r_sigmas)):
        logger.info(
            "    step %d: valid=%s t=%.9f r=%.9f h=%.9f std=%.9f",
            step_idx,
            bool(flowmap_times["valid_mask"][step_idx].item()),
            float(flowmap_times["t_sigmas"][step_idx].item()),
            float(r_sigmas[step_idx].item()),
            float(flowmap_times["h_sigmas"][step_idx].item()),
            float(step_stds[step_idx].item()),
        )


def compute_log_prob(transformer, pipeline, sample, j, config):
    return anyflow_compute_log_prob(transformer, sample, j, config.sample.flowmap_post_sde_noise_level)


def generate_images(pipeline, embeds, config, num_steps, post_sde_noise_level, generator=None):
    """Rollout + VAE decode; images [B, 3, H, W] in [0, 1]."""
    prompt_embeds, pooled_prompt_embeds = embeds
    flowmap_times = anyflow_flowmap_times(pipeline.scheduler, num_steps, prompt_embeds.device, config.sample)
    latents, log_probs = anyflow_rollout_with_logprob(
        pipeline.transformer,
        prompt_embeds,
        pooled_prompt_embeds,
        flowmap_times,
        latent_shape(config, pipeline),
        post_sde_noise_level,
        generator=generator,
    )
    with torch.no_grad():
        images = decode_sd35_latents(pipeline.vae, latents[:, -1])
    return images, latents, log_probs, flowmap_times


def wandb_images(images, captions, limit=16):
    return [
        wandb.Image((image.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8), caption=caption)
        for image, caption in list(zip(images, captions))[:limit]
    ]

def full_eval_passes(config):
    use_ema = bool(getattr(config.train, "ema", False))
    passes = [("eval", use_ema)]
    if use_ema and bool(getattr(config, "eval_raw", False)):
        passes.append(("eval_raw", False))
    return passes


def should_run_full_eval(config, epoch, global_step):
    if global_step == 0:
        # base-model eval before training unless skipped, as the GenEval branch does (skip_initial_eval=False there)
        return not config.skip_initial_eval
    eval_freq_steps = int(getattr(config, "eval_freq_steps", 0) or 0)
    if eval_freq_steps > 0:
        return global_step > 0 and global_step % eval_freq_steps == 0
    return epoch % config.eval_freq == 0


def eval_reward_metric_name(metric_prefix, reward_key):
    return f"{metric_prefix}_reward_{reward_key}"


def eval_latest_filename(metric_prefix):
    if metric_prefix == "eval":
        return "full_eval_latest.json"
    if metric_prefix == "eval_raw":
        return "full_eval_latest_raw.json"
    return f"full_eval_latest_{metric_prefix}.json"


def gather_eval_tensor(accelerator, value):
    gather_for_metrics = getattr(accelerator, "gather_for_metrics", None)
    return gather_for_metrics(value) if callable(gather_for_metrics) else accelerator.gather(value)


def eval_generators_for_metadata(prompt_metadata, device, base_seed):
    return [
        torch.Generator(device=device).manual_seed(int(base_seed) + int(metadata["_dataset_index"]))
        for metadata in prompt_metadata
    ]


def eval(
    pipeline,
    test_dataloader,
    config,
    accelerator,
    global_step,
    epoch,
    reward_fn,
    ema,
    transformer_trainable_parameters,
    use_ema=None,
    metric_prefix="eval",
):
    use_ema_weights = bool(config.train.ema if use_ema is None else use_ema)
    if use_ema_weights:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
    try:
        all_rewards = defaultdict(list)
        for test_batch in tqdm(
                test_dataloader,
                desc="Eval: ",
                disable=not accelerator.is_local_main_process,
                position=0,
            ):
            prompts, prompt_metadata = test_batch
            embeds = compute_text_embeddings(prompts, pipeline, config, accelerator.device)
            images, _, _, _ = generate_images(
                pipeline,
                embeds,
                config,
                config.sample.eval_num_steps,
                config.sample.flowmap_eval_post_sde_noise_level,
                generator=eval_generators_for_metadata(
                    prompt_metadata,
                    accelerator.device,
                    getattr(config, "eval_seed", config.seed),
                ),
            )
            rewards = reward_fn(images, prompts, prompt_metadata, only_strict=False)
            for key, value in rewards.items():
                all_rewards[key].append(
                    gather_eval_tensor(accelerator, torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
                )
        all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
        if accelerator.is_main_process:
            if config.prompt_fn == "geneval":
                # the GenEval branch's metrics: per-category accuracies without the -10 sentinel, six-category overall
                from flow_grpo.geneval_training import evaluation_metrics

                eval_metrics = evaluation_metrics(all_rewards, metric_prefix)
            else:
                eval_metrics = {
                    eval_reward_metric_name(metric_prefix, key): float(np.nanmean(value)) for key, value in all_rewards.items()
                }
            eval_record = {
                "step": int(global_step),
                "epoch": int(epoch),
                "eval_weight_type": "ema" if use_ema_weights else "raw",
                "eval_num_steps": int(config.sample.eval_num_steps),
                "num_eval_samples": int(next(iter(all_rewards.values())).shape[0]),
                **eval_metrics,
            }
            metrics_path = Path(config.save_dir) / "full_eval_metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(eval_record, sort_keys=True) + "\n")
            latest_path = Path(config.save_dir) / eval_latest_filename(metric_prefix)
            latest_path.write_text(json.dumps(eval_record, indent=2, sort_keys=True) + "\n")
            # last local batch of rank 0
            captions = [
                f"{prompt:.200} | " + " | ".join(f"{k}: {float(rewards[k][i]):.2f}" for k in config.reward_fn)
                for i, prompt in enumerate(prompts)
            ]
            wandb.log({f"{metric_prefix}_images": wandb_images(images, captions), **eval_metrics}, step=global_step)
    finally:
        if use_ema_weights:
            ema.copy_temp_to(transformer_trainable_parameters)


def eval_three_tasks(
    pipeline,
    eval_dataloaders,
    eval_reward_fns,
    config,
    accelerator,
    global_step,
    epoch,
    ema,
    transformer_trainable_parameters,
    use_ema,
    metric_prefix,
):
    """One full-eval record over the three test sets: each reward on its own set, with the noise and the metric names
    of its single-reward run (`eval`), so `{prefix}_reward_ocr`, `{prefix}_reward_pickscore` and `{prefix}_geneval_*`
    compare with those runs."""
    from flow_grpo.geneval_training import evaluation_metrics

    if use_ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
    try:
        record = {
            "step": int(global_step),
            "epoch": int(epoch),
            "eval_weight_type": "ema" if use_ema else "raw",
            "eval_num_steps": int(config.sample.eval_num_steps),
        }
        for task, dataloader in eval_dataloaders.items():
            all_rewards = defaultdict(list)
            for prompts, prompt_metadata in tqdm(
                dataloader, desc=f"Eval {task}: ", disable=not accelerator.is_local_main_process, position=0
            ):
                embeds = compute_text_embeddings(prompts, pipeline, config, accelerator.device)
                images, _, _, _ = generate_images(
                    pipeline,
                    embeds,
                    config,
                    config.sample.eval_num_steps,
                    config.sample.flowmap_eval_post_sde_noise_level,
                    generator=eval_generators_for_metadata(
                        prompt_metadata,
                        accelerator.device,
                        getattr(config, "eval_seed", config.seed),
                    ),
                )
                rewards = eval_reward_fns[task](images, prompts, prompt_metadata, only_strict=False)
                for key, value in rewards.items():
                    all_rewards[key].append(
                        gather_eval_tensor(accelerator, torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
                    )
            if accelerator.is_main_process:
                all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items() if key != "avg"}
                if task == GENEVAL_TASK:
                    metrics = evaluation_metrics(all_rewards, metric_prefix)
                else:
                    metrics = {eval_reward_metric_name(metric_prefix, task): float(np.nanmean(all_rewards[task]))}
                record[f"num_eval_samples_{task}"] = int(all_rewards[task].shape[0])
                record.update(metrics)
                # last local batch of rank 0
                captions = [f"{prompt:.200} | {task}: {float(rewards[task][i]):.2f}" for i, prompt in enumerate(prompts)]
                wandb.log({f"{metric_prefix}_{task}_images": wandb_images(images, captions), **metrics}, step=global_step)
        if accelerator.is_main_process:
            metrics_path = Path(config.save_dir) / "full_eval_metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            latest_path = Path(config.save_dir) / eval_latest_filename(metric_prefix)
            latest_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    finally:
        if use_ema:
            ema.copy_temp_to(transformer_trainable_parameters)


def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model

def resolve_resume_checkpoint(resume_from):
    if not resume_from:
        return None
    resume_root = Path(resume_from).expanduser()
    if resume_root.name == "lora":
        resume_root = resume_root.parent
    return resume_root


def validate_resume_checkpoint(resume_root, lora_path, require_lora=True):
    if resume_root is None:
        return None
    resume_root = Path(resume_root)
    if lora_path:
        raise ValueError(
            "resume_from cannot be combined with config.train.lora_path; "
            "resume must use its own raw lora/ and matching optimizer and EMA state."
        )
    if not resume_root.is_dir():
        raise FileNotFoundError(f"resume checkpoint does not exist: {resume_root}")
    if require_lora and not (resume_root / "lora").is_dir():
        raise FileNotFoundError(f"resume checkpoint is missing lora/: {resume_root / 'lora'}")
    trainer_state_path = resume_root / "training_state" / "trainer_state.pt"
    if not trainer_state_path.is_file():
        raise FileNotFoundError(
            f"resume checkpoint is missing training_state/trainer_state.pt: {trainer_state_path}"
        )
    return resume_root


def checkpoint_lora_path(checkpoint_root):
    checkpoint_root = Path(checkpoint_root)
    lora_path = checkpoint_root / "lora"
    return lora_path if lora_path.is_dir() else None


def rollout_group_ids_for_batch(dataset_indices, epoch, batch_index, num_batches_per_epoch, dataset_size):
    batch_offset = (int(epoch) * int(num_batches_per_epoch) + int(batch_index)) * int(dataset_size)
    return dataset_indices.long() + batch_offset


def validate_num_processes(config, actual_num_processes):
    expected = getattr(config, "expected_num_processes", None)
    if expected is not None and int(actual_num_processes) != int(expected):
        raise ValueError(
            f"This AnyFlow SD3.5 GRPO config requires exactly {expected} processes; "
            f"got {actual_num_processes}."
        )


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


RESUME_CONFIG_PATHS = (
    "expected_num_processes",
    "resolution",
    "mixed_precision",
    "use_lora",
    "sample.num_steps",
    "sample.train_batch_size",
    "sample.num_image_per_prompt",
    "sample.num_batches_per_epoch",
    "sample.flowmap_kernel_type",
    "sample.flowmap_post_sde_noise_level",
    "sample.flowmap_final_step_mode",
    "train.batch_size",
    "train.gradient_accumulation_steps",
    "train.num_inner_epochs",
    "train.timestep_fraction",
    "train.clip_range",
    "train.ema",
)


def _nested_config_value(config, path):
    value = config
    for key in path.split("."):
        if isinstance(value, dict):
            if key not in value:
                return None
            value = value[key]
        else:
            value = getattr(value, key, None)
        if value is None:
            return None
    return value


def validate_resume_training_config(saved_config, current_config, actual_num_processes):
    mismatches = []
    for path in RESUME_CONFIG_PATHS:
        saved_value = _nested_config_value(saved_config, path)
        current_value = _nested_config_value(current_config, path)
        if saved_value != current_value:
            mismatches.append(f"{path}: saved={saved_value!r}, current={current_value!r}")

    saved_processes = _nested_config_value(saved_config, "expected_num_processes")
    if saved_processes != int(actual_num_processes):
        mismatches.append(
            f"actual_num_processes: saved={saved_processes!r}, current={int(actual_num_processes)!r}"
        )
    if mismatches:
        raise ValueError("resume checkpoint config does not match this run: " + "; ".join(mismatches))


def ema_state_to_cpu(ema):
    state = ema.state_dict()
    return {
        "decay": state.get("decay"),
        "ema_parameters": [p.detach().cpu() for p in state.get("ema_parameters", [])],
    }


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_training_state(save_root, optimizer, epoch, global_step, accelerator, ema, config):
    state_root = Path(save_root) / "training_state"
    state_root.mkdir(parents=True, exist_ok=True)

    rng_path = state_root / f"rng_state_rank{accelerator.process_index}.pt"
    atomic_torch_save(get_rng_state(), rng_path)

    if accelerator.is_main_process:
        config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        trainer_state = {
            "epoch": epoch,
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "ema": ema_state_to_cpu(ema) if config.train.ema else None,
            "config": config_dict,
        }
        atomic_torch_save(trainer_state, state_root / "trainer_state.pt")


def load_training_state(resume_root, optimizer, accelerator, ema, config):
    state_root = Path(resume_root) / "training_state"
    trainer_state_path = state_root / "trainer_state.pt"
    if not trainer_state_path.is_file():
        raise FileNotFoundError(f"resume checkpoint is missing training state: {trainer_state_path}")

    trainer_state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
    validate_resume_training_config(
        trainer_state.get("config", {}),
        config,
        accelerator.num_processes,
    )
    optimizer.load_state_dict(trainer_state["optimizer"])
    for group in optimizer.param_groups:  # the loaded state carries the old lr; a resume may change it
        group["lr"] = config.train.learning_rate
    if config.train.ema:
        if trainer_state.get("ema") is None:
            raise RuntimeError(f"resume checkpoint is missing EMA state: {trainer_state_path}")
        ema.load_state_dict(trainer_state["ema"])

    rng_path = state_root / f"rng_state_rank{accelerator.process_index}.pt"
    if not rng_path.is_file():
        raise FileNotFoundError(f"resume checkpoint is missing rank RNG state: {rng_path}")
    set_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))

    epoch = int(trainer_state.get("epoch", 0))
    global_step = int(trainer_state.get("global_step", 0))
    logger.info(f"Resumed training state from {resume_root}: epoch={epoch}, global_step={global_step}, lr={config.train.learning_rate}")
    return epoch, global_step


def is_permanent_checkpoint_step(config, global_step):
    permanent_save_freq_steps = int(getattr(config, "permanent_save_freq_steps", 0) or 0)
    return permanent_save_freq_steps > 0 and global_step > 0 and global_step % permanent_save_freq_steps == 0


def should_save_checkpoint(config, epoch, global_step):
    return epoch % config.save_freq == 0 or is_permanent_checkpoint_step(config, global_step)


def prune_checkpoints(save_dir, limit, config=None):
    if not limit or limit <= 0:
        return
    checkpoints_root = Path(save_dir) / "checkpoints"
    if not checkpoints_root.is_dir():
        return
    checkpoints = []
    for path in checkpoints_root.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-", 1)[1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    checkpoints.sort()
    # The sliding window is unchanged; checkpoints on the permanent schedule are only exempt from deletion.
    for step, path in checkpoints[:-limit]:
        if config is not None and is_permanent_checkpoint_step(config, step):
            continue
        shutil.rmtree(path, ignore_errors=True)


def save_ckpt(save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        unwrapped_transformer = unwrap_model(transformer, accelerator)
        unwrapped_transformer.save_pretrained(save_root_lora)
        if config.train.ema:
            save_root_lora_ema = os.path.join(save_root, "lora_ema")
            os.makedirs(save_root_lora_ema, exist_ok=True)
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            try:
                unwrapped_transformer.save_pretrained(save_root_lora_ema)
            finally:
                ema.copy_temp_to(transformer_trainable_parameters)
    accelerator.wait_for_everyone()
    save_training_state(save_root, optimizer, epoch, global_step, accelerator, ema, config)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        prune_checkpoints(save_dir, config.num_checkpoint_limit, config)


def warmup_lr(config, global_step):
    """lr of optimizer step `global_step` (0-based): (k+1)/n of train.learning_rate over the first n =
    train.lr_warmup_steps steps, then constant; n = 0 (the default) is the constant lr of the branches."""
    warmup = int(getattr(config.train, "lr_warmup_steps", 0) or 0)
    if warmup <= 0:
        return config.train.learning_rate
    return config.train.learning_rate * min(1.0, (global_step + 1) / warmup)


def should_update_ema(config, accelerator):
    return bool(config.train.ema and accelerator.sync_gradients)


def ema_optimization_index(global_step):
    return max(int(global_step) - 1, 0)


def main(_):
    # basic Accelerate and logging setup
    config = FLAGS.config

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    # number of stochastic transitions within each trajectory to train on
    num_rollout_timesteps = config.sample.num_steps
    num_train_timesteps = int(num_rollout_timesteps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        # log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        # we always accumulate gradients across timesteps; we want config.train.gradient_accumulation_steps to be the
        # number of *samples* we accumulate across, so we need to multiply by the number of training timesteps to get
        # the total number of optimizer steps to accumulate across.
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    if accelerator.is_main_process:
        os.environ["WANDB_DISABLE_GIT"] = "true"  # keep the repo remote out of the run metadata
        wandb.init(
            project="flow_grpo",
            name=config.run_name,
            config=config.to_dict() if hasattr(config, "to_dict") else dict(config),
        )
    logger.info(f"\n{config}")

    resume_root = validate_resume_checkpoint(
        resolve_resume_checkpoint(config.resume_from),
        getattr(config.train, "lora_path", None),
        require_lora=config.use_lora,
    )
    validate_num_processes(config, accelerator.num_processes)
    if config.sample.guidance_scale != 1.0:
        raise ValueError("AnyFlow SD3.5 samples CFG-free; sample.guidance_scale must be 1.0")

    # set seed (device_specific is very important to get different prompts on different devices)
    set_seed(config.seed, device_specific=True)

    # Rollout, replay and checkpoint recomputation must pick the same SDPA kernel: with autograd on, PyTorch may
    # switch from efficient attention to Flash, and the BF16 rounding difference exceeds the 1e-4 PPO clip range
    # before any update. Keep Flash (+ math fallback) only.
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):  # absent in the GenEval venv's torch 2.1
        torch.backends.cuda.enable_cudnn_sdp(False)

    # load SD3.5-Medium (transformer and text encoders in BF16, VAE in FP32; scheduler: static shift 3) and turn the
    # transformer into the AnyFlow SD3.5 policy (r-time delta_embedder, the two AnyFlow LoRAs folded in)
    pipeline = StableDiffusion3Pipeline.from_pretrained(config.pretrained.model, torch_dtype=torch.bfloat16)
    pipeline.vae.to(dtype=torch.float32)
    anyflow_sd35_transformer(pipeline.transformer, list(config.pretrained.anyflow_loras))
    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    for text_encoder in text_encoders:
        text_encoder.requires_grad_(False)
        text_encoder.eval()
    pipeline.transformer.requires_grad_(not config.use_lora)
    pipeline.vae.eval()

    if accelerator.is_main_process:
        log_flowmap_schedule(config, pipeline)

    pipeline.vae.to(accelerator.device)
    for text_encoder in text_encoders:
        text_encoder.to(accelerator.device)
    pipeline.transformer.to(accelerator.device)

    if config.use_lora:
        # the LoRA layers of the Flux branches: joint attention and both feed-forwards of every block
        target_modules = [
            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.net.0.proj",
            "ff.net.2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
        ]
        transformer_lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        resume_lora_path = checkpoint_lora_path(resume_root) if resume_root else None
        lora_path = config.train.lora_path or (str(resume_lora_path) if resume_lora_path else None)
        lora_float32 = bool(getattr(config.train, "lora_float32", False))
        if lora_path and not lora_float32:
            pipeline.transformer = PeftModel.from_pretrained(
                pipeline.transformer,
                lora_path,
                is_trainable=True,
            )
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)
            if lora_float32:
                # F32 before loading: a checkpoint loaded into peft 0.10's BF16 parameters would be rounded
                for param in pipeline.transformer.parameters():
                    if param.requires_grad:
                        param.data = param.data.to(torch.float32)
                if lora_path:
                    set_peft_model_state_dict(
                        pipeline.transformer, load_safetensors(os.path.join(lora_path, "adapter_model.safetensors"))
                    )

    if getattr(config, "activation_checkpointing", False):
        checkpointing_target = pipeline.transformer.get_base_model() if isinstance(pipeline.transformer, PeftModel) else pipeline.transformer
        checkpointing_target.enable_gradient_checkpointing()
        logger.info("Enabled activation checkpointing on transformer")

    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize the optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    three_tasks = config.prompt_fn == "three_tasks"
    if three_tasks:
        mix = config.train_prompt_mix
        prompt_dataset = ThreeTaskPromptDataset
        train_dataset = ThreeTaskPromptDataset(mix.ocr_dataset, mix.pickscore_dataset, mix.geneval_dataset, seed=int(mix.seed))
        logger.info(f"Training prompts: {train_dataset.composition()}")
        test_datasets = {
            "ocr": TextPromptDataset(mix.ocr_dataset, 'test'),
            "pickscore": TextPromptDataset(mix.pickscore_dataset, 'test'),
            "geneval": GenevalPromptDataset(mix.geneval_dataset, 'test'),
        }
    else:
        prompt_dataset = PROMPT_DATASETS[config.prompt_fn]
        train_dataset = prompt_dataset(config.dataset, 'train')
        test_dataset = prompt_dataset(config.dataset, 'test')

    # Create an infinite-loop DataLoader
    train_sampler = DistributedKRepeatSampler(
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=42
    )

    # Create a DataLoader; note that shuffling is not needed here because it’s controlled by the Sampler.
    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=prompt_dataset.collate_fn,
        # persistent_workers=True
    )

    # Create a regular DataLoader
    if three_tasks:
        test_dataloader = None
        eval_dataloaders = {
            task: DataLoader(
                dataset,
                batch_size=config.eval_batch_sizes[task],
                collate_fn=prompt_dataset.collate_fn,
                shuffle=False,
                num_workers=8,
            )
            for task, dataset in test_datasets.items()
        }
    else:
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=prompt_dataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False

    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # prepare reward fn (the scorers are built on this rank's GPU)
    if three_tasks:
        reward_fn, eval_reward_fns = build_three_reward_fns(config, accelerator.device)
    else:
        reward_fn = build_reward_fn(config, accelerator.device)

    # Prepare everything with our `accelerator`.
    if three_tasks:
        transformer, optimizer, train_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader)
        eval_dataloaders = {task: accelerator.prepare(dataloader) for task, dataloader in eval_dataloaders.items()}
    else:
        transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader, test_dataloader)
    # DDP has synchronized the initial learner weights before the EMA snapshot is created.
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)

    resume_epoch = 0
    resume_global_step = 0
    if resume_root is not None:
        resume_epoch, resume_global_step = load_training_state(resume_root, optimizer, accelerator, ema, config)

    # executor to compute rewards asynchronously, overlapping the next rollout. One worker: the scorers are shared,
    # stateful objects.
    executor = futures.ThreadPoolExecutor(max_workers=1)

    # Train!
    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}"
    )
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}"
    )
    logger.info(
        f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}"
    )
    logger.info(f"  Number of inner epochs = {config.train.num_inner_epochs}")

    epoch = resume_epoch
    global_step = resume_global_step
    train_iter = iter(train_dataloader)
    skip_resume_epoch_hooks = resume_root is not None
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    stop_training = False

    def run_eval_pass(metric_prefix, use_ema_weights):
        if three_tasks:
            eval_three_tasks(
                pipeline,
                eval_dataloaders,
                eval_reward_fns,
                config,
                accelerator,
                global_step,
                epoch,
                ema,
                transformer_trainable_parameters,
                use_ema_weights,
                metric_prefix,
            )
        else:
            eval(
                pipeline,
                test_dataloader,
                config,
                accelerator,
                global_step,
                epoch,
                reward_fn,
                ema,
                transformer_trainable_parameters,
                use_ema=use_ema_weights,
                metric_prefix=metric_prefix,
            )

    if getattr(config, "eval_only", False):
        logger.info("***** Running eval-only full eval *****")
        logger.info(f"  Eval num steps = {config.sample.eval_num_steps}")
        logger.info(f"  Resume epoch/global_step = {epoch}/{global_step}")
        pipeline.transformer.eval()
        for metric_prefix, use_ema_weights in full_eval_passes(config):
            run_eval_pass(metric_prefix, use_ema_weights)
        accelerator.wait_for_everyone()
        executor.shutdown(wait=True)
        return

    while True:
        #################### EVAL ####################
        pipeline.transformer.eval()
        if (
            not skip_resume_epoch_hooks
            and should_run_full_eval(config, epoch, global_step)
            and not (epoch == 0 and getattr(config, "skip_initial_eval", False))
        ):
            for metric_prefix, use_ema_weights in full_eval_passes(config):
                run_eval_pass(metric_prefix, use_ema_weights)
        if (not skip_resume_epoch_hooks) and should_save_checkpoint(config, epoch, global_step):
            save_ckpt(config.save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config)
        skip_resume_epoch_hooks = False
        if max_train_steps > 0 and global_step >= max_train_steps:
            break

        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        prompts = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(prompts, pipeline, config, accelerator.device)
            dataset_indices = torch.as_tensor(
                [metadata["_dataset_index"] for metadata in prompt_metadata],
                device=accelerator.device,
                dtype=torch.long,
            )
            rollout_group_ids = rollout_group_ids_for_batch(
                dataset_indices,
                epoch,
                i,
                config.sample.num_batches_per_epoch,
                len(train_dataset),
            )

            # sample
            if config.sample.same_latent:
                raise NotImplementedError("same_latent is not supported by the AnyFlow SD3.5 port")
            images, latents, log_probs, flowmap_times = generate_images(
                pipeline,
                (prompt_embeds, pooled_prompt_embeds),
                config,
                config.sample.num_steps,
                config.sample.flowmap_post_sde_noise_level,
            )
            # latents: (batch_size, num_steps + 1, channels, height, width), log_probs: (batch_size, num_steps)

            rollout_batch_size = len(prompts)
            timesteps = flowmap_times["timesteps"].repeat(
                rollout_batch_size, 1
            )  # (batch_size, num_transitions)
            t_sigmas = flowmap_times["t_sigmas"].repeat(rollout_batch_size, 1)
            r_sigmas = flowmap_times["r_sigmas"].repeat(rollout_batch_size, 1)
            h_sigmas = flowmap_times["h_sigmas"].repeat(rollout_batch_size, 1)
            valid_mask = flowmap_times["valid_mask"].repeat(rollout_batch_size, 1)

            # compute rewards asynchronously
            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata)
            # yield to to make sure reward computation starts
            time.sleep(0)

            samples.append(
                {
                    "rollout_group_ids": rollout_group_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "timesteps": timesteps,
                    "t_sigmas": t_sigmas,
                    "r_sigmas": r_sigmas,
                    "h_sigmas": h_sigmas,
                    "valid_mask": valid_mask,
                    # entry j is the state before transition j, entry j + 1 the state after it
                    "latents": latents,
                    "log_probs": log_probs,
                    "rewards": rewards,
                }
            )
        # wait for all rewards to be computed
        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards = sample["rewards"].result()
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }

        # collate samples into dict where each entry has shape (num_batches_per_epoch * sample.batch_size, ...)
        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process:
            # last sampled batch
            captions = [f"{prompt:.100} | avg: {avg_reward:.2f}" for prompt, avg_reward in zip(prompts, rewards["avg"])]
            wandb.log({"images": wandb_images(images, captions)}, step=global_step)
        del images
        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        # The purpose of repeating `adv` along the timestep dimension here is to make it easier to introduce timestep-dependent advantages later, such as adding a KL reward.
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        # gather rewards across processes
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.cpu().numpy() for key, value in gathered_rewards.items()}
        # log rewards and images
        if accelerator.is_main_process:
            wandb.log(
                {
                    "epoch": epoch,
                    **{f"reward_{key}": float(np.nanmean(value)) for key, value in gathered_rewards.items()},
                },
                step=global_step,
            )

        # Scale-aligned reward mixing. The raw components are logged above; from here on 'avg' / 'ori_avg' hold the
        # normalised mix that the advantages are built from.
        if getattr(config, "reward_mix", None) is not None:
            mixed_rewards, reward_mix_stats = mix_rewards(
                {name: gathered_rewards[name] for name in config.reward_fn},
                dict(config.reward_fn),
                group_keys=accelerator.gather(samples["rollout_group_ids"]).cpu().numpy(),
                mode=config.reward_mix.mode,
                eps=config.reward_mix.eps,
            )
            mixed_rewards = mixed_rewards.astype(gathered_rewards['ori_avg'].dtype)
            gathered_rewards['ori_avg'] = mixed_rewards
            gathered_rewards['avg'] = np.repeat(mixed_rewards[:, None], num_train_timesteps, axis=1)
            if accelerator.is_main_process:
                wandb.log(
                    {
                        "reward_mixed_std": float(mixed_rewards.std()),
                        **{f"reward_mix_{key}": value for key, value in reward_mix_stats.items()},
                    },
                    step=global_step,
                )

        # per-prompt mean/std tracking of the reward (the Flux branches' rule)
        if config.per_prompt_stat_tracking:
            stat_group_keys = accelerator.gather(samples["rollout_group_ids"]).cpu().numpy()
            advantages = stat_tracker.update(stat_group_keys, gathered_rewards['avg'])
            group_size, trained_prompt_num = stat_tracker.get_stats()
            zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(stat_group_keys, gathered_rewards)
            if accelerator.is_main_process:
                wandb.log(
                    {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                    },
                    step=global_step,
                )
            stat_tracker.clear()
        else:
            advantages = (gathered_rewards['avg'] - gathered_rewards['avg'].mean()) / (gathered_rewards['avg'].std() + 1e-4)

        # ungather advantages; we only need to keep the entries corresponding to the samples on this process
        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )
        if accelerator.is_local_main_process:
            print("advantages: ", samples["advantages"].abs().mean())

        del samples["rewards"]
        del samples["rollout_group_ids"]

        total_batch_size, num_timesteps = samples["timesteps"].shape

        assert num_timesteps == samples["log_probs"].shape[1]
        assert num_timesteps + 1 == samples["latents"].shape[1]

        #################### TRAINING ####################
        for inner_epoch in range(config.train.num_inner_epochs):
            # shuffle samples along batch dimension
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            # rebatch for training
            samples_batched = {
                k: v.reshape(-1, total_batch_size//config.sample.num_batches_per_epoch, *v.shape[1:])
                for k, v in samples.items()
            }

            # dict of lists -> list of dicts for easier iteration
            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            # train
            pipeline.transformer.train()
            info = defaultdict(list)
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                train_timesteps = [step_index  for step_index in range(num_train_timesteps)]
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        prev_sample, log_prob, prev_sample_mean, std_dev_t = compute_log_prob(transformer, pipeline, sample, j, config)
                        if config.train.beta > 0:
                            with torch.no_grad():
                                with unwrap_model(transformer, accelerator).disable_adapter():
                                    _, _, prev_sample_mean_ref, _ = compute_log_prob(transformer, pipeline, sample, j, config)

                        # grpo logic
                        advantages = torch.clamp(
                            sample["advantages"][:, j],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                        unclipped_loss = -advantages * ratio
                        clipped_loss = -advantages * torch.clamp(
                            ratio,
                            1.0 - config.train.clip_range,
                            1.0 + config.train.clip_range,
                        )
                        policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))
                        if config.train.beta > 0:
                            kl_loss = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(
                                dim=tuple(range(1, prev_sample_mean.ndim)), keepdim=True
                            ) / (2 * std_dev_t ** 2)
                            kl_loss = torch.mean(kl_loss)
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(
                            0.5
                            * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2)
                        )
                        info["clipfrac"].append(
                            torch.mean(
                                (
                                    torch.abs(ratio - 1.0) > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_gt_one"].append(
                            torch.mean(
                                (
                                    ratio - 1.0 > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_lt_one"].append(
                            torch.mean(
                                (
                                    1.0 - ratio > config.train.clip_range
                                ).float()
                            )
                        )
                        info["policy_loss"].append(policy_loss)
                        if config.train.beta > 0:
                            info["kl_loss"].append(kl_loss)

                        info["loss"].append(loss)

                        # backward pass
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                transformer.parameters(), config.train.max_grad_norm
                            )
                            for group in optimizer.param_groups:
                                group["lr"] = warmup_lr(config, global_step)
                        optimizer.step()
                        optimizer.zero_grad()

                    # Checks if the accelerator has performed an optimization step behind the scenes
                    if accelerator.sync_gradients:
                        # log training-related stuff
                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch, "lr": optimizer.param_groups[0]["lr"]})
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                        global_step += 1
                        info = defaultdict(list)
                        if should_update_ema(config, accelerator):
                            ema.step(
                                transformer_trainable_parameters,
                                ema_optimization_index(global_step),
                            )
                        if max_train_steps > 0 and global_step >= max_train_steps:
                            stop_training = True
                            break
                if stop_training:
                    break
            if stop_training:
                break

        epoch+=1

    executor.shutdown(wait=True)

if __name__ == "__main__":
    app.run(main)
