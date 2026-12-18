"""FlowMap-GRPO on AnyFlow SD3.5-Medium (MeanFlowNFT's SD3.5 flow-map policy) for our three tasks: GenEval, OCR,
PickScore, one reward per run.

Everything not listed below is the MeanFlow Flow-Map GRPO configuration (config/meanflow_flux.py: 512^2, 5 flow-map steps with post-flow SDE and a deterministic last
jump, groups of 24, 48 groups = 1152 images per epoch, two optimizer steps per epoch, lr 3e-4, clip 1e-4, LoRA
r64 on attention and feed-forward, EMA, full eval every 20 steps). Changed: the base model and what it fixes
(SD3.5's static shift 3, CFG-free sampling, 128 T5 tokens; with the branches' terminal base sigma 0.05 the nodes
are 1, 0.906, 0.768, 0.548, 0.136, 0), post-flow SDE noise 0.5 instead of 0.7
(SDE_ETA), and 12 images per GPU per micro-batch instead of 3 (same epoch and optimizer steps, fewer and larger
micro-batches). No KL to the base, as on the Flux branches (KL_BETA). GenEval keeps its branch's scorer, metrics and eval settings.
"""
import os
import sys

import ml_collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meanflow_flux import _env_optional_path, _env_path, _meanflow_ocr_flowmap_grpo_config  # noqa: E402

# task -> (dataset, prompt_fn); the reward is the task's own
TASKS = {
    "geneval": ("geneval", "geneval"),
    "ocr": ("ocr", "general_ocr"),
    "pickscore": ("pickscore", "general_ocr"),
}
KL_BETA = 0.0
TRAIN_BATCH_SIZE = 12  # images per GPU per sampling / training micro-batch
# post-flow SDE noise of the rollouts. On the base, 0.7 (the branches') costs PickScore -0.46 against eta 0 and leaves
# grain; 0.5 costs -0.15 and keeps most of the SDE share of the within-group reward variance
SDE_ETA = 0.5


def _anyflow_sd35(task):
    dataset, prompt_fn = TASKS[task]
    config = _meanflow_ocr_flowmap_grpo_config(gpu_number=8, train_batch_size=TRAIN_BATCH_SIZE, resume=False)
    # same epoch (48 groups of 24 = 1152 images) and two optimizer steps per epoch as the branches' 3 x 48 x acc 24;
    # only the per-GPU chunk is larger (SD3.5-M fits 12: 42 GB, 2x faster than 3)
    config.sample.num_batches_per_epoch = 48 * 3 // TRAIN_BATCH_SIZE
    config.train.gradient_accumulation_steps = 24 * 3 // TRAIN_BATCH_SIZE
    config.pretrained.model = _env_path("SD35_PATH", "stabilityai/stable-diffusion-3.5-medium")
    lora_dir = _env_path("ANYFLOW_SD35_LORA_DIR", os.path.join(os.getcwd(), "checkpoints/MeanFlowNFT_hf"))
    # MeanFlowNFT's two AnyFlow stages, folded into the base in this order (pre_merge_paths, then load_path)
    config.pretrained.anyflow_loras = [
        os.path.join(lora_dir, "anyflow_pretrain/generator_ema.pt"),
        os.path.join(lora_dir, "anyflow_onpolicy/generator_ema.pt"),
    ]
    del config.pretrained["meanflow_checkpoint"]
    del config["checkpoint_inference"]

    config.sample.flowmap_post_sde_noise_level = SDE_ETA
    config.sample.max_sequence_length = 128
    config.sample.guidance_scale = 1.0
    config.sample.eval_guidance_scale = 1.0

    config.dataset = os.path.join(os.getcwd(), "dataset", dataset)
    config.prompt_fn = prompt_fn
    config.reward_fn = {task: 1.0}
    config.train.beta = KL_BETA

    if task == "geneval":
        # as geneval_meanflow_flux_grpo_8gpu (config/meanflow_flux_geneval.py)
        config.skip_initial_eval = False
        config.sample.test_batch_size = 2

    config.run_name = f"anyflow_sd35_{task}"
    output_root = _env_path("ANYFLOW_SD35_OUTPUT_ROOT", os.path.join(os.getcwd(), "logs/anyflow_sd35"))
    config.save_dir = os.path.join(output_root, config.run_name)
    config.resume_from = _env_optional_path("ANYFLOW_SD35_RESUME_FROM")
    return config


def anyflow_sd35_geneval():
    return _anyflow_sd35("geneval")


def anyflow_sd35_ocr():
    return _anyflow_sd35("ocr")


def anyflow_sd35_pickscore():
    return _anyflow_sd35("pickscore")


def _warmup10(task):
    # the constant-lr runs move the policy hardest around step 5 (2nd-step approx_kl 1e-3 to 1e-2) and the PickScore
    # eval drops before it recovers (step 20: -0.18 EMA vs +0.05 with this warmup); ramp the lr linearly over the
    # first 10 optimizer steps
    config = _anyflow_sd35(task)
    config.train.lr_warmup_steps = 10
    config.run_name += "_warmup10"
    config.save_dir += "_warmup10"
    return config


def anyflow_sd35_pickscore_warmup10():
    return _warmup10("pickscore")


def anyflow_sd35_ocr_warmup10():
    return _warmup10("ocr")


def anyflow_sd35_geneval_warmup10():
    return _warmup10("geneval")


def anyflow_sd35_three_rewards_warmup10():
    # One LoRA for OCR, PickScore and GenEval, every other setting as the single-reward runs above. The rewards are
    # mixed as in the MeanFlow OCR + PickScore configs (flow_grpo/reward_mixing.py): each rollout group is one task, a
    # reward counts wherever it is defined (PickScore on all prompts, OCR and GenEval on their own), each is normalised
    # by its pooled within-group std per availability pattern, the weights are renormalised inside a group. Training
    # prompts are the three sets in equal shares; the eval scores each reward on its own test set with its own batch
    # size and noise, so the numbers compare with the single-reward runs.
    # It runs in the GenEval environment plus PaddleOCR. peft 0.10 there would keep the LoRA in BF16, as
    # the GenEval run; lora_float32 keeps it in F32, as the OCR and PickScore runs.
    config = _warmup10("geneval")
    dataset = os.path.join(os.getcwd(), "dataset")
    config.prompt_fn = "three_tasks"
    config.dataset = os.path.join(dataset, "ocr")
    config.reward_fn = {"ocr": 1.0, "pickscore": 1.0, "geneval": 1.0}
    config.reward_mix = ml_collections.ConfigDict({"mode": "within_group", "eps": 1e-6})
    config.train_prompt_mix = ml_collections.ConfigDict({
        "ocr_dataset": os.path.join(dataset, "ocr"),
        "pickscore_dataset": os.path.join(dataset, "pickscore"),
        "geneval_dataset": os.path.join(dataset, "geneval"),
        "seed": 0,
    })
    config.eval_batch_sizes = ml_collections.ConfigDict({"ocr": 4, "pickscore": 4, "geneval": 2})
    config.train.lora_float32 = True
    config.run_name = "anyflow_sd35_three_rewards_warmup10"
    config.save_dir = os.path.join(os.path.dirname(config.save_dir), config.run_name)
    return config


def get_config(name):
    return globals()[name]()
