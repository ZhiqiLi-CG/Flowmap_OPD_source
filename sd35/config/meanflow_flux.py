"""The FlowMap-GRPO MeanFlow base configuration that config/sd35.py builds on (rollout schedule, batch layout, LoRA,
EMA and evaluation settings)."""
import ml_collections


import imp


import os


base = imp.load_source("base", os.path.join(os.path.dirname(__file__), "base.py"))


def compressibility():
    config = base.get_config()

    config.pretrained.model = "stabilityai/stable-diffusion-3.5-medium"
    config.dataset = os.path.join(os.getcwd(), "dataset/pickscore")

    config.use_lora = True

    config.sample.batch_size = 8
    config.sample.num_batches_per_epoch = 4

    config.train.batch_size = 4
    config.train.gradient_accumulation_steps = 2

    # prompting
    config.prompt_fn = "general_ocr"

    # rewards
    config.reward_fn = {"jpeg_compressibility": 1}
    config.per_prompt_stat_tracking = True
    return config


def general_ocr_meanflow_flux_flowmap_4h200():
    gpu_number = 4
    config = compressibility()
    config.dataset = os.path.join(os.getcwd(), "dataset/ocr")

    config.pretrained.model = "Freepik/flux.1-lite-8B"
    config.pretrained.meanflow_checkpoint = "checkpoints/T2I-Distill/flux1lite_meanflow.pt"

    config.sample.num_steps = 4
    config.sample.eval_num_steps = 4
    config.sample.guidance_scale = 3.5
    config.sample.eval_guidance_scale = 3.5
    config.sample.flowmap_delta = 0.01
    config.sample.max_sequence_length = 256

    config.resolution = 512
    config.sample.train_batch_size = 2
    config.sample.num_image_per_prompt = 8
    target_unique_prompts_per_epoch = 16
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.sample.test_batch_size = 4

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.75
    config.train.beta = 0.0
    config.train.learning_rate = 1e-4
    config.sample.global_std = True
    config.sample.same_latent = False
    config.train.ema = True
    config.mixed_precision = "bf16"
    config.use_lora = True
    config.activation_checkpointing = False
    config.save_freq = 20
    config.eval_freq = 20
    config.skip_initial_eval = True
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta001"
    config.reward_fn = {
        "ocr": 1.0,
    }
    config.prompt_fn = "general_ocr"
    config.per_prompt_stat_tracking = True
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta005():
    config = general_ocr_meanflow_flux_flowmap_4h200()
    config.sample.flowmap_delta = 0.05
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta005"
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs6_group24_lr3e4_beta004_acc8():
    gpu_number = 4
    config = general_ocr_meanflow_flux_flowmap_4h200_delta005()
    config.sample.flowmap_delta = 0.03
    config.sample.flowmap_random_nodes = False
    config.sample.flowmap_min_node_gap = 0.0
    config.sample.train_batch_size = 6
    config.sample.num_image_per_prompt = 24
    config.train.batch_size = config.sample.train_batch_size
    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.train.gradient_accumulation_steps = 8
    config.train.learning_rate = 3e-4
    config.train.beta = 0.04
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs6-group24-lr3e4-beta004-groupnum48-acc8-stateful"
    config.save_freq = 10
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr3e4_beta004_acc8_save10():
    config = general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs6_group24_lr3e4_beta004_acc8()
    config.sample.train_batch_size = 12
    config.train.batch_size = config.sample.train_batch_size
    config.sample.num_batches_per_epoch = 16
    config.train.gradient_accumulation_steps = 8
    config.train.beta = 0.04
    config.save_freq = 10
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs12-group24-lr3e4-beta004-acc8-save10"
    config.checkpoint_inference = ml_collections.ConfigDict()
    config.checkpoint_inference.enabled = True
    config.checkpoint_inference.output_root = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs12-group24-lr3e4-beta004-acc8-save10/checkpoint_compare"
    config.checkpoint_inference.steps = 4
    config.checkpoint_inference.flowmap_delta = 0.03
    config.checkpoint_inference.max_sequence_length = config.sample.max_sequence_length
    config.checkpoint_inference.height = 512
    config.checkpoint_inference.width = 512
    config.checkpoint_inference.skip_initial = True
    config.checkpoint_inference.force = False
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr3e4_beta004_acc8_save10_finaltailode():
    config = general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr3e4_beta004_acc8_save10()
    config.sample.flowmap_final_step_mode = "final_tail_ode"
    config.sample.flowmap_final_sde_delta = 0.03
    config.sample.flowmap_final_sde_noise_level = config.sample.noise_level
    config.train.timestep_fraction = 1.0
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs12-group24-lr3e4-beta004-acc8-save10-finaltailode-fd003"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    config.checkpoint_inference.final_step_mode = config.sample.flowmap_final_step_mode
    config.checkpoint_inference.final_sde_delta = config.sample.flowmap_final_sde_delta
    config.checkpoint_inference.final_sde_noise_level = config.sample.flowmap_final_sde_noise_level
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr1e4_beta01_acc8_save10_finaltailode():
    config = general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr3e4_beta004_acc8_save10_finaltailode()
    config.train.learning_rate = 1e-4
    config.train.beta = 0.1
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs12-group24-lr1e4-beta01-acc8-save10-finaltailode-fd003"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr1e4_beta002_acc8_save10_finaltailode():
    config = general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr1e4_beta01_acc8_save10_finaltailode()
    config.train.beta = 0.02
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-4h200-delta003-fixednodes-bs12-group24-lr1e4-beta002-acc8-save10-finaltailode-fd003"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def general_ocr_meanflow_flux_flowmap_5h200_postflowsde_flowgrpo6h_fixednodes_bs6_group24_lr3e4_beta0_group48_acc24_save5_eval10_detinfer():
    gpu_number = 4
    config = general_ocr_meanflow_flux_flowmap_4h200_delta003_fixednodes_bs12_group24_lr1e4_beta002_acc8_save10_finaltailode()

    config.sample.num_steps = 5
    config.sample.eval_num_steps = 5
    config.sample.flowmap_random_nodes = False
    config.sample.flowmap_min_node_gap = 0.0
    config.sample.flowmap_terminal_base_sigma = 0.05
    config.sample.flowmap_kernel_type = "post_flow_sde"

    # Train rollout is stochastic; eval and checkpoint inference are deterministic.
    config.sample.flowmap_post_sde_noise_level = 0.7
    config.sample.flowmap_eval_post_sde_noise_level = 0.0
    config.sample.flowmap_endpoint_noise_level = 0.7
    # Revert to the original post-flow SDE step-size rule: h = t - r
    # in shifted-sigma space for each stochastic step.
    with config.sample.ignore_type():
        config.sample.flowmap_sde_h_schedule = None
    config.sample.flowmap_sde_h_num_steps = 6
    config.sample.flowmap_final_step_mode = "deterministic"
    config.sample.flowmap_final_sde_delta = None

    # Match the recent CM optimizer/training scale.
    config.sample.train_batch_size = 6
    config.sample.num_image_per_prompt = 24
    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.8
    config.train.learning_rate = 3e-4
    config.train.beta = 0.0
    config.train.clip_range = 1e-4
    config.sample.global_std = True
    config.sample.same_latent = False
    config.train.ema = True
    config.save_freq = 5
    config.eval_freq = 10
    config.skip_initial_eval = True
    config.num_checkpoint_limit = 5
    config.save_dir = "logs/ocr/meanflow-flux-flowmap-5h200-postflowsde-htrdiff-tnode005-fixednodes-bs6-group24-lr3e4-beta0-group48-acc24-save5-eval10-detinfer"
    config.resume_from = "logs/ocr/meanflow-flux-flowmap-5h200-postflowsde-hflowgrpo6-tnode005-fixednodes-bs6-group24-lr3e4-beta0-group48-acc24-save5-eval10-detinfer/checkpoints/checkpoint-260"

    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    config.checkpoint_inference.steps = config.sample.num_steps
    config.checkpoint_inference.flowmap_terminal_base_sigma = config.sample.flowmap_terminal_base_sigma
    config.checkpoint_inference.final_step_mode = config.sample.flowmap_final_step_mode
    config.checkpoint_inference.final_sde_delta = None
    config.checkpoint_inference.flowmap_kernel_type = config.sample.flowmap_kernel_type
    config.checkpoint_inference.flowmap_endpoint_noise_level = config.sample.flowmap_endpoint_noise_level
    config.checkpoint_inference.flowmap_post_sde_noise_level = 0.0
    with config.checkpoint_inference.ignore_type():
        config.checkpoint_inference.flowmap_sde_h_schedule = config.sample.flowmap_sde_h_schedule
    config.checkpoint_inference.flowmap_sde_h_num_steps = config.sample.flowmap_sde_h_num_steps
    config.checkpoint_inference.force = True
    return config


def _env_path(name, default):
    return os.path.expanduser(os.environ.get(name, default))


def _env_optional_path(name):
    value = os.environ.get(name, "").strip()
    return os.path.expanduser(value) if value else None


def _meanflow_ocr_flowmap_grpo_config(gpu_number, train_batch_size, resume):
    config = general_ocr_meanflow_flux_flowmap_5h200_postflowsde_flowgrpo6h_fixednodes_bs6_group24_lr3e4_beta0_group48_acc24_save5_eval10_detinfer()

    config.expected_num_processes = gpu_number
    config.dataset = _env_path("FLOWMAP_OCR_DATASET", os.path.join(os.getcwd(), "dataset/ocr"))
    config.pretrained.model = _env_path("MEANFLOW_FLUX_MODEL_PATH", "Freepik/flux.1-lite-8B")
    config.pretrained.meanflow_checkpoint = _env_path(
        "MEANFLOW_CHECKPOINT_PATH",
        os.path.join(os.getcwd(), "checkpoints/T2I-Distill/flux1lite_meanflow.pt"),
    )

    config.sample.num_steps = 5
    config.sample.eval_num_steps = 5
    config.sample.train_batch_size = train_batch_size
    config.sample.num_image_per_prompt = 24
    config.sample.num_batches_per_epoch = 48
    config.train.batch_size = train_batch_size
    config.train.gradient_accumulation_steps = 24
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.8
    config.train.learning_rate = 3e-4
    config.train.beta = 0.0
    config.train.lora_path = _env_optional_path("MEANFLOW_GRPO_LORA_PATH")

    config.activation_checkpointing = True
    config.train.ema = True
    config.save_freq = 5
    config.eval_freq = 10
    config.eval_freq_steps = 20
    config.eval_raw = True
    config.eval_seed = 42
    config.skip_initial_eval = True
    config.num_checkpoint_limit = 5
    # Checkpoints at multiples of this many optimizer steps are kept forever, outside the rolling limit above.
    config.permanent_save_freq_steps = 50
    config.num_epochs = 100000
    config.max_train_steps = 0

    mode = "resume" if resume else "noresume"
    gpu_suffix = "_8gpu" if gpu_number == 8 else ""
    config.run_name = f"meanflow_ocr_flowmap_grpo_main_{mode}{gpu_suffix}"
    output_root = _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", os.path.join(os.getcwd(), "logs/ocr"))
    config.save_dir = os.path.join(output_root, config.run_name)
    config.resume_from = _env_optional_path("MEANFLOW_GRPO_RESUME_FROM") if resume else None
    config.checkpoint_inference.output_root = os.path.join(config.save_dir, "checkpoint_compare")
    config.checkpoint_inference.steps = config.sample.num_steps
    config.checkpoint_inference.flowmap_post_sde_noise_level = 0.0
    return config
