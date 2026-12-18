"""FlowMap-OPD on the FLUX.1-lite MeanFlow student: three task specialists (OCR, PickScore, GenEval) distilled into one
student, for scripts/train_meanflow_flux_opd.py.

Entry: ocr_pickscore_geneval_meanflow_flux_opd_3teacher_8gpu. It is built on the FlowMap-GRPO MeanFlow configuration
(the chain of functions below), so rollout schedule, batch layout, LoRA and evaluation are those of the specialists'
runs. The supervision is chosen with environment variables, see scripts/launch/train_three_specialists.sh.
"""
import ml_collections
import imp
import os
import re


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


def get_config(name):
    return globals()[name]()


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


def _env_float(name, default):
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


def _meanflow_ocr_pickscore_flowmap_grpo_config(gpu_number, train_batch_size, resume):
    # OCR prompts stay the task: each one quotes the target text that the OCR reward parses.
    config = _meanflow_ocr_flowmap_grpo_config(gpu_number, train_batch_size, resume)

    ocr_weight = _env_float("FLOWMAP_MIX_OCR_WEIGHT", 0.7)
    if not 0.0 < ocr_weight < 1.0:
        raise ValueError(f"FLOWMAP_MIX_OCR_WEIGHT must be strictly between 0 and 1; got {ocr_weight}.")
    ocr_percent = int(round(ocr_weight * 100))
    config.reward_fn = {"ocr": ocr_percent / 100, "pickscore": (100 - ocr_percent) / 100}

    # OCR is in [0, 1] and raw PickScore logits are around 20, so each component is normalised on the
    # gathered rollout batch before the weighted sum. See flow_grpo/reward_mixing.py for the modes.
    config.reward_mix = ml_collections.ConfigDict()
    config.reward_mix.mode = os.environ.get("FLOWMAP_REWARD_MIX_MODE", "").strip() or "within_group"
    config.reward_mix.eps = 1e-6

    # Same choice as the PickScore branch: the PickScore scorer takes GPU memory next to the rollout.
    config.activation_checkpointing = True

    mode = "resume" if resume else "noresume"
    suffix = "_8gpu" if gpu_number == 8 else ""
    mix_tag = f"ocr{ocr_percent}_pick{100 - ocr_percent}"
    if config.reward_mix.mode != "within_group":
        mix_tag += f"_{config.reward_mix.mode}"
    config.run_name = f"meanflow_ocr_pickscore_flowmap_grpo_{mix_tag}_{mode}{suffix}"
    output_root = _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", os.path.join(os.getcwd(), "logs/ocr_pickscore"))
    config.save_dir = os.path.join(output_root, config.run_name)
    config.checkpoint_inference.output_root = os.path.join(config.save_dir, "checkpoint_compare")
    return config


def _meanflow_ocr_pickscore_flowmap_opd_config(gpu_number, train_batch_size):
    """FlowMap-OPD with the noisy map kernel (Flow-Map GRPO's post_flow_sde transition, eps = h, lambda = a):
    distil the OCR+PickScore GRPO teacher (its LoRA, loaded as a frozen second adapter) into a fresh student LoRA on
    on-policy student rollouts. Rollout, schedule, batch layout, LoRA and evaluation are the teacher run's; rewards
    are only logged."""
    config = _meanflow_ocr_pickscore_flowmap_grpo_config(gpu_number, train_batch_size, resume=False)
    config.opd = ml_collections.ConfigDict()
    config.opd.teacher_lora_path = _env_path(
        "MEANFLOW_OPD_TEACHER_LORA",
        os.path.join(os.getcwd(), "checkpoints/teachers/ocr_pickscore/lora"),
    )
    config.opd.weight_mode = os.environ.get("FLOWMAP_OPD_WEIGHT_MODE", "").strip() or "raw_kl"
    # map_noisy = the post_flow_sde transition KL; diagonal = instantaneous-velocity matching only
    config.opd.route = os.environ.get("FLOWMAP_OPD_ROUTE", "").strip() or "map_noisy"
    # behaviour-noise knob for the rollout only (the loss kernel keeps config.sample.flowmap_post_sde_noise_level):
    # unset = same as the kernel (the teacher run's a = 0.7); 0 = deterministic native flow-map sampling
    # offline evaluation of a checkpoint at several sampling-step counts (eval_only mode): "1,2,5,10"
    config.opd.eval_steps_list = os.environ.get("FLOWMAP_OPD_EVAL_STEPS", "").strip()
    config.eval_only = False
    _roll = os.environ.get("FLOWMAP_OPD_ROLLOUT_NOISE", "").strip()
    with config.opd.ignore_type():
        config.opd.rollout_noise_level = float(_roll) if _roll else None
    if config.opd.route not in ("map_noisy", "diagonal", "vc", "map_det", "source", "dest"):
        raise ValueError(f"FLOWMAP_OPD_ROUTE must be map_noisy|diagonal|vc|map_det|source|dest, got {config.opd.route!r}")
    config.train.learning_rate = _env_float("FLOWMAP_OPD_LR", 1e-4)
    config.train.beta = 0.0
    config.train.lora_path = None  # the student always starts at the base model
    config.resume_from = _env_optional_path("MEANFLOW_GRPO_RESUME_FROM")
    config.reward_mix = ml_collections.ConfigDict()
    config.reward_mix.mode = "none"
    config.reward_mix.eps = 1e-6
    suffix = "_8gpu" if gpu_number == 8 else ""
    route_tag = "grpoanchor" if config.opd.route == "map_noisy" else config.opd.route
    if config.opd.rollout_noise_level is not None:
        route_tag += f"_roll{config.opd.rollout_noise_level:g}".replace(".", "p")
    config.run_name = f"meanflow_ocr_pickscore_flowmap_opd_{route_tag}{suffix}"
    output_root = _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", os.path.join(os.getcwd(), "logs/ocr_pickscore_opd"))
    config.save_dir = os.path.join(output_root, config.run_name)
    config.checkpoint_inference.output_root = os.path.join(config.save_dir, "checkpoint_compare")
    return config


def _parse_teacher_spec(spec):
    """"ocr=<dir>;pickscore=<dir>;geneval=<dir>" (';' or '+' separated: sbatch --export splits on commas)."""
    out = {}
    for item in [x for x in spec.replace("+", ";").split(";") if x.strip()]:
        task, _, path = item.partition("=")
        out[task.strip()] = path.strip()
    return out


_OPD_3TEACHER_DEFAULTS = {  # the three specialist checkpoints (EMA adapters of the FlowMap-GRPO runs)
    "ocr": os.path.join(os.getcwd(), "checkpoints/teachers/ocr/lora_ema"),
    "pickscore": os.path.join(os.getcwd(), "checkpoints/teachers/pickscore/lora_ema"),
    "geneval": os.path.join(os.getcwd(), "checkpoints/teachers/geneval/lora_ema"),
}


def _meanflow_3teacher_flowmap_opd_config(gpu_number, train_batch_size):
    """FlowMap-OPD three-specialist consolidation (1:1:1 task mixing): one student
    LoRA from the base MeanFlow model, three frozen specialist adapters (OCR / PickScore / GenEval) routed per prompt
    task, prompts drawn 1:1:1 from the three task sets, deterministic native 5-step rollouts, the
    route selected by FLOWMAP_OPD_ROUTE:
      diagonal (vc lambda_c = 0) | map_noisy (kernel noise FLOWMAP_OPD_KERNEL_NOISE, default 0.1) | map_det | source | dest."""
    config = _meanflow_ocr_pickscore_flowmap_opd_config(gpu_number, train_batch_size)
    config.prompt_fn = "multitask"
    config.opd.tasks = ["ocr", "pickscore", "geneval"]
    config.opd.task_datasets = {
        "ocr": ["text", os.path.join(os.getcwd(), "dataset/ocr")],
        "pickscore": ["text", os.path.join(os.getcwd(), "dataset/pickscore")],
        "geneval": ["geneval", os.path.join(os.getcwd(), "dataset/geneval")],
    }
    spec = os.environ.get("MEANFLOW_OPD_TEACHERS", "").strip()
    teachers = dict(_OPD_3TEACHER_DEFAULTS)
    teachers.update(_parse_teacher_spec(spec) if spec else {})
    missing = [t for t in config.opd.tasks if t not in teachers]
    if missing:
        raise ValueError(f"MEANFLOW_OPD_TEACHERS lacks {missing}")
    config.opd.teachers = {t: teachers[t] for t in config.opd.tasks}
    config.opd.teacher_lora_path = ""  # single-teacher path unused
    route = os.environ.get("FLOWMAP_OPD_ROUTE", "").strip() or "diagonal"
    if route not in ("diagonal", "vc", "map_noisy", "map_det", "source", "dest"):
        raise ValueError(f"FLOWMAP_OPD_ROUTE must be diagonal|vc|map_noisy|map_det|source|dest, got {route!r}")
    config.opd.route = route
    config.opd.lambda_c = _env_float("FLOWMAP_OPD_LAMBDA_C", 0.0)  # route vc: consistency coefficient
    # deterministic state collection unless overridden (FLOWMAP_OPD_ROLLOUT_NOISE); the map_noisy kernel keeps its own noise
    _roll = os.environ.get("FLOWMAP_OPD_ROLLOUT_NOISE", "").strip()
    with config.opd.ignore_type():
        config.opd.rollout_noise_level = float(_roll) if _roll else 0.0
    config.opd.kernel_noise_level = _env_float("FLOWMAP_OPD_KERNEL_NOISE", 0.1)
    config.sample.flowmap_post_sde_noise_level = config.opd.kernel_noise_level  # lambda of the ASFMC kernel (eps = h)
    # derivative routes (source / dest): stopped same-point JVP by default, mixed interval rule, as in the ImageNet experiments
    config.opd.deriv = os.environ.get("FLOWMAP_OPD_DERIV", "").strip() or "jvp"
    config.opd.fd_eta = _env_float("FLOWMAP_OPD_FD_ETA", 1e-3)
    config.opd.diag_frac = _env_float("FLOWMAP_OPD_DIAG_FRAC", 0.75)
    config.opd.p_native = _env_float("FLOWMAP_OPD_P_NATIVE", 0.5)
    config.opd.adaptive_p = _env_float("FLOWMAP_OPD_ADAPTIVE_P", 1.0 if route in ("source", "dest") else 0.0)
    config.opd.adaptive_eps = _env_float("FLOWMAP_OPD_ADAPTIVE_EPS", 1e-6)
    # monitoring only: log the student's / teacher's source-consistency residual during training (never optimised)
    config.opd.monitor_consistency = os.environ.get("FLOWMAP_OPD_MONITOR_CONSISTENCY", "").strip() in ("1", "true", "yes")
    config.opd.monitor_consistency_every = int(_env_float("FLOWMAP_OPD_MONITOR_EVERY", 8))
    # rollout rewards are logged per task only (OCR / PickScore computable in-process; GenEval is scored offline)
    config.reward_fn = {"ocr": 0.5, "pickscore": 0.5}
    config.eval_freq_steps = int(_env_float("FLOWMAP_OPD_EVAL_FREQ_STEPS", 40))
    config.save_freq = int(_env_float("FLOWMAP_OPD_SAVE_FREQ_EPOCHS", 10))  # 1 epoch = 2 optimizer steps -> every 20 steps
    config.eval_raw = True
    suffix = "_8gpu" if gpu_number == 8 else ""
    config.run_name = f"meanflow_3teacher_flowmap_opd_{route}{suffix}"
    output_root = _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", os.path.join(os.getcwd(), "logs/three_teacher_opd"))
    config.save_dir = os.path.join(output_root, config.run_name)
    config.checkpoint_inference.output_root = os.path.join(config.save_dir, "checkpoint_compare")
    return config


def ocr_pickscore_geneval_meanflow_flux_opd_3teacher_8gpu():
    return _meanflow_3teacher_flowmap_opd_config(gpu_number=8, train_batch_size=3)
