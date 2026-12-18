"""FlowMap-OPD with three task specialists on AnyFlow SD3.5-M, for scripts/train_sd35_opd.py.

Built from the SD3.5 three-reward FlowMap-GRPO config (sd35.anyflow_sd35_three_rewards_warmup10), so everything not set
below is that run's: AnyFlow SD3.5-M base (both AnyFlow LoRAs folded in), static shift 3, CFG-free, 128 T5 tokens,
512^2; the 5-step flow-map grid with terminal base sigma 0.05 (nodes 1, 0.906, 0.768, 0.548, 0.136, 0); the three
training prompt sets in equal shares (seed 0) and the K-repeat sampler (48 groups of 24 = 1152 rollouts per round:
8 GPUs x 12 per batch x 12 batches); 12 per GPU micro-batch, gradient accumulation 6 x 4 transitions = two optimizer
steps per round, timestep_fraction 0.8 (the first four source states); F32 LoRA r64 / alpha 128 on attention and
feed-forward; AdamW lr 3e-4 (wd 1e-4) with a 10-step linear warmup, grad clip 1; EMA 0.9 every 8 steps; full eval on
the three test sets every 20 steps (EMA and raw, eta 0, eval seed 42, base eval at step 0); a checkpoint every 5
rounds, 5 kept, every 50 steps kept for good; seed 42.

FlowMap-OPD's own (as in the FLUX three-specialist run, route vc with lambda_c = 0.001):
deterministic native rollouts (rollout noise 0); the frozen specialists as extra adapters, each prompt routed to the
teacher of its task; loss ||v_S - v_T||^2 (unit weight) + lambda_c * stopped-JVP source consistency, lambda_c 0.001,
r = next native node w.p. 0.5 else uniform on (0, t) in the network's sigma; rewards only logged.
"""
import os
import sys

import ml_collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd35 import anyflow_sd35_three_rewards_warmup10  # noqa: E402

RUN_NAME = "anyflow_sd35_three_specialists_opd"
# the SD3.5 single-reward FlowMap-GRPO specialists (the *_warmup10 entries of config/sd35.py), EMA adapters
TEACHER_DIR = os.path.expanduser(os.environ.get("SD35_OPD_TEACHER_DIR", os.path.join(os.getcwd(), "checkpoints/teachers")))
TEACHERS = {
    "ocr": f"{TEACHER_DIR}/ocr/lora_ema",
    "pickscore": f"{TEACHER_DIR}/pickscore/lora_ema",
    "geneval": f"{TEACHER_DIR}/geneval/lora_ema",
}


def three_specialists():
    config = anyflow_sd35_three_rewards_warmup10()
    # state collection through the native deterministic rollout
    config.sample.flowmap_post_sde_noise_level = 0.0
    config.opd = ml_collections.ConfigDict(dict(
        tasks=["ocr", "pickscore", "geneval"],   # task ids, in this order
        teachers=dict(TEACHERS),
        lambda_c=0.001,                          # weight of the consistency penalty
        p_native=0.5,                            # r = next native node w.p. p_native, else U(0, t)
    ))
    config.eval_limit = 0                        # prompts per eval set; 0 = all
    config.max_train_steps = 300
    config.run_name = RUN_NAME
    config.save_dir = os.path.join(os.path.dirname(config.save_dir), RUN_NAME)
    return config


def get_config(name):
    return globals()[name]()
