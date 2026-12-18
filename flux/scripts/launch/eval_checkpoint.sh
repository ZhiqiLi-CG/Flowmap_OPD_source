#!/usr/bin/env bash
# Evaluate a checkpoint of scripts/launch/train_three_specialists.sh on the OCR and PickScore test prompts
# (EMA and raw weights) at one or several numbers of sampling steps. 8 GPUs, from the flux/ directory.
#
#   CKPT                    <run>/checkpoints/checkpoint-<step>   (required)
#   FLOWMAP_OPD_EVAL_STEPS  numbers of sampling steps, "+"-separated (default 5)
#   FLOWMAP_GRPO_OUTPUT_ROOT  where the results are written (default logs/three_teacher_opd_eval)
# Results: <output root>/<run name>/full_eval_latest_eval_<task>_<N>step.json (EMA) and full_eval_latest_eval_raw_<task>_<N>step.json (raw).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export FLOWMAP_OPD_EVAL_STEPS="${FLOWMAP_OPD_EVAL_STEPS:-5}"
export FLOWMAP_OPD_ROUTE="${FLOWMAP_OPD_ROUTE:-vc}"
export FLOWMAP_GRPO_OUTPUT_ROOT="${FLOWMAP_GRPO_OUTPUT_ROOT:-logs/three_teacher_opd_eval}"
export MEANFLOW_GRPO_RESUME_FROM="${CKPT:?set CKPT to a checkpoint directory}"
unset MEANFLOW_GRPO_LORA_PATH
export TOKENIZERS_PARALLELISM=false

PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"

exec accelerate launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes 8 \
  --main_process_port "${PORT}" \
  scripts/train_meanflow_flux_opd.py \
  --config config/meanflow_flux_opd.py:ocr_pickscore_geneval_meanflow_flux_opd_3teacher_8gpu \
  --config.eval_only=True \
  "$@"
