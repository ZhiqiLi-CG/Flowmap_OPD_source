#!/usr/bin/env bash
# FlowMap-OPD on the FLUX.1-lite MeanFlow student: the OCR, PickScore and GenEval specialists -> one student.
# Runs on one node with 8 GPUs, from the flux/ directory.
#
#   MEANFLOW_FLUX_MODEL_PATH   FLUX.1-lite-8B (default: Freepik/flux.1-lite-8B)
#   MEANFLOW_CHECKPOINT_PATH   MeanFlow student (default: checkpoints/T2I-Distill/flux1lite_meanflow.pt)
#   MEANFLOW_OPD_TEACHERS      "ocr=<dir>;pickscore=<dir>;geneval=<dir>", the specialists' LoRA adapters
#                              (default: checkpoints/teachers/<task>/lora_ema)
#   FLOWMAP_OPD_ROUTE          supervision, see the README (default here: vc)
#   FLOWMAP_OPD_LAMBDA_C       weight of the consistency penalty for route vc (default here: 0.001)
#   FLOWMAP_OPD_LR             student learning rate (default 1e-4)
#   MAX_TRAIN_STEPS            optimizer steps (default 300)
#   RESUME_FROM                <run>/checkpoints/checkpoint-<step>, to continue a run
#   FLOWMAP_GRPO_OUTPUT_ROOT   where the run is written (default logs/three_teacher_opd)
# Further arguments are passed to the trainer, e.g. --config.eval_freq_steps=20.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export FLOWMAP_OPD_ROUTE="${FLOWMAP_OPD_ROUTE:-vc}"
export FLOWMAP_OPD_LAMBDA_C="${FLOWMAP_OPD_LAMBDA_C:-0.001}"
export FLOWMAP_OPD_LR="${FLOWMAP_OPD_LR:-1e-4}"
export FLOWMAP_OPD_WEIGHT_MODE="${FLOWMAP_OPD_WEIGHT_MODE:-raw_kl}"
export FLOWMAP_OPD_KERNEL_NOISE="${FLOWMAP_OPD_KERNEL_NOISE:-0.1}"
export FLOWMAP_OPD_DERIV="${FLOWMAP_OPD_DERIV:-jvp}"
# logs the consistency residuals of student and teachers during training (monitoring only)
export FLOWMAP_OPD_MONITOR_CONSISTENCY="${FLOWMAP_OPD_MONITOR_CONSISTENCY:-1}"
export MEANFLOW_GRPO_RESUME_FROM="${RESUME_FROM:-}"
unset MEANFLOW_GRPO_LORA_PATH
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"

exec accelerate launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes 8 \
  --main_process_port "${PORT}" \
  scripts/train_meanflow_flux_opd.py \
  --config config/meanflow_flux_opd.py:ocr_pickscore_geneval_meanflow_flux_opd_3teacher_8gpu \
  "--config.max_train_steps=${MAX_TRAIN_STEPS:-300}" \
  "--config.num_checkpoint_limit=${NUM_CHECKPOINT_LIMIT:-0}" \
  "$@"
