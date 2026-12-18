#!/usr/bin/env bash
# FlowMap-OPD on the AnyFlow SD3.5-Medium student: the OCR, PickScore and GenEval specialists -> one student.
# Runs on one node with 8 GPUs, from the sd35/ directory, in the GenEval environment plus PaddleOCR (see the README).
#
#   SD35_PATH                 SD3.5-Medium (default: stabilityai/stable-diffusion-3.5-medium)
#   ANYFLOW_SD35_LORA_DIR     AnyFlow LoRAs of MeanFlowNFT (default: checkpoints/MeanFlowNFT_hf)
#   SD35_OPD_TEACHER_DIR      specialists' adapters <dir>/{ocr,pickscore,geneval}/lora_ema (default: checkpoints/teachers)
#   GENEVAL_MMDET_CONFIG, GENEVAL_MASK2FORMER_CHECKPOINT, GENEVAL_CLIP_CKPT   GenEval scorer assets
#   ANYFLOW_SD35_OUTPUT_ROOT  where the run is written (default logs/anyflow_sd35)
#   ANYFLOW_SD35_RESUME_FROM  <run>/checkpoints/checkpoint-<step>, to continue a run
#   MAX_TRAIN_STEPS           optimizer steps (default 300)
# Further arguments are passed to the trainer as --config.* overrides, e.g. --config.opd.lambda_c=0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
NP="${NUM_PROCESSES:-8}"
PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"

exec accelerate launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes "${NP}" \
  --main_process_port "${PORT}" \
  scripts/train_sd35_opd.py --config config/sd35_opd.py:three_specialists \
  "--config.max_train_steps=${MAX_TRAIN_STEPS:-300}" "$@"
