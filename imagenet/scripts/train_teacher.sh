#!/bin/bash
# FlowMap-GRPO training of one XL/2 teacher on 8 GPUs.
# Usage: scripts/train_teacher.sh mmd | classifier | dino_prototype
# Logging uses Weights & Biases: set WANDB_API_KEY or WANDB_API_KEY_FILE (and optionally WANDB_ENTITY).
set -euo pipefail
source "$(dirname "$0")/env.sh"
REWARD="${1:?usage: train_teacher.sh mmd|classifier|dino_prototype}"
GPUS="${GPUS:-8}"
ENTITY=(); [[ -n "${WANDB_ENTITY:-}" ]] && ENTITY=(--wandb-entity "${WANDB_ENTITY}")

case "${REWARD}" in
  mmd)
    python -m torch.distributed.run --standalone --nproc_per_node="${GPUS}" teacher_grpo/train_xl_distributed.py \
      --run-name XL2_mmd --reward mmd --ckpt "${XL_CKPT}" --feats "${FEATS}" --run-root "${RUNS}/teachers" \
      --max-epochs 1000 --groups-per-epoch 48 --group-size 24 --sample-batch-size 24 --train-batch-size 8 \
      --lr 3e-4 --seed 42 --save-freq 25 --eval-freq 25 --resume auto --wandb-project flowmap_opd "${ENTITY[@]}"
    ;;
  classifier|dino_prototype)
    python -m torch.distributed.run --standalone --nproc_per_node="${GPUS}" teacher_grpo/train_xl_distributed.py \
      --run-name "XL2_${REWARD}" --reward "${REWARD}" --ckpt "${XL_CKPT}" --feats "${FEATS}" --run-root "${RUNS}/teachers" \
      --max-epochs 1000 --groups-per-epoch 48 --group-size 24 --sample-batch-size 24 --train-batch-size 8 \
      --lr 3e-4 --seed 0 --save-freq 25 --eval-freq 25 --resume auto \
      --classifier-weights "${ASSETS}/convnext_base_imagenet1k_v1.pt" \
      --dino-model "${ASSETS}/dinov2-small" --dino-bank "${ASSETS}/dino_refs.pt" \
      --diversity-beta 1 --recall-k 3 --cov-shrinkage 0.1 --wandb-project flowmap_opd "${ENTITY[@]}"
    ;;
  *) echo "unknown reward ${REWARD}"; exit 1 ;;
esac
