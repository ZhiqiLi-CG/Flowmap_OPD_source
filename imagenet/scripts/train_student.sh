#!/bin/bash
# FlowMap-OPD distillation of one XL/2 teacher into a B/2 student (one GPU, 300 epochs).
# Usage: scripts/train_student.sh REWARD CONFIG
#   REWARD: mmd | classifier | dino_prototype
#   CONFIG: velocity_consistency_{0,0.01,0.1,1,10} | stochastic_map_{0.1,0.2,0.4,0.8} | deterministic_map |
#           source_induced | destination_induced          (velocity_consistency_0.01 is the paper's method)
# The teacher adapter defaults to the checkpoint used in the paper (mmd: epoch 175, classifier: epoch 600,
# dino_prototype: epoch 500; raw weights); override with TEACHER_LORA. Set WANDB=1 to log to Weights & Biases.
set -euo pipefail
source "$(dirname "$0")/env.sh"
REWARD="${1:?usage: train_student.sh REWARD CONFIG}"
CONFIG="${2:?usage: train_student.sh REWARD CONFIG}"

case "${REWARD}" in
  mmd)            EPOCH=0175 ;;
  classifier)     EPOCH=0600 ;;
  dino_prototype) EPOCH=0500 ;;
  *) echo "unknown reward ${REWARD}"; exit 1 ;;
esac
TEACHER_DIR="${RUNS}/teachers/XL2_${REWARD}"
TEACHER_LORA="${TEACHER_LORA:-${TEACHER_DIR}/checkpoints/epoch${EPOCH}.pt}"

case "${CONFIG}" in
  velocity_consistency_*) SUPERVISION=(--route vc --lambda-c "${CONFIG#velocity_consistency_}") ;;
  stochastic_map_*)       SUPERVISION=(--route map_noisy --lam "${CONFIG#stochastic_map_}" --anchor-eps 0.01) ;;
  deterministic_map)      SUPERVISION=(--route map_det) ;;
  source_induced)         SUPERVISION=(--route source --diag-frac 0.75 --weight-mode unit --adaptive-p 1 --adaptive-eps 1e-6 --grad-rule stop_correction) ;;
  destination_induced)    SUPERVISION=(--route dest --diag-frac 0 --weight-mode unit --adaptive-p 1 --adaptive-eps 1e-6 --grad-rule stop_correction) ;;
  *) echo "unknown configuration ${CONFIG}"; exit 1 ;;
esac

# Classifier and DINO students also report the teacher's reward on the evaluation images.
REWARD_EVAL=(); [[ "${REWARD}" != mmd ]] && REWARD_EVAL=(--reward-eval-config "${TEACHER_DIR}/args.json")
LOGGING=(); [[ "${WANDB:-0}" == 1 ]] && LOGGING=(--wandb --wandb-project flowmap_opd)
[[ "${WANDB:-0}" == 1 && -n "${WANDB_ENTITY:-}" ]] && LOGGING+=(--wandb-entity "${WANDB_ENTITY}")

python train_flowmap_opd.py --run-name "B2_from_XL2_${REWARD}_${CONFIG}" \
  --ckpt "${B_CKPT}" --teacher-ckpt "${XL_CKPT}" --teacher-lora "${TEACHER_LORA}" \
  --family mf --rollout-family mf --behavior student --lam-roll 0 --p-native 0.5 \
  --source-direction student --source-target direct --dest-query student --deriv jvp \
  --seed 0 --lr 1e-4 --rollouts-per-epoch 256 --updates-per-epoch 4 --sample-batch-size 16 --train-batch-size 16 \
  --max-epochs 300 --eval-freq 25 --eval-steps 4 --eval-legacy5 --select-steps 4 --save-freq 25 --resume auto \
  --feats "${FEATS}" --run-root "${RUNS}/students/${REWARD}" \
  "${SUPERVISION[@]}" "${REWARD_EVAL[@]}" "${LOGGING[@]}"
