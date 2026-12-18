#!/bin/bash
# Epoch-300 students of one reward (and the pretrained B/2 model) sampled with 4, 5, 8 and 16 steps on the grids
# linspace(1, 0.05, n) followed by 0 (K = 3, 4, 7, 15 in the paper).
# Usage: scripts/eval_step_counts.sh [REWARD]      (default: mmd)
set -euo pipefail
source "$(dirname "$0")/env.sh"
REWARD="${1:-mmd}"
export STEP_SWEEP_OUT="${RUNS}/b2_step_sweep/${REWARD}"
python model_zoo/eval_b2_step_sweep.py --key base
for dir in "${RUNS}/students/${REWARD}"/B2_from_XL2_"${REWARD}"_*; do
  name="$(basename "${dir}")"
  python model_zoo/eval_b2_step_sweep.py --key "${name#B2_from_XL2_${REWARD}_}" --checkpoint "${dir}/checkpoints/final.pt"
done
