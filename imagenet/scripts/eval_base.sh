#!/bin/bash
# Pretrained B/2 model under the evaluation of the students: FID / precision / recall and the classifier and DINO
# reward metrics (classes 0-99, 50 images per class, 1 / 4 / 5 sampling steps). Needs the two reward teachers' args.json.
set -euo pipefail
source "$(dirname "$0")/env.sh"
python teacher_grpo/eval_reward_metrics.py --ckpt "${B_CKPT}" --feats "${FEATS}" \
  --reward-eval-config "${RUNS}/teachers/XL2_classifier/args.json" \
  --reward-eval-config "${RUNS}/teachers/XL2_dino_prototype/args.json" \
  --run-name B2_base_reward_eval --out "${RUNS}/eval/B2_base_reward_eval"
