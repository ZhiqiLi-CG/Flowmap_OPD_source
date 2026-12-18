#!/bin/bash
# FID with 50,000 generated images (500 per class, classes 0-99) against all real training images of these classes,
# for the pretrained B/2 model, the MMD teacher and the epoch-300 MMD students.
# Needs all 40 training shards of the ImageNet-1k 256x256 parquet dataset under $IMAGENET_DATA.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export FID_REF="${FID_REF:-data/fid_stats/in256_c0-99_train_stats.npz}"
export FID_OUT="${FID_OUT:-${RUNS}/fid50k}"
[[ -f "${FID_REF}" ]] || python model_zoo/eval_fid50k.py ref
python model_zoo/eval_fid50k.py base base
python model_zoo/eval_fid50k.py teacher teacher "${TEACHER_LORA:-${RUNS}/teachers/XL2_mmd/checkpoints/epoch0175.pt}"
for dir in "${RUNS}/students/mmd"/B2_from_XL2_mmd_*; do
  name="$(basename "${dir}")"
  python model_zoo/eval_fid50k.py "${name#B2_from_XL2_mmd_}" student "${dir}/checkpoints/final.pt"
done
