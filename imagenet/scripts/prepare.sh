#!/bin/bash
# Download the pretrained MeanFlow checkpoints and the frozen reward models, and build the feature banks.
# Requires one GPU and the ImageNet-1k 256x256 parquet shards under $IMAGENET_DATA.
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Pretrained MeanFlow SiT-B/2, SiT-L/2 and SiT-XL/2 checkpoints -> checkpoints/
python model_zoo/download.py

# ConvNeXt-Base (torchvision IMAGENET1K_V1) and DINOv2-small -> $ASSETS
python teacher_grpo/prepare_reward_models.py --out "${ASSETS}"

# Inception features: 50 reference + 50 held-out real images per class
(cd teacher_grpo && python prepare_refs.py --data-dir "$(realpath "${IMAGENET_DATA}")" --out "$(realpath -m "${FEATS}")" --max-shards 6)

# DINOv2 features of the 50 reference images per class (classes 0-99)
python teacher_grpo/prepare_dino_refs.py --data-dir "${IMAGENET_DATA}" --out "${ASSETS}/dino_refs.pt" \
  --dino-model "${ASSETS}/dinov2-small" --max-shards 6
