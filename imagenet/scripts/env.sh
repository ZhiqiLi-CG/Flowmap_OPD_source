#!/bin/bash
# Shared paths for the launch scripts. Every variable can be overridden from the environment.
# Relative paths are resolved from the imagenet/ directory, which becomes the working directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export XL_CKPT="${XL_CKPT:-checkpoints/sit_xl_2_meanflow_ema.pt}"       # pretrained MeanFlow SiT-XL/2 (teacher backbone)
export B_CKPT="${B_CKPT:-checkpoints/sit_b_2_meanflow_ema.pt}"          # pretrained MeanFlow SiT-B/2 (student backbone)
export IMAGENET_DATA="${IMAGENET_DATA:-data/imagenet1k_256/data}"       # ImageNet-1k 256x256 parquet shards (train-*.parquet)
export FEATS="${FEATS:-data/inception_feats.pt}"                        # Inception feature bank (reference / held-out real images)
export ASSETS="${ASSETS:-data/reward_assets}"                           # ConvNeXt-Base weights, DINOv2-small, DINO reference bank
export RUNS="${RUNS:-runs}"                                             # output root
export MEANFLOW_REPO="${MEANFLOW_REPO:-$PWD/third_party/MeanFlow-PyTorch}"
export DIVERSITY_GRPO_DIR="${DIVERSITY_GRPO_DIR:-$PWD/teacher_grpo}"
export PYTHONUNBUFFERED=1
