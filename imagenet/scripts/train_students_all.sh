#!/bin/bash
# The twelve student configurations of one reward, run one after another on one GPU.
# Usage: scripts/train_students_all.sh mmd | classifier | dino_prototype
set -euo pipefail
REWARD="${1:?usage: train_students_all.sh REWARD}"
for CONFIG in velocity_consistency_0 velocity_consistency_0.01 velocity_consistency_0.1 velocity_consistency_1 velocity_consistency_10 \
              stochastic_map_0.1 stochastic_map_0.2 stochastic_map_0.4 stochastic_map_0.8 \
              deterministic_map source_induced destination_induced; do
  bash "$(dirname "$0")/train_student.sh" "${REWARD}" "${CONFIG}"
done
