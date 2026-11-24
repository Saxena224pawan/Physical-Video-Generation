#!/usr/bin/env bash
# Validation-only finaliser after all nine corresponding grid array tasks pass.
# Usage: sbatch select_knots_grid.sbatch <knots_ties|knots_dare_ties> [grid_prefix] [output_prefix]
#SBATCH --job-name=compv1-select-knots
#SBATCH --partition=a40
# Alex requires a GPU allocation even for this lightweight validation-only
# filesystem selection task.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/select_knots_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/select_knots_%j.err
set -euo pipefail
method=${1:?method required}
grid_prefix=${2:-$method}
output_prefix=${3:-$method}
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.select_knots_grid \
  --method "$method" \
  --grid-root "video_physical/lora_composition_study/runs/wan22_t2v_a14b/${grid_prefix}_grid" \
  --output "video_physical/lora_composition_study/runs/wan22_t2v_a14b/${output_prefix}" --expected 9
