#!/bin/bash
#SBATCH --job-name=diversev2-knots-select
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_knots_select_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_knots_select_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
method="${1:?method required}"
case "$method" in knots_ties|knots_dare_ties) ;; *) exit 2 ;; esac
root=/home/vault/v123be/v123be36/video_physical/composition_v2_diverse/merges/wan22_t2v_a14b
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.select_knots_grid \
  --method "$method" --grid-root "$root/${method}_grid_v2" \
  --output "$root/${method}_selected_v2" --expected 9
