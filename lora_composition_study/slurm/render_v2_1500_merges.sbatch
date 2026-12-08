#!/bin/bash
#SBATCH --job-name=v2-1500-render
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=23:00:00
#SBATCH --array=0-7%2
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_1500_render_%x_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_1500_render_%x_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
args=(--method "${1:?method required}")
if [[ "${2:-full}" == smoke ]]; then args+=(--max-cases 1); fi
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u \
  -m video_physical.lora_composition_study.render_v2_1500_merges "${args[@]}"
