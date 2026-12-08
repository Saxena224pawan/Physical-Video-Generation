#!/usr/bin/env bash
#SBATCH --job-name=compv1-motion-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-31%1
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/a14b_motion_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/a14b_motion_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.a14b_motion_score "$@"
