#!/usr/bin/env bash
#SBATCH --job-name=compv1-render-a100
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --array=0-31
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_a100_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_a100_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.render_selected_methods
