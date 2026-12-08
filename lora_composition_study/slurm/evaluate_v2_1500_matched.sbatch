#!/bin/bash
#SBATCH --job-name=v2-1500-physics
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_1500_physics_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_1500_physics_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u -m video_physical.lora_composition_study.evaluate_v2_1500_matched "${1:-score}"
