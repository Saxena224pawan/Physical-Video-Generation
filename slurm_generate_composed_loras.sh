#!/usr/bin/env bash
#SBATCH --job-name=compose-loras
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/compose_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/compose_%j.err
set -euo pipefail; cd /home/hpc/v123be/v123be36
mode="$1"; weights="$2"; out="$3"
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.generate_composed_property_loras --mode "$mode" --weights "$weights" --output "$out"
