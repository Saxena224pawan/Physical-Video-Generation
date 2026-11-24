#!/usr/bin/env bash
#SBATCH --job-name=wan-lora-check
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_lora_check_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_lora_check_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_feasibility "$@"
