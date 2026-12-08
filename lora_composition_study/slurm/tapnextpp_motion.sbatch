#!/usr/bin/env bash
#SBATCH --job-name=tapnextpp-motion
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/tapnextpp_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/tapnextpp_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.tapnextpp_motion "$@"
