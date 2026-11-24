#!/usr/bin/env bash
#SBATCH --job-name=compv1-prepare
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/prepare_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/prepare_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
mkdir -p video_physical/lora_composition_study/logs
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.prepare_pool_table --extract
