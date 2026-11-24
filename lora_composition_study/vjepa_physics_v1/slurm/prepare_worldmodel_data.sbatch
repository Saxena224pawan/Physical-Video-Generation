#!/usr/bin/env bash
#SBATCH --job-name=vjepa-phyco-prepare
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=08:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_prepare_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_prepare_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.vjepa_physics_v1.prepare_worldmodel_data --extract
