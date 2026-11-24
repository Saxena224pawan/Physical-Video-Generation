#!/usr/bin/env bash
#SBATCH --job-name=phyco-prop-lora
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=18:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_lora_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_lora_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
category="$1"
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train \
  --split "$category" \
  --manifest video_physical/data/phyco_properties/manifests/training_manifest.jsonl \
  --output-root video_physical/adapters_properties \
  --steps 1000 --rank 16 --height 256 --width 448 --lr 0.0001
