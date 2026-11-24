#!/usr/bin/env bash
#SBATCH --job-name=vjepa-phyco-train
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# This cluster's A40 partition caps individual jobs at 24 hours.
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_train_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_train_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
cache=/home/vault/v123be/v123be36/video_physical/vjepa_physics_v1/latent_cache
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.vjepa_physics_v1.train_action_predictor \
  --train-index "$cache/train/epoch_0000/shard_0000/index.jsonl" \
  --development-index "$cache/development/epoch_0000/shard_0000/index.jsonl"
