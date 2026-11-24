#!/usr/bin/env bash
#SBATCH --job-name=compv1-preflight-800
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/preflight_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/preflight_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.preflight_videos \
  --manifest video_physical/lora_composition_study/data/composition_v1/manifests/expert_restitution.jsonl \
  --split restitution --expected-clips 800 --expected-frames 97 --retries 3 \
  --report video_physical/lora_composition_study/data/composition_v1/preflight/train_800_97f.json
