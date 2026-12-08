#!/bin/bash
#SBATCH --job-name=diversev2-preflight
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_preflight_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_preflight_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.preflight_videos \
  --manifest video_physical/lora_composition_study/data/composition_v2_diverse/manifests/train_clips.jsonl \
  --split train --expected-clips 4800 --expected-frames 49 --retries 3 \
  --report video_physical/lora_composition_study/data/composition_v2_diverse/preflight/train_4800_49f.json
