#!/usr/bin/env bash
#SBATCH --job-name=vjepa-phyco-preflight
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_preflight_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_preflight_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
root=video_physical/lora_composition_study/vjepa_physics_v1
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.vjepa_physics_v1.preflight_worldmodel_data \
  --manifest "$root/manifests/train.jsonl" --manifest "$root/manifests/development.jsonl" --manifest "$root/manifests/test.jsonl" \
  --output "$root/manifests/decode_preflight.jsonl"
