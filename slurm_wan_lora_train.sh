#!/usr/bin/env bash
#SBATCH --job-name=wan-lora
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_lora_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_lora_%j.err
set -euo pipefail; cd /home/hpc/v123be/v123be36
split="$1"; shift
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train --split "$split" "$@"
metrics="video_physical/adapters/$split/metrics.jsonl"
if [[ -s "$metrics" ]]; then
  /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.plot_lora_training "$metrics" "video_physical/adapters/$split/training_loss.png"
fi
