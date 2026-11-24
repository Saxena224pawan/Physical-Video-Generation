#!/usr/bin/env bash
# 32 control cells × 8 shared seeds. A14B is deliberately serial because each
# render task uses two A40 GPUs and the model's CPU offload needs large RAM.
#SBATCH --job-name=compv1-render-v3-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --array=0-255%1
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_v3_a14b_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_v3_a14b_%A_%a.err

set -euo pipefail
cd /home/hpc/v123be/v123be36

exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.render_comparison_v3_multiseed \
  --base-id wan22_t2v_a14b --seed-replicas 8
