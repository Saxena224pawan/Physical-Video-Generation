#!/usr/bin/env bash
# Render one completed new fusion method on 32 frozen control cells × 8 shared
# seeds. Array task = one seed replica = 32 MP4s. The two-GPU request obtains
# 120 GB host RAM for the CPU-offloaded A14B pipeline.
# Usage: sbatch render_new_method_v4_a14b.sbatch <method> [evaluation_id]
#SBATCH --job-name=compv1-render-new-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --array=0-7%8
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_new_a14b_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_new_a14b_%A_%a.err
set -euo pipefail
method=${1:?method required}
evaluation_id=${2:-evaluation_v4_new_methods}
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.render_new_method_v4 \
  --method "$method" --evaluation-id "$evaluation_id" --seed-replicas 8
