#!/usr/bin/env bash
#SBATCH --job-name=compv1-render-a14b
#SBATCH --partition=a40
# The A14B pipeline uses CPU offload. On this cluster two A40 allocations are
# required to receive the 120 GB host-memory cgroup that keeps those weights
# out of the 60 GB single-GPU limit. Inference itself uses one GPU.
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --array=0-31%1
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_a14b_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/render_a14b_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.render_a14b_comparison "$@"
