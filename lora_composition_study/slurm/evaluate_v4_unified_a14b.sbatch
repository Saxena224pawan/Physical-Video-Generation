#!/usr/bin/env bash
# Runs only after both new-method render arrays complete. It retains the frozen
# v3 tracker records and evaluates the four new v4 fusion method render sets.
#SBATCH --job-name=compv1-eval-v4-unified
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/eval_v4_unified_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/eval_v4_unified_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.evaluate_v4_unified \
  --evaluation-id evaluation_v4_new_methods --seed-replicas 8
