#!/usr/bin/env bash
# Five fully completed seed blocks (0-4) from the live eight-seed v3 render.
# This writes a separate preliminary tracker report and never alters renders.
#SBATCH --job-name=compv1-physics-v3-prelim
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/physics_v3_prelim_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/physics_v3_prelim_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.evaluate_generated_physics \
  --base-id wan22_t2v_a14b --evaluation-id evaluation_v3_multiseed \
  --seed-replicas 5 \
  --output video_physical/lora_composition_study/runs/wan22_t2v_a14b/evaluation_v3_multiseed/generated_physics_preliminary_seed0_4
