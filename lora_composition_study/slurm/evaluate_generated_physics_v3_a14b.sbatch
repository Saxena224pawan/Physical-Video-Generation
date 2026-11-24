#!/usr/bin/env bash
#SBATCH --job-name=compv1-physics-v3-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/generated_physics_v3_a14b_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/generated_physics_v3_a14b_%j.err

set -euo pipefail
cd /home/hpc/v123be/v123be36

exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python \
  -m video_physical.lora_composition_study.evaluate_generated_physics \
  --base-id wan22_t2v_a14b --evaluation-id evaluation_v3_multiseed --seed-replicas 8
