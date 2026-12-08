#!/usr/bin/env bash
#SBATCH --job-name=a14b-checkpoint-hash
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/a14b_checkpoint_hash_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/a14b_checkpoint_hash_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.build_a14b_checkpoint_manifest \
 --base /home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers \
 --output video_physical/lora_composition_study/runs/wan22_t2v_a14b/evaluation_v1_repaired_diagnostic/base_checkpoint_manifest.json
