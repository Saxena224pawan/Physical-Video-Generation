#!/usr/bin/env bash
#SBATCH --job-name=compv1-ziplora-plus-rest-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/ziplora_plus_restitution_a14b_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/ziplora_plus_restitution_a14b_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.run_ziplora_plus_restitution --base-id wan22_t2v_a14b --zip-run video_physical/lora_composition_study/runs/wan22_t2v_a14b/ziplora --output video_physical/lora_composition_study/runs/wan22_t2v_a14b/ziplora_plus_restitution
