#!/usr/bin/env bash
#SBATCH --job-name=compose-suite
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/compose_suite_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/compose_suite_%j.err
set -euo pipefail; cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.generate_composition_prompt_suite
