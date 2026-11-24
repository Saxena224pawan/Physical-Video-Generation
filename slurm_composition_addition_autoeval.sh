#!/usr/bin/env bash
#SBATCH --job-name=composition-addition-eval
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/composition_addition_eval_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/composition_addition_eval_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.phyco_composition_autoeval
