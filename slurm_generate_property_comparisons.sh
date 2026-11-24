#!/usr/bin/env bash
#SBATCH --job-name=property-compare
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_compare_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_compare_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.generate_property_comparisons
