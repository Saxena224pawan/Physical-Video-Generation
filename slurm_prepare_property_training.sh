#!/usr/bin/env bash
#SBATCH --job-name=phyco-prop-prep
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_prep_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/property_prep_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.prepare_property_training
