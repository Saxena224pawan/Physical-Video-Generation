#!/bin/bash -l
#SBATCH --job-name=wan-base-phyco
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_base_phyco_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_base_phyco_%j.err

set -euo pipefail
PROJECT_ROOT=/home/hpc/v123be/v123be36
PYTHON_BIN=${PYTHON_BIN:-${PROJECT_ROOT}/.conda/envs/sceneweaver_runtime/bin/python3.11}
export PYTHONPATH=${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" -m video_physical.baseline_wan_pilot "$@"
