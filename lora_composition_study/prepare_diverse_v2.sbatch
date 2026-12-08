#!/bin/bash
#SBATCH --job-name=phyco-diverse-v2
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=23:00:00
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/data/composition_v2_diverse/prepare_%j.log

set -euo pipefail
cd /home/hpc/v123be/v123be36
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PYTHON=/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python
"$PYTHON" -m video_physical.lora_composition_study.prepare_diverse_v2 convert
"$PYTHON" -m video_physical.lora_composition_study.prepare_diverse_v2 finalize
