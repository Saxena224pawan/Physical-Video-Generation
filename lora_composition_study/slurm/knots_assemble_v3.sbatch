#!/bin/bash
#SBATCH --job-name=diversev2-knots-assemble
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_assemble_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_assemble_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
case "${1:?method required}" in knots_ties) offset=0 ;; knots_dare_ties) offset=9 ;; *) exit 2 ;; esac
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u \
  -m video_physical.lora_composition_study.sharded_knots_diverse_v2 assemble "$((SLURM_ARRAY_TASK_ID+offset))"
