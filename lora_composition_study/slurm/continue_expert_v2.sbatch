#!/bin/bash
#SBATCH --job-name=v2-expert-continue
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_continue_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/v2_continue_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
expert="${1:?expert required}"
mode="${2:-full}"
case "$expert" in force|friction|restitution|gravity) ;; *) exit 2 ;; esac
args=(--expert "$expert")
case "$mode" in
  smoke) args+=(--end-step 1501 --checkpoints 1501 --output-root "/scratch/v123be36/v2_continue_smoke_${SLURM_JOB_ID}") ;;
  full) ;;
  *) exit 2 ;;
esac
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u \
  -m video_physical.lora_composition_study.continue_experts_v2 "${args[@]}"
