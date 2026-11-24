#!/usr/bin/env bash
#SBATCH --job-name=vjepa-phyco-cache
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_cache_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_cache_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
case "${SLURM_ARRAY_TASK_ID}" in
  0) split=train ;;
  1) split=development ;;
  2) split=test ;;
  *) exit 2 ;;
esac
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.vjepa_physics_v1.cache_vjepa_latents \
  --split "$split" --manifest "video_physical/lora_composition_study/vjepa_physics_v1/manifests/${split}.jsonl" --batch-size 4
