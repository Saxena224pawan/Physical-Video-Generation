#!/usr/bin/env bash
# Usage: sbatch method_knots_dare_ties.sbatch <base_id> [adapter_root]
#SBATCH --job-name=compv1-knots-dare
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_dare_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_dare_%j.err
set -euo pipefail
base_id=${1:?base_id required}
adapter_root=${2:-video_physical/lora_composition_study/adapters/${base_id}}
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.run_composition_method \
  --method knots_dare_ties --base-id "$base_id" --adapter-root "$adapter_root" \
  --output "video_physical/lora_composition_study/runs/${base_id}/knots_dare_ties"
