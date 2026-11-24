#!/usr/bin/env bash
# Usage: sbatch method_knots_ties.sbatch <base_id> [adapter_root] [output_name]
# Selects density/basis size on validation only and writes a rank-16 fused LoRA.
#SBATCH --job-name=compv1-knots-ties
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_ties_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_ties_%j.err
set -euo pipefail
base_id=${1:?base_id required}
adapter_root=${2:-video_physical/lora_composition_study/adapters/${base_id}}
output_name=${3:-knots_ties}
cd /home/hpc/v123be/v123be36
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.run_composition_method \
  --method knots_ties --base-id "$base_id" --adapter-root "$adapter_root" \
  --output "video_physical/lora_composition_study/runs/${base_id}/${output_name}"
