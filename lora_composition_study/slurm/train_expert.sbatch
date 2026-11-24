#!/usr/bin/env bash
#SBATCH --job-name=compv1-expert
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/expert_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/expert_%x_%j.err
set -euo pipefail
base_id="$1"
expert="$2"
case "$base_id" in
  wan22_1_3b) model=/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers ;;
  wan22_t2v_a14b) model=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers ;;
  *) echo "Unknown base_id: $base_id" >&2; exit 2 ;;
esac
[[ -f "$model/model_index.json" ]] || { echo "Incomplete base: $model" >&2; exit 3; }
cd /home/hpc/v123be/v123be36
mkdir -p video_physical/lora_composition_study/logs
preflight=video_physical/lora_composition_study/data/composition_v1/preflight/train_800_97f.json
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train   --split "$expert" --base-id "$base_id"   --manifest "video_physical/lora_composition_study/data/composition_v1/manifests/expert_${expert}.jsonl" --preflight-report "$preflight"   --output-root "video_physical/lora_composition_study/adapters/${base_id}"   --model-dir "$model" --memory-reduced --steps 1500 --rank 16 --height 256 --width 448 --lr 0.0001 --seed 42
