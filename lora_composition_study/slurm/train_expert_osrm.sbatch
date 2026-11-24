#!/usr/bin/env bash
# Train one OSRM-style expert.  Dependencies are set by submit_osrm_training.sh:
# force → friction (orthogonal to force) → restitution (orthogonal to both).
#SBATCH --job-name=compv1-osrm-expert
#SBATCH --partition=a40
# The scheduler allocates host RAM proportionally to requested GPUs and rejects
# an explicit --mem for GPU jobs. Two A40s provide the needed host-RAM headroom
# for A14B plus frozen OSRM reference deltas; the trainer uses one device.
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/osrm_expert_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/osrm_expert_%x_%j.err
set -euo pipefail
base_id=${1:?base_id required}
expert=${2:?expert required}
shift 2
case "$base_id" in
  wan22_1_3b) model=/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers ;;
  wan22_t2v_a14b) model=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers ;;
  *) echo "unknown base: $base_id" >&2; exit 2 ;;
esac
[[ -f "$model/model_index.json" ]] || { echo "Incomplete base: $model" >&2; exit 3; }
cd /home/hpc/v123be/v123be36
args=()
for ref in "$@"; do args+=(--orthogonal-reference "$ref"); done
if ((${#args[@]})); then args+=(--orthogonality-weight 0.05); fi
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train \
  --split "$expert" --base-id "$base_id" \
  --manifest "video_physical/lora_composition_study/data/composition_v1/manifests/expert_${expert}.jsonl" \
  --preflight-report video_physical/lora_composition_study/data/composition_v1/preflight/train_800_97f.json \
  --output-root "video_physical/lora_composition_study/adapters_osrm/${base_id}" \
  --model-dir "$model" --memory-reduced --steps 1500 --rank 16 --height 256 --width 448 --lr 0.0001 --seed 42 \
  "${args[@]}"
