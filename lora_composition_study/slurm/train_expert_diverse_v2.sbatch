#!/bin/bash
#SBATCH --job-name=diversev2-expert
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
expert="${1:?expert required}"
case "$expert" in gravity|force|friction|restitution) ;; *) exit 2 ;; esac
model=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers
out=/home/vault/v123be/v123be36/video_physical/composition_v2_diverse/adapters/wan22_t2v_a14b
[[ -f "$model/model_index.json" ]] || { echo 'Base checkpoint missing' >&2; exit 3; }
[[ ! -e "$out/$expert" ]] || { echo 'Output already exists; refusing overwrite' >&2; exit 4; }
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train \
  --split train --manifest-expert "$expert" --output-name "$expert" --base-id wan22_t2v_a14b \
  --manifest "video_physical/lora_composition_study/data/composition_v2_diverse/manifests/expert_${expert}_candidate.jsonl" \
  --preflight-report video_physical/lora_composition_study/data/composition_v2_diverse/preflight/train_4800_49f.json \
  --output-root "$out" --model-dir "$model" --memory-reduced --steps 1500 --rank 16 \
  --height 256 --width 448 --frames 49 --lr 0.0001 --seed 42
