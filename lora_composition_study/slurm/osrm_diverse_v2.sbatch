#!/bin/bash
#SBATCH --job-name=diversev2-osrm
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_osrm_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_osrm_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
expert="${1:?expert required}"
case "$expert" in friction|restitution) ;; *) exit 2 ;; esac
root=/home/vault/v123be/v123be36/video_physical/composition_v2_diverse
out="$root/osrm/wan22_t2v_a14b"
[[ ! -e "$out/$expert" ]] || { echo 'Refusing to overwrite OSRM output' >&2; exit 4; }
refs=(--orthogonal-reference "$root/adapters/wan22_t2v_a14b/force")
if [[ "$expert" = restitution ]]; then refs+=(--orthogonal-reference "$out/friction"); fi
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.wan_lora_train \
  --split train --manifest-expert "$expert" --output-name "$expert" --base-id wan22_t2v_a14b \
  --manifest "video_physical/lora_composition_study/data/composition_v2_diverse/manifests/expert_${expert}_candidate.jsonl" \
  --preflight-report video_physical/lora_composition_study/data/composition_v2_diverse/preflight/train_4800_49f.json \
  --output-root "$out" --model-dir /home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers \
  --strict-orthogonality --orthogonality-weight 0.05 "${refs[@]}" \
  --memory-reduced --steps 1500 --rank 16 --height 256 --width 448 --frames 49 --lr 0.0001 --seed 42
