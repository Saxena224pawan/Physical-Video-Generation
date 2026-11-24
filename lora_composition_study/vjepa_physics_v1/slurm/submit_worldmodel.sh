#!/usr/bin/env bash
# Submit only after the official V-JEPA 2 checkpoint has been manually staged.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study/vjepa_physics_v1
checkpoint=/home/vault/v123be/v123be36/models/vjepa2/vjepa2-vitl-fpc64-256
if [[ ! -d "$checkpoint" ]] || ! find "$checkpoint" -type f -print -quit | grep -q .; then
  echo "Missing official generic encoder at $checkpoint" >&2
  exit 2
fi
prepare=$(sbatch --parsable "$study/slurm/prepare_worldmodel_data.sbatch")
preflight=$(sbatch --parsable --dependency="afterok:${prepare}" "$study/slurm/preflight_worldmodel_data.sbatch")
cache=$(sbatch --parsable --dependency="afterok:${preflight}" "$study/slurm/cache_vjepa_latents.sbatch")
train=$(sbatch --parsable --dependency="afterok:${cache}" "$study/slurm/train_action_predictor.sbatch")
score=$(sbatch --parsable --dependency="afterok:${train}" "$study/slurm/score_and_rerank.sbatch")
mkdir -p "$study/provenance"
printf '{"prepare":"%s","preflight":"%s","cache":"%s","train":"%s","score":"%s"}\n' "$prepare" "$preflight" "$cache" "$train" "$score" > "$study/provenance/slurm_jobs.json"
printf 'prepare=%s\npreflight=%s\ncache=%s\ntrain=%s\nscore=%s\n' "$prepare" "$preflight" "$cache" "$train" "$score"
