#!/usr/bin/env bash
# A14B retries: the previous A100 allocation exposed only 40 GB VRAM.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
base=wan22_t2v_a14b
checkpoint=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers
[[ -f "$checkpoint/model_index.json" ]] || { echo "Incomplete A14B checkpoint" >&2; exit 2; }
mkdir -p "$study/logs" "$study/runs/$base"
preflight=$(sbatch --parsable --partition=a40 "$study/slurm/preflight_train_clips.sbatch")
echo "preflight=$preflight"
for expert in force friction restitution; do
  id=$(sbatch --parsable --dependency="afterok:${preflight}" --partition=a40 --job-name="compv1-${base}-${expert}-mr" "$study/slurm/train_expert.sbatch" "$base" "$expert")
  echo "${expert}=$id"
done
