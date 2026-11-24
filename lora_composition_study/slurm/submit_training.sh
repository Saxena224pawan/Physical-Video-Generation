#!/usr/bin/env bash
# Submit only the shared data preparation and independent expert fine-tuning stage.
# Composition branches are dependent on all three expert adapters per base.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
mkdir -p "$study/logs" "$study/runs"
prep=$(sbatch --parsable "$study/slurm/prepare.sbatch")
echo "prepare=$prep"
preflight=$(sbatch --parsable --dependency="afterok:${prep}" --partition=a40 "$study/slurm/preflight_train_clips.sbatch")
echo "preflight=$preflight"
for base in wan22_1_3b wan22_t2v_a14b; do
  partition=a40
  [[ "$base" == wan22_t2v_a14b ]] && partition=a100
  case "$base" in
    wan22_1_3b) checkpoint=/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers ;;
    wan22_t2v_a14b) checkpoint=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers ;;
  esac
  [[ -f "$checkpoint/model_index.json" ]] || { echo "skip $base: incomplete checkpoint" >&2; continue; }
  ids=()
  for expert in force friction restitution; do
    id=$(sbatch --parsable --dependency="afterok:${preflight}" --job-name="compv1-${base}-${expert}" --partition="$partition" "$study/slurm/train_expert.sbatch" "$base" "$expert")
    ids+=("$id")
    echo "${base}_${expert}=$id"
  done
  printf '%s
' "${base}: ${ids[*]}" > "$study/runs/${base}_expert_job_ids.txt"
done
