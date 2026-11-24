#!/usr/bin/env bash
# Retrain all A14B experts and launch composition only from validated artifacts.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
base=wan22_t2v_a14b
checkpoint=/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers
[[ -f "$checkpoint/model_index.json" ]] || { echo "Incomplete A14B checkpoint" >&2; exit 2; }
report="$study/data/composition_v1/preflight/train_800_97f.json"
[[ -f "$report" ]] || { echo "Missing successful preflight report: $report" >&2; exit 3; }
mkdir -p "$study/logs" "$study/runs/$base"

ids=()
for expert in force friction restitution; do
  id=$(sbatch --parsable --partition=a40 --job-name="compv1-${base}-${expert}-v3" "$study/slurm/train_expert.sbatch" "$base" "$expert")
  ids+=("$id")
  echo "${expert}=$id"
done
all=$(IFS=:; echo "${ids[*]}")
dep="afterok:${all}"
lorahub=$(sbatch --parsable --dependency="$dep" "$study/slurm/a14b_lorahub.sbatch")
ties=$(sbatch --parsable --dependency="$dep" "$study/slurm/a14b_ties.sbatch")
dare=$(sbatch --parsable --dependency="$dep" "$study/slurm/a14b_dare_ties.sbatch")
zip=$(sbatch --parsable --dependency="$dep" "$study/slurm/a14b_ziplora.sbatch")
router=$(sbatch --parsable --dependency="$dep" "$study/slurm/a14b_router.sbatch")
zip_rest=$(sbatch --parsable --dependency="afterok:${zip}" "$study/slurm/a14b_ziplora_plus_restitution.sbatch")
printf 'force=%s\nfriction=%s\nrestitution=%s\nlorahub=%s\nties=%s\ndare_ties=%s\nziplora=%s\nrouter=%s\nziplora_plus_restitution=%s\n' \
  "${ids[0]}" "${ids[1]}" "${ids[2]}" "$lorahub" "$ties" "$dare" "$zip" "$router" "$zip_rest" \
  > "$study/runs/$base/resubmit_v3_job_ids.txt"
