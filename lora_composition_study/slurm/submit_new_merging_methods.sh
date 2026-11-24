#!/usr/bin/env bash
# Submit the three new study tracks. This script only uses preparation/training
# dependencies; no test manifest is supplied to selection or training.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
base=${1:-wan22_1_3b}
case "$base" in
  wan22_1_3b) partition=a40 ;;
  # A14B uses the memory-reduced placement in train_expert_osrm.sbatch and
  # therefore fits the 48-GB A40 profile used by the rest of this study.
  wan22_t2v_a14b) partition=a40 ;;
  *) echo "unknown base: $base" >&2; exit 2 ;;
esac
preflight="$study/data/composition_v1/preflight/train_800_97f.json"
[[ -f "$preflight" ]] || { echo "missing successful training preflight: $preflight" >&2; exit 3; }

# KnOTS-TIES and CAT use the existing independently trained experts and can run
# immediately. They write into separate method roots and never overwrite TIES.
knots=$(sbatch --parsable --partition="$partition" "$study/slurm/method_knots_ties.sbatch" "$base")
knots_dare=$(sbatch --parsable --partition="$partition" "$study/slurm/method_knots_dare_ties.sbatch" "$base")
cat_job=$(sbatch --parsable --partition="$partition" "$study/slurm/method_cat_soup.sbatch" "$base")

# OSRM-style experts are intentionally sequential: every later expert sees only
# frozen completed predecessors. This makes the regularization provenance clear.
force=$(sbatch --parsable --partition="$partition" --job-name="compv1-${base}-osrm-force" "$study/slurm/train_expert_osrm.sbatch" "$base" force)
osrm_root="$study/adapters_osrm/$base"
friction=$(sbatch --parsable --dependency="afterok:${force}" --partition="$partition" --job-name="compv1-${base}-osrm-friction" "$study/slurm/train_expert_osrm.sbatch" "$base" friction "$osrm_root/force")
restitution=$(sbatch --parsable --dependency="afterok:${friction}" --partition="$partition" --job-name="compv1-${base}-osrm-restitution" "$study/slurm/train_expert_osrm.sbatch" "$base" restitution "$osrm_root/force" "$osrm_root/friction")
osrm_merge=$(sbatch --parsable --dependency="afterok:${restitution}" --partition="$partition" "$study/slurm/method_knots_ties.sbatch" "$base" "$osrm_root" osrm_knots_ties)
mkdir -p "$study/runs/$base"
printf 'knots_ties=%s\nknots_dare_ties=%s\ncat_soup=%s\nosrm_force=%s\nosrm_friction=%s\nosrm_restitution=%s\nosrm_knots_ties=%s\n' "$knots" "$knots_dare" "$cat_job" "$force" "$friction" "$restitution" "$osrm_merge" > "$study/runs/$base/new_merging_method_jobs.txt"
cat "$study/runs/$base/new_merging_method_jobs.txt"
