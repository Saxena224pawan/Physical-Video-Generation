#!/usr/bin/env bash
# Submit each base independently; evaluation only runs after all its renders pass.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
r13=$(sbatch --parsable "$study/slurm/render_comparison_v2_13b.sbatch")
e13=$(sbatch --parsable --dependency="afterok:${r13}" "$study/slurm/evaluate_comparison_v2_13b.sbatch")
ra14=$(sbatch --parsable "$study/slurm/render_comparison_v2_a14b.sbatch")
ea14=$(sbatch --parsable --dependency="afterok:${ra14}" "$study/slurm/evaluate_comparison_v2_a14b.sbatch")
mkdir -p "$study/runs/wan22_1_3b/a100_replica/evaluation_v2" "$study/runs/wan22_t2v_a14b/evaluation_v2"
printf 'render=%s\nevaluate=%s\n' "$r13" "$e13" > "$study/runs/wan22_1_3b/a100_replica/evaluation_v2/job_ids.txt"
printf 'render=%s\nevaluate=%s\n' "$ra14" "$ea14" > "$study/runs/wan22_t2v_a14b/evaluation_v2/job_ids.txt"
printf 'wan22_1_3b_render=%s\nwan22_1_3b_evaluate=%s\nwan22_t2v_a14b_render=%s\nwan22_t2v_a14b_evaluate=%s\n' "$r13" "$e13" "$ra14" "$ea14"
