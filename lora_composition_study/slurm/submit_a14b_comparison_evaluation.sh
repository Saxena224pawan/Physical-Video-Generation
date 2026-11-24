#!/usr/bin/env bash
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
render=$(sbatch --parsable "$study/slurm/render_a14b_comparison.sbatch")
evaluate=$(sbatch --parsable --dependency="afterok:${render}" "$study/slurm/evaluate_a14b_comparison.sbatch")
mkdir -p "$study/runs/wan22_t2v_a14b/evaluation_v1"
printf 'render=%s\nevaluate=%s\n' "$render" "$evaluate" > "$study/runs/wan22_t2v_a14b/evaluation_v1/job_ids.txt"
printf 'render=%s\nevaluate=%s\n' "$render" "$evaluate"
