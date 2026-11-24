#!/usr/bin/env bash
set -euo pipefail
cd /home/hpc/v123be/v123be36

study=video_physical/lora_composition_study
render_job=$(sbatch --parsable "$study/slurm/render_comparison_v3_a14b.sbatch")
eval_job=$(sbatch --parsable --dependency="afterok:${render_job}" "$study/slurm/evaluate_generated_physics_v3_a14b.sbatch")
printf 'render=%s\nevaluation=%s\n' "$render_job" "$eval_job"
