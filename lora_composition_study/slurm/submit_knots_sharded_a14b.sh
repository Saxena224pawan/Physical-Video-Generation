#!/usr/bin/env bash
# Submit both nine-candidate KnOTS arrays, validation-only selectors, and their
# dependent eight-seed generation arrays. No test data is available to tuning.
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
declare -A grid selector render
for method in knots_ties knots_dare_ties; do
  grid[$method]=$(sbatch --parsable "$study/slurm/knots_grid_candidate_a14b.sbatch" "$method")
  selector[$method]=$(sbatch --parsable --dependency="afterok:${grid[$method]}" "$study/slurm/select_knots_grid.sbatch" "$method")
  render[$method]=$(sbatch --parsable --dependency="afterok:${selector[$method]}" "$study/slurm/render_new_method_v4_a14b.sbatch" "$method" evaluation_v4_new_methods)
done
mkdir -p "$study/runs/wan22_t2v_a14b"
printf 'knots_ties_grid=%s\nknots_ties_selector=%s\nknots_ties_render=%s\nknots_dare_ties_grid=%s\nknots_dare_ties_selector=%s\nknots_dare_ties_render=%s\n' \
  "${grid[knots_ties]}" "${selector[knots_ties]}" "${render[knots_ties]}" \
  "${grid[knots_dare_ties]}" "${selector[knots_dare_ties]}" "${render[knots_dare_ties]}" \
  > "$study/runs/wan22_t2v_a14b/knots_sharded_jobs.txt"
cat "$study/runs/wan22_t2v_a14b/knots_sharded_jobs.txt"
