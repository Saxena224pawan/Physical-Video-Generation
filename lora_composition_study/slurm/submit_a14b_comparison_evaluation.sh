#!/usr/bin/env bash
set -euo pipefail
cd /home/hpc/v123be/v123be36
study=video_physical/lora_composition_study
out="$study/runs/wan22_t2v_a14b/evaluation_v1_repaired_diagnostic"
mkdir -p "$out"
[[ -f "$out/base_checkpoint_manifest.json" ]] || { echo "Missing A14B base checkpoint manifest: $out/base_checkpoint_manifest.json" >&2; exit 1; }
for method in lorahub ties dare_ties router; do
  [[ -f "$study/runs/wan22_t2v_a14b/v1_reselection/$method/method_summary.json" ]] || { echo "Missing corrected selection for $method" >&2; exit 1; }
done
for artifact in "$study/runs/wan22_t2v_a14b/ziplora/fused_pair_force_friction/pytorch_lora_weights.safetensors" "$study/runs/wan22_t2v_a14b/ziplora_plus_restitution/method_summary.json"; do
  [[ -f "$artifact" ]] || { echo "Missing existing ZipLoRA artifact: $artifact" >&2; exit 1; }
done
if [[ -e "$out/job_ids.txt" ]]; then echo "Job record exists at $out/job_ids.txt; inspect existing work before resubmitting." >&2; exit 1; fi
smoke_render=$(sbatch --parsable --array=0 "$study/slurm/render_a14b_comparison.sbatch")
smoke_eval=$(sbatch --parsable --dependency="afterok:${smoke_render}" "$study/slurm/evaluate_a14b_comparison.sbatch" --limit 1)
render=$(sbatch --parsable --dependency="afterok:${smoke_eval}" --array=1-31%1 "$study/slurm/render_a14b_comparison.sbatch")
evaluate=$(sbatch --parsable --dependency="afterok:${render}" "$study/slurm/evaluate_a14b_comparison.sbatch")
printf 'smoke_render=%s\nsmoke_eval=%s\nrender=%s\nevaluate=%s\n' "$smoke_render" "$smoke_eval" "$render" "$evaluate" | tee "$out/job_ids.txt"
