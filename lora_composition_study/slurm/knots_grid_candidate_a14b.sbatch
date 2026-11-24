#!/usr/bin/env bash
# Nine validation-only KnOTS grid candidates: basis {16,32,48} ×
# density {0.25,0.50,0.75}. Each array task materialises one rank-16 adapter.
# Usage: sbatch knots_grid_candidate_a14b.sbatch <knots_ties|knots_dare_ties> [adapter_root] [output_prefix]
#SBATCH --job-name=compv1-knots-grid
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --array=0-8%9
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_grid_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/knots_grid_%A_%a.err
set -euo pipefail
method=${1:?method required}
adapter_root=${2:-}
output_prefix=${3:-$method}
case "$method" in knots_ties|knots_dare_ties) ;; *) echo "unsupported method: $method" >&2; exit 2;; esac
bases=(16 32 48)
densities=(0.25 0.5 0.75)
basis=${bases[$((SLURM_ARRAY_TASK_ID / 3))]}
density=${densities[$((SLURM_ARRAY_TASK_ID % 3))]}
cd /home/hpc/v123be/v123be36
output="video_physical/lora_composition_study/runs/wan22_t2v_a14b/${output_prefix}_grid/basis_${basis}_density_${density}"
adapter_args=()
if [[ -n "$adapter_root" ]]; then adapter_args=(--adapter-root "$adapter_root"); fi
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u \
  -m video_physical.lora_composition_study.run_composition_method \
  --method "$method" --base-id wan22_t2v_a14b --validation-limit 24 \
  --knots-basis-ranks "$basis" --knots-densities "$density" "${adapter_args[@]}" --output "$output"
