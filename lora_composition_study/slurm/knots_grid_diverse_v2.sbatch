#!/bin/bash
#SBATCH --job-name=diversev2-knots-grid
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=23:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_knots_grid_%A_%a.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_knots_grid_%A_%a.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
method="${1:?method required}"
case "$method" in knots_ties|knots_dare_ties) ;; *) exit 2 ;; esac
bases=(16 32 48)
densities=(0.25 0.5 0.75)
basis=${bases[$((SLURM_ARRAY_TASK_ID / 3))]}
density=${densities[$((SLURM_ARRAY_TASK_ID % 3))]}
root=/home/vault/v123be/v123be36/video_physical/composition_v2_diverse
out="$root/merges/wan22_t2v_a14b/${method}_grid_v2/basis_${basis}_density_${density}"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 4; }
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -u \
  -m video_physical.lora_composition_study.run_composition_method \
  --base-id wan22_t2v_a14b --method "$method" --frames 49 --validation-limit 24 \
  --knots-basis-ranks "$basis" --knots-densities "$density" \
  --adapter-root "$root/adapters/wan22_t2v_a14b" \
  --diverse-validation-manifest video_physical/lora_composition_study/data/composition_v2_diverse/manifests/validation_clips.jsonl \
  --output "$out"
