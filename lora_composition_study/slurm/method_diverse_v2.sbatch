#!/bin/bash
#SBATCH --job-name=diversev2-merge
#SBATCH --partition=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=23:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_merge_%x_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/diverse_merge_%x_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
method="${1:?method required}"
case "$method" in task_arithmetic|lorahub|ties|dare_ties|ziplora|router|knots_ties|knots_dare_ties|cat_soup) ;; *) exit 2 ;; esac
root=/home/vault/v123be/v123be36/video_physical/composition_v2_diverse
output="$root/merges/wan22_t2v_a14b/$method"
[[ ! -e "$output" ]] || { echo "Refusing to overwrite $output" >&2; exit 4; }
exec /home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -m video_physical.lora_composition_study.run_composition_method \
  --base-id wan22_t2v_a14b --method "$method" --frames 49 --validation-limit 24 \
  --adapter-root "$root/adapters/wan22_t2v_a14b" \
  --diverse-validation-manifest video_physical/lora_composition_study/data/composition_v2_diverse/manifests/validation_clips.jsonl \
  --output "$output"
