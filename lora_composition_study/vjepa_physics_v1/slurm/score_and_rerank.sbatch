#!/usr/bin/env bash
#SBATCH --job-name=vjepa-phyco-score
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_score_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/lora_composition_study/logs/vjepa_score_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
root=video_physical/lora_composition_study/vjepa_physics_v1
cache=/home/vault/v123be/v123be36/video_physical/vjepa_physics_v1/latent_cache
python=/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python
"$python" -m video_physical.lora_composition_study.vjepa_physics_v1.score_worldmodel --mode real \
  --checkpoint "$root/checkpoints/action_predictor/best.pt" --manifest "$root/manifests/test.jsonl" \
  --train-manifest "$root/manifests/train.jsonl" --cache-index "$cache/test/epoch_0000/shard_0000/index.jsonl"
if "$python" -m video_physical.lora_composition_study.vjepa_physics_v1.calibration_gate "$root/scores/real_calibration_report.json"; then
  "$python" -m video_physical.lora_composition_study.vjepa_physics_v1.score_worldmodel --mode generated \
    --checkpoint "$root/checkpoints/action_predictor/best.pt" --manifest "$root/manifests/test.jsonl" \
    --train-manifest "$root/manifests/train.jsonl" --calibration "$root/scores/real_calibration_report.json" \
    --renders video_physical/lora_composition_study/runs/wan22_t2v_a14b/evaluation_v3_multiseed/renders
  "$python" -m video_physical.lora_composition_study.vjepa_physics_v1.rerank_candidates \
    --scores "$root/scores/generated_scores.jsonl" \
    --tracker-per-video video_physical/lora_composition_study/runs/wan22_t2v_a14b/evaluation_v3_multiseed/generated_physics/per_video.jsonl \
    --output "$root/reranking"
else
  echo "Calibration gate failed: preserving real-video results and skipping generated scoring/reranking." >&2
fi
"$python" -m video_physical.lora_composition_study.vjepa_physics_v1.report_worldmodel_experiment
