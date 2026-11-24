#!/usr/bin/env bash
#SBATCH --job-name=download-wan22-t2v-a14b
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/download_wan22_t2v_a14b_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/download_wan22_t2v_a14b_%j.err
set -euo pipefail
cd /home/hpc/v123be/v123be36
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=600
export HF_HUB_ETAG_TIMEOUT=600
/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='Wan-AI/Wan2.2-T2V-A14B-Diffusers', local_dir='/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers', max_workers=1))"
