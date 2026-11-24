#!/bin/bash -l
#SBATCH --job-name=wan-physics-pipeline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_physics_%j.out
#SBATCH --error=/home/hpc/v123be/v123be36/video_physical/slurm_logs/wan_physics_%j.err

set -euo pipefail

PROJECT_ROOT="/home/hpc/v123be/v123be36"
PIPELINE_ROOT="${PROJECT_ROOT}/video_physical"
ENV_PATH="${ENV_PATH:-${PROJECT_ROOT}/.conda/envs/sceneweaver_runtime}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_PATH}/bin/python}"
MODEL_DIR="${MODEL_DIR:-/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers}"
RUN_DIR="${RUN_DIR:-${PIPELINE_ROOT}/results/slurm_runs/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}}"
EXISTING_VIDEO="${EXISTING_VIDEO:-}"
ACTION="${ACTION:-bounce}"
PROMPT="${PROMPT:-}"
SEED="${SEED:-11}"
NUM_FRAMES="${NUM_FRAMES:-81}"
FPS="${FPS:-8}"
INFERENCE_STEPS="${INFERENCE_STEPS:-20}"
DETECTOR="${DETECTOR:-yolo}"
DETECTOR_MODEL="${DETECTOR_MODEL:-yolo11n-seg.pt}"
DETECTOR_CONFIDENCE="${DETECTOR_CONFIDENCE:-0.25}"
DETECTOR_DEVICE="${DETECTOR_DEVICE:-0}"
TARGET_CLASSES="${TARGET_CLASSES:-sports ball}"

if [[ -z "${PROMPT}" ]]; then
    case "${ACTION}" in
        gravity)
            PROMPT="A single small red rubber ball falls vertically under gravity through a plain indoor room. The ball keeps one shape and size while moving downward. The camera follows smoothly with a gentle side view. No cuts, no extra objects, no people, no teleportation."
            ;;
        bounce)
            PROMPT="A single small red rubber ball falls onto a rigid floor, makes one clear impact, and rebounds upward. The ball keeps one shape and size. A smooth side-view camera follows the action naturally. No cuts, no people, no extra objects, no teleportation."
            ;;
        collision)
            PROMPT="Two small red rubber balls move toward each other on a flat floor, collide once, and separate in opposite directions. Both balls keep their shape and size. A smooth side-view camera follows the action naturally. No cuts, no people, no extra objects, no teleportation."
            TARGET_CLASSES="${TARGET_CLASSES:-sports ball}"
            ;;
        friction)
            PROMPT="A single small red rubber ball rolls and slides across a rough horizontal floor, slows continuously from friction, and comes to rest. The ball keeps one shape and size. A smooth side-view camera follows the action naturally. No cuts, no people, no extra objects, no teleportation."
            TARGET_CLASSES="${TARGET_CLASSES:-sports ball}"
            ;;
        *)
            echo "Unsupported ACTION: ${ACTION}. Choose gravity, bounce, collision, or friction." >&2
            exit 1
            ;;
    esac
fi

mkdir -p "${RUN_DIR}" "${PIPELINE_ROOT}/slurm_logs"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Project root: ${PROJECT_ROOT}"
echo "Python: ${PYTHON_BIN}"
echo "Model directory: ${MODEL_DIR}"
echo "Run directory: ${RUN_DIR}"
echo "Action: ${ACTION}"
echo "Prompt: ${PROMPT}"
echo "Detector: ${DETECTOR} (${DETECTOR_MODEL})"
echo "Target classes: ${TARGET_CLASSES}"
echo "Camera constraint: locked tripod, fixed side view, no zoom/pan/tilt"
echo "Generation: ${NUM_FRAMES} frames at ${FPS} FPS, ${INFERENCE_STEPS} inference steps"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
    exit 1
fi
if [[ ! -d "${MODEL_DIR}" ]]; then
    echo "Wan model directory not found: ${MODEL_DIR}" >&2
    exit 1
fi

if [[ -n "${EXISTING_VIDEO}" ]]; then
    if [[ ! -f "${EXISTING_VIDEO}" ]]; then
        echo "Existing video not found: ${EXISTING_VIDEO}" >&2
        exit 1
    fi
    echo "Analyzing existing video: ${EXISTING_VIDEO}"
    "${PYTHON_BIN}" -m video_physical.video_pipeline \
        --video "${EXISTING_VIDEO}" \
        --action "${ACTION}" \
        --output-dir "${RUN_DIR}" \
        --detector "${DETECTOR}" \
        --detector-model "${DETECTOR_MODEL}" \
        --detector-confidence "${DETECTOR_CONFIDENCE}" \
        --detector-device "${DETECTOR_DEVICE}" \
        --target-classes "${TARGET_CLASSES}"
else
    "${PYTHON_BIN}" - <<'PY'
import torch

print("cuda_available=", torch.cuda.is_available())
print("cuda_device_count=", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for Wan video generation.")
print("cuda_device_name=", torch.cuda.get_device_name(0))
PY

    echo "Generating Wan video and running stages 1-6"
    "${PYTHON_BIN}" -m video_physical.video_pipeline \
        --generate \
        --action "${ACTION}" \
        --model-dir "${MODEL_DIR}" \
        --prompt "${PROMPT}" \
        --seed "${SEED}" \
        --num-frames "${NUM_FRAMES}" \
        --fps "${FPS}" \
        --inference-steps "${INFERENCE_STEPS}" \
        --output-dir "${RUN_DIR}" \
        --detector "${DETECTOR}" \
        --detector-model "${DETECTOR_MODEL}" \
        --detector-confidence "${DETECTOR_CONFIDENCE}" \
        --detector-device "${DETECTOR_DEVICE}" \
        --target-classes "${TARGET_CLASSES}"
fi

echo "Pipeline result: ${RUN_DIR}/pipeline_results.json"
test -s "${RUN_DIR}/pipeline_results.json"
echo "Wan physics pipeline completed successfully."