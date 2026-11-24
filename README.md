# Physics video LoRA experiments

Code and documented experiments for training physical-property LoRAs and
comparing composition methods for Wan video generation using PhyCo simulation
data. A separate V-JEPA experiment studies a learned physics evaluator.

## Start with the experiment guide

- [Plain-language flowcharts and experiment details](lora_composition_study/docs/experiment_walkthrough_2026_11_16/experiments_explained.pdf)
- [Detailed technical report](lora_composition_study/docs/paper_lora_composition_2026_11_16/phyco_lora_composition_report.pdf)
- [Editable guide source](lora_composition_study/docs/experiment_walkthrough_2026_11_16/main.tex)

These reports describe the evidence snapshot from **16 November 2026**. They
include local experiment paths and distinguish completed jobs from validated
scientific results. In particular, the documented OSRM-labelled run had an
inactive regularizer, and the V-JEPA evaluator failed its real-video calibration
gate. The small-model directory alias `wan22_1_3b` resolves to a Wan 2.1 1.3B
checkpoint in the documented environment.

## Project layout

- `wan_lora_train.py`: LoRA training entrypoint.
- `phyco_*.py`: source-data preparation and evaluation utilities.
- `lora_composition_study/methods/`: arithmetic, selection, fusion and routing.
- `lora_composition_study/slurm/`: cluster submission scripts.
- `lora_composition_study/vjepa_physics_v1/`: separate learned-evaluator experiment.
- `lora_composition_study/docs/`: reports, flowcharts and compact evidence snapshots.
- `tests/` and `lora_composition_study/tests/`: existing checks.

## Running the modules

Existing imports expect the package directory to be named `video_physical`.
Clone this repository into that directory name, then run modules from its parent:

```bash
# Start in the workspace where you want the package directory to live.
git clone <YOUR_GITHUB_REPOSITORY_URL> video_physical
python -m video_physical.wan_lora_train --help
```

If you are already inside this repository, use `cd ..` before the Python module
command. On the original HPC installation the existing interpreter is
`/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python`.
Training and rendering require the appropriate datasets, downloaded models,
Python dependencies and GPU resources. Existing scripts contain HPC-specific
absolute paths; review these before running on another machine. This repository
does not provide a verified installation lockfile for every historical run.

## What is included in Git

Source code, Slurm scripts, configuration/documentation, named report PDFs,
figures, and compact report evidence snapshots are included. The `.gitignore`
excludes source datasets, generated video suites, model checkpoints, adapter
weights, environments, service databases and runtime logs. These remain on the
original HPC filesystem; ignoring them does not delete them.

This repository is a code-and-report release, not a backup of all experiment
artifacts. Paths in the reports identify where those artifacts were stored.
No licence for the project's own code is selected here; source datasets and
pretrained checkpoints retain their respective upstream licence terms.
