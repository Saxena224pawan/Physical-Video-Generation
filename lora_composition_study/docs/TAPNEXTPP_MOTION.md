# TAPNext++ motion tracking

This workflow uses the official 256-pixel TAPNext++ PyTorch checkpoint and online frame-by-frame wrapper from Google DeepMind's Apache-2.0 TAPNet repository. The local checkout and checkpoint are under `external/`. The integration records the checkpoint hash in every result. It tracks selected **image points**, not semantic objects or their physical properties.

From the workspace root, submit a short video to one GPU (the output directory must be empty or absent):

```bash
sbatch video_physical/lora_composition_study/slurm/tapnextpp_motion.sbatch \
  path/to/video.mp4 --output path/to/new/output_directory --grid 4
```

The default 4×4 grid initializes 16 first-frame points across the video. To choose points instead, supply first-frame pixel coordinates in `(x, y)` order; repeat `--point` for each one:

```bash
sbatch video_physical/lora_composition_study/slurm/tapnextpp_motion.sbatch \
  path/to/video.mp4 --output path/to/new/output_directory \
  --point 100 80 --point 180 120
```

The output contains `overlay.mp4`, `tracks.csv`, `tracks.json`, individual `points/point_000.json` files, and `annotations_template.json`. IDs shown in the overlay correspond to the individual point files. CSV/JSON preserve the model's visibility and the raw predicted position; the point file treats invisible or out-of-frame predictions as missing for compatibility with the manual evaluator.

To assess one point, independently annotate that same physical point across frames using a copy of the template. Then run:

```bash
PYTHON=/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python
$PYTHON -m video_physical.lora_composition_study.motion_tracker_evaluator compare \
  --track path/to/new/output_directory/points/point_000.json \
  --reference path/to/independent_annotations.json \
  --threshold 10 --output path/to/comparison.json
```

See `MOTION_TRACKER_EVALUATOR.md` for the annotation format and metric definitions. Ten pixels is an example tolerance; select and report a suitable threshold. The query points are initialized only in the first frame; grid points may land on background, and the same tracked surface point can move relative to an object's center. Camera motion can affect image-space tracks. Neither coverage nor model output demonstrates physical validity without independent labels and additional evaluation.

For CPU testing use `--device cpu`; this is expected to be slow. The full video is decoded into CPU memory. GPU memory and runtime depend on resolution, number of points, software, and hardware; measure them before large-scale use. Do not mix this model's result with the prior OpenCV tracker or claim validated accuracy until evaluated on independent labels.
