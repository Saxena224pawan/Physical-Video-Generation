# Motion tracker evaluator

This tool runs the existing pool-ball tracker on one video and produces a reviewable trajectory. It is an image-space diagnostic; tracker coverage is not accuracy and none of its values establish physical correctness. Camera motion can affect displacement and speed. Use the original video and overlay for human review.

From the workspace root, using the project's runtime:

```bash
PYTHON=/home/hpc/v123be/v123be36/.conda/envs/sceneweaver_runtime/bin/python
$PYTHON -m video_physical.lora_composition_study.motion_tracker_evaluator analyze \
  path/to/video.mp4 --output path/to/a/new/review_directory
```

The output directory must not already contain the generated files. It contains:

- `overlay.mp4`: predicted location and frame number; a yellow circle is the predicted object and red dot is its center. The green line joins consecutive detections only.
- `track.csv`: one row per decoded frame, with zero-based frame number, time, detection, center and radius in pixels.
- `track.json`: the track, input SHA-256, frame size, FPS and descriptive statistics. `median_adjacent_speed_pixels_per_second` uses adjacent detected frames only; it is not world-space speed.
- `annotations_template.json`: reference structure tied to this exact video hash and resolution. It starts with no human annotations.

To assess accuracy, copy the template and add **independently reviewed** frames to `annotations`. For each frame, supply the ball center in image pixels measured from the top left. Mark `visible: false` only when the reviewer has examined that frame and the ball is not visible; omit frames that have not been reviewed. Do not copy the predicted track as ground truth. For example:

```json
{
  "video_sha256": "copy-from-template",
  "frame_size": [448, 256],
  "annotations": [
    {"frame": 0, "visible": true, "x": 125, "y": 90},
    {"frame": 12, "visible": false}
  ]
}
```

Frame numbers start at zero. Use dense annotations for a small representative set, including collisions, occlusions, camera motion and static table features. A reference with a different video hash or size is rejected; duplicate and out-of-bounds frame numbers or coordinates are rejected.

```bash
$PYTHON -m video_physical.lora_composition_study.motion_tracker_evaluator compare \
  --track path/to/review_directory/track.json \
  --reference path/to/independent_annotations.json \
  --threshold 10 --output path/to/comparison.json
```

The threshold is a center-distance tolerance in pixels, not a physical quantity; choose and document it for the review. The report separates visible detection rate, localized recall (correct location within threshold over all visible annotated frames), false detections on reviewed invisible frames, and localization errors on detected visible frames. Localization error alone excludes missed frames; interpret it together with recall. Only annotated frames count. An empty reference is rejected. No calibration or model ranking is claimed by this tool.

The existing A14B V2 base example is in `runs/wan22_t2v_a14b/motion_tracker_review/example_v2_base` if present. It is a tracker example, not a verified physical-evaluation result. The repaired A14B V1 jobs remain separate; evaluate their outputs only after the render audit passes.
