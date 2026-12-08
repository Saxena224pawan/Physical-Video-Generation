# A14B V1 repaired diagnostic

The repaired diagnostic is not yet a validated benchmark. It uses existing expert checkpoints trained with a suspect objective; reselecting merges does not retrain those experts. V1 uses the existing experts and renders the existing ZipLoRA pair and its restitution combination. ZipLoRA is render-only and is excluded from denoising scores; physical evaluation is excluded. The ZipLoRA scaffold and its earlier weight selection have not been validated by the repaired diagnostic.

## What changed

- A14B selection and diagnostic evaluation use seeded VAE/noise and flow interpolation within the high-noise transformer's inference range. Other, legacy 1.3B paths are unchanged.
- Reselection goes in `runs/wan22_t2v_a14b/v1_reselection` and refuses to overwrite an existing A14B output. The renderer/evaluator reject legacy selection summaries and check input-expert and fused-adapter hashes.
- Base checkpoint shards and configuration must be hashed once into `evaluation_v1_repaired_diagnostic/base_checkpoint_manifest.json`. New runs check the manifest's paths, sizes and timestamps and record its SHA-256. This freshness check assumes checkpoint storage is immutable; it is not a fresh content rehash each job.
- ZipLoRA renders use the existing fused adapter and existing selected restitution weights; no ZipLoRA retraining or reselection is performed. Sidecars identify their legacy origin.
- Rendering explicitly sets and inspects LoRA state, rejects incomplete/mismatched restarts, and records adapter/video hashes, source hashes and package versions. The audit decodes every frame, flags exact duplicates and checks a fixed-input adapter effect.
- Generated-video tracker metrics are marked unvalidated; world-space direction is not treated as image direction unless explicitly confirmed with `--screen-direction-confirmed`.

## Steps to run

1. Submit `slurm/build_a14b_checkpoint_manifest.sbatch`. The base tree is approximately 236 GB; this hashes its model files and may take substantial I/O. It refuses to overwrite an existing manifest.
2. Submit `a14b_lorahub.sbatch`, `a14b_ties.sbatch`, `a14b_dare_ties.sbatch`, and `a14b_router.sbatch`. Their output destinations are new `v1_reselection` subdirectories.
3. Run `slurm/submit_a14b_comparison_evaluation.sh`. It requires the manifest and all four new selection summaries, then queues one render and evaluation before the other 31 cases. A failed dependency may require manual cancellation or investigation.

Checkpoint hashing job `5157004` is pending. The earlier queued render/evaluation jobs were canceled when the code changed; their IDs are preserved as `cancelled_job_ids.txt`. Original V1 artifacts are not overwritten. CPU unit tests pass; no repaired full-model GPU run or independent human calibration has yet completed.

## TAPNext++ image-motion score

The scheduled motion jobs write one JSON file per case under `motion_scores/`, containing scores for the nine diagnostic methods. The score is mean speed across visible adjacent tracked grid-point pairs, expressed as percent of frame diagonal per second; coverage is reported separately, and a lack of visible pairs produces null rather than zero. It describes image motion, not quality, physical accuracy, or a loss against reference trajectories. Camera movement, background points, occlusion and tracking errors can affect it. Higher is not necessarily better. ZipLoRA remains render-only. The first motion case waits for the separate TAPNext++ smoke job; other cases wait for that case and the render array. Tracker GPU execution and resulting scores have not yet been validated.
