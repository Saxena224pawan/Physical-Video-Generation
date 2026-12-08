# V1 A14B rendering and evaluation: corrections and improvements

## Scope

Use the existing A14B expert checkpoints for V1. Render matched held-out cases with the base model, individual experts and composition methods. The existing ZipLoRA pair and its restitution combination are rendered using the previously selected artifacts; they are excluded from denoising and motion scores. Existing experts are not retrained by this workflow.

## Corrections implemented

- **LoRA state:** The renderer explicitly disables adapters for the base and enables the requested adapters for every non-base variant. It checks the high-noise transformer's LoRA layers and rejects empty, negative, non-finite, all-zero or missing adapter selections. This addresses the earlier failure where disabled adapters produced identical videos.
- **Provenance and restart checks:** Rendering records the base-manifest hash, adapter hashes, selected weights, code and package versions, video hash and adapter state. An existing incomplete or mismatched render is rejected. The ZipLoRA restitution variant records the legacy selection-summary hash.
- **Corrected merge selection:** LoRAHub, TIES, DARE-TIES and router selections use a seeded high-noise flow diagnostic with validation data, in a separate `v1_reselection` directory. The renderer and evaluator check selected artifacts and their recorded expert/base provenance. ZipLoRA uses its existing legacy artifacts and is not reselected.
- **Evaluation:** The held-out diagnostic uses fixed VAE and noise seeds, high-noise flow interpolation, and matched test cases. It compares adapter output with the base on a fixed input. It measures high-noise transformer flow MSE; it is not a generated-video physical-quality metric.
- **Render audit:** Each scored render is checked for provenance, full decoding, expected dimensions, frame count, frame rate and exact duplication of the base. Both render-only ZipLoRA variants are audited separately; their findings do not block denoising scoring.
- **Motion score:** TAPNext++ tracks a 4×4 grid of image points. The report gives mean visible adjacent-point speed in percent of the frame diagonal per second and reports coverage. Missing tracks produce a null score rather than a misleading zero. This describes image motion; it is not a reference-based loss or a physical-correctness score.
- **Scheduling:** The A14B checkpoint hash precedes merge selection, followed by a smoke render and evaluation, then the remaining render cases and full evaluation. Motion scoring is separately gated by a tracker smoke test and rendering dependencies.

## Checks completed

- Eleven focused CPU tests passed for adapter safety, checkpoint and selection provenance, the TAPNext++ wrapper and the motion-score calculation.
- A small generated-video audit check decoded all 11 variants and verified that ZipLoRA findings are reported separately.
- The 24 selected validation reference clips and 32 held-out test reference clips exist. Rendering and denoising evaluation select the same 32 test case IDs.
- These checks do **not** substitute for running the full A14B pipeline or TAPNext++ on a GPU. At the time of this document, the checkpoint-hashing and tracker smoke jobs were pending; the dependent pipeline had not completed.

## Remaining improvements and limitations

1. Run and inspect the GPU smoke jobs, including actual adapter effects and ZipLoRA render audit results, before trusting the full outputs. Investigate any identical-to-base videos or dependency failures.
2. Independently validate the existing expert checkpoints and their training objective. The V1 workflow deliberately keeps these weights and does not correct their training.
3. Validate image-motion measurements on independent annotations and establish reference trajectories before calling a tracker-derived number a loss or physical-quality score. Grid points may track the background, and camera motion, occlusion and tracking errors affect the result.
4. Review the rendered videos and decide whether their motion and appearance meet the intended use. The denoising metric and descriptive motion score do not establish physical correctness.
5. The base checkpoint manifest checks file inventory, sizes and timestamps after an initial content hash; its later freshness check assumes checkpoint storage is immutable.
6. The existing ZipLoRA scaffold and its earlier weight selection were not validated by the corrected diagnostic. Its outputs are labelled legacy and are provided only as renders.

Relevant implementation: `render_a14b_comparison.py`, `evaluate_a14b_comparison.py`, `a14b_v1_safety.py`, `run_composition_method.py`, and `a14b_motion_score.py`. Job IDs are recorded in `runs/wan22_t2v_a14b/evaluation_v1_repaired_diagnostic/job_ids.txt`.
