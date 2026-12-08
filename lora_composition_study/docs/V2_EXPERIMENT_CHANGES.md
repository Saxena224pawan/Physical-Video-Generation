# V2 experiment changes and improvements

This branch records the existing diverse-data V2 experiment code and related scheduler scripts. It does not by itself establish that the trained checkpoints, merge selections or generated videos are valid.

## Improvements implemented

- Prepare diverse scenario records with split and exclusion handling, training-only band thresholds, image-projected directions when available, and 49-frame 12-fps video conversion for source-timing preservation.
- Support expert-specific data views, configurable frame counts, and optional strict low-rank orthogonality checks in the trainer.
- Continue expert training from existing weights with exact tensor-key validation and reproducible scenario-balanced sampling.
- Run diverse validation and merge selection, including sharded KnOTS construction and assembly, with per-run artifact checks.
- Render V2 step-1500 merge variants against a frozen V1-matched prompt and seed suite, with adapter and merge provenance checks.
- Evaluate the matched generated videos using image-space tracker proxies, labelled unvalidated and subject to camera, tracking and annotation limitations.
- Provide scheduler scripts and focused tests for preparation, continuation, orthogonality and sharded merging.

## Limitations and remaining work

- The existing V2 checkpoints and scripts have not been independently validated by this commit; review the training objective, inference adapter state, scheduler and generated videos before interpreting results.
- The current V2 trainer remains subject to the known A14B training-objective concern. This branch records existing work and does not claim that concern is fixed or that checkpoints should be replaced.
- Tracker proxies are not physical correctness scores. Validate them against independent annotations and review generated videos before drawing physics conclusions.
- Dataset paths, checkpoint hashes and cluster settings are environment-specific. Model weights, datasets, generated videos and external model repositories are not included in this commit.
- The larger-dataset strategy document is a historical proposal, not proof that its proposed data allocations or evaluation gates have been completed.
