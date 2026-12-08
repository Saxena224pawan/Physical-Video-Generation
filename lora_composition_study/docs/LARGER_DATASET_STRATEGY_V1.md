# Larger, more diverse PhyCo dataset strategy

Status: proposed strategy, 27 November 2026. No dataset has been extracted, no training has been launched, and the sample allocations below are targets subject to inventory and quality checks.

## 1. Objective and hypotheses

Train A14B-compatible force, friction, restitution and gravity LoRAs using a larger and more diverse, consistently curated PhyCo-Sim dataset. Investigate whether wider scene coverage improves individual property control and composition. Keep the existing pool-table benchmark frozen as the historical reference; introduce a separate, versioned multi-scenario benchmark for generalization.

The gravity expert initially means **gravity-driven falling motion**. The local PhyCo-Sim README identifies restitution, not gravitational acceleration, as the varied property in the ball-drop scenarios. Until metadata and trajectories establish otherwise, do not create high/low gravity labels or claim adjustable gravity. To study varying gravitational acceleration, first verify suitable genuine data or obtain/generate an appropriately licensed dataset with known variable gravity and controlled nuisance factors. That would require a separate explicit decision; do not silently substitute a second dataset in only one experiment.

## 2. Available local data and candidate scenarios

Dataset root: `/home/vault/v123be/v123be36/phyco_kubric/`. The local README reports synthetic simulations, 768x432 RGB, approximately 98 frames at 24 fps, and segmentation, depth, object metadata, and animation trajectories; verify each scenario and clip independently.

| Scenario | Intended contribution | Claims that need verification |
|---|---|---|
| `pool_table_force` | Force, friction and restitution in a jointly varying scene; bridge to the old benchmark | Actual support for each condition and independent held-out IDs |
| `friction_slide_flat_v2` | Friction across sliding bricks and camera variants | Object identity, valid friction metadata and sufficient motion |
| `friction_slide_flat_force_v3` | Applied force magnitude and direction | Applied-force annotations and the mapping from world to screen direction |
| `ball_drop_v2` | Gravity-driven falling and collision/restitution in one-ball scenes | Pre-contact falling interval and collision visibility; no assumed gravity variation |
| `ball_drop_v3` | Multiple falling balls and visual/scene diversity | Annotation schema, individual object identity and usable counts |
| `ball_wall_collision` | Restitution and rebound in a different geometry | Visible collision, identity and valid restitution metadata |

`jenga_force` is a candidate additional force/generalization scenario after its object-level annotations and falling/tumbling behavior are checked. `ball_drop_soft_v4` and `cube_deform_soft_v2_noeff` are candidates for a later deformation track; do not infer that restitution and deformation are jointly varied in them. These are synthetic scenario families, not evidence of real-world domain generalization.

The local README declares CC BY-ND 4.0. Confirm the current terms and institutional interpretation for conversion, derivative artifacts, checkpoints and redistribution before sharing; do not assume a license conclusion. Record the data version, terms, source hashes and any relevant permissions.

## 3. Inventory and data validity gate

Before choosing counts, scan archive membership and metadata without modifying source archives. Produce one immutable source index containing scenario/date/UUID, archive path and hash, RGB path, frame timing, valid physics fields, segmentation/object IDs, trajectory availability, camera/appearance identifiers and exclusion reasons. Count usable samples, missing fields, video decode failures and overlapping IDs per scenario. Treat unavailable labels as `NA`, not low/default values.

Check train/validation/test grouping on scene identity and any shared simulator configuration or near-duplicate scene family. Split before calculating numeric band thresholds; compute thresholds and normalization using training data only, and apply them unchanged to development and test. Verify whether rendered trajectories show the claimed initial force, falling, contact, or rebound; audit the correspondence between world direction and screen projection.

## 4. Proposed versioned dataset

Create `composition_v2_diverse` under `video_physical/lora_composition_study/data/`, retaining `composition_v1` unchanged. A feasible **target**, not a verified allocation, is 6,000 distinct source clips: 4,800 training, 600 development and 600 held-out in-distribution test, with roughly 800/100/100 from each of the six core scenarios above. Require adequate numbers in all relevant property/direction bands; if a cell is sparse, report it and revise the allocation instead of oversampling a hidden duplicate. Exclude the existing v1 validation/test IDs and all known earlier held-out benchmark IDs from new training. Audit duplicate and near-duplicate scene groups across scenarios and splits.

Additionally reserve an out-of-distribution test: hold out a scenario or camera/appearance group from expert training as a separate protocol. A true leave-one-scenario-out experiment needs its own expert-training split; it cannot be claimed by merely evaluating on an unseen scene after training on that scenario. Fix its identities before training and report its sample counts after inventory.

Publish per-split counts by scenario, relevant property band, direction, object and camera factors; source IDs and hashes; grouping keys; training-only cutoffs; exclusions; and decoding audit. No claim that the target quotas exist until the archive scan confirms them.

## 5. Important video timing decision

The dataset README describes approximately 98 source frames at 24 fps (~4.1 s). Existing `composition_v1` clips use 97 frames at 12 fps; simply writing the same source frames at 12 fps approximately doubles duration and changes apparent speed and acceleration. Do not call this native real-time motion.

For the new physically timed main experiment, propose **49 frames at 12 fps**, sampled approximately every other source frame, preserving roughly four seconds of motion. Check this frame count against the exact Wan trainer/pipeline requirements and confirm presentation timestamps on actual source clips before locking the protocol. A 49-frame run is not directly comparable to the legacy 97-frame/12-fps benchmark: duration, input length and retiming differ. Keep the old benchmark unchanged and report this difference explicitly. If 97-frame/12-fps training is a fixed requirement, source longer clips or clearly label the retimed convention and its impact; do not pad or fabricate 97 frames and claim real-time equivalence.

## 6. Expert datasets and fair comparisons

Build one global frozen source index and splits. Derive expert-specific views with property-specific captions and only verified labels:

- **Gravity:** eligible falling clips with visible pre-contact motion from rigid drop scenarios; captions describe falling, not invented gravity levels. Balance camera, object count, appearance, initial height and nuisance restitution where supported. Do not label horizontal pool-table rolling as a variable-gravity experiment.
- **Restitution:** verified contact/rebound from rigid drop, wall and pool-table scenes where supported; stratify restitution bands and collision visibility.
- **Friction:** verified sliding/rolling clips from sliding and pool-table scenarios; balance force and nuisance restitution where available.
- **Force:** forced-sliding and pool-table samples with known magnitude and direction; add Jenga only after validation.

Each expert uses the same global dataset version, preprocessing rules and split policy, but a physically relevant eligibility mask may produce different sample counts. Do not imply all experts train on identical samples when they do not. To separate data quantity from diversity, report (i) the legacy baseline, (ii) an equal-count scenario-matched control where feasible, and (iii) the larger diverse condition; hold base, optimizer, rank and training budget fixed or explicitly normalize by unique examples and updates. Use multiple independent training seeds if compute permits. Physical properties and scenario type can remain confounded; a common-support joint-condition subset and matched ablations are essential before attributing gains to a specific expert or fusion method.

Captions should include only verified properties, stable object/scene descriptions and directions; record the caption generator version. Do not invent low/high gravity. Check missing controls and prompt experts only for combinations supported by real labeled scenes.

## 7. Validation and held-out evaluation

Before any larger training run, run Base Wan on a frozen representative v2 prompt set and retain matched prompts, seeds, rendering parameters and outputs. Preserve the old v1 baseline separately. Evaluate independent experts first, then compare composition methods (including a corrected and verified OSRM branch) using the same base family and inputs. Keep candidate selection on development data only, freeze it before held-out evaluation, and use shared seeded VAE latent/noise caches for validation so candidate differences are reproducible. Denoising loss alone is not proof of physical control.

Use the tracker as one diagnostic, with a manually annotated subset to check object identity, initial direction and contact. Add event-specific gravity/falling and multi-object metrics only after validation: frame timing, camera geometry, object identity, occlusion and contact must be handled explicitly. Gravity magnitude cannot be recovered reliably from uncalibrated generated pixels alone. Evaluate the planned Qwen per-property ratings as another diagnostic, calibrating against human labels; allow `cannot judge` when evidence is absent. Report independent blinded human ratings and inter-rater agreement when available. Report per-scenario and per-property results, coverage and failures, common-scorable comparisons, matched differences, and confidence intervals that account for dependent scenes/seeds. Lock primary endpoints and the test protocol in advance.

## 8. Proposed sequence and decision gates

1. Inventory scenarios, annotations and available gravity controls; audit license and disk budget.
2. Decide the timing convention and exact quotas using actual eligibility counts; freeze grouped splits and archive existing held-out exclusions.
3. Prepare a small decode/metadata/caption smoke set and review falling, collision, friction and force labels visually and against annotations.
4. Establish the A14B Base benchmark on the frozen v2 prompts; validate evaluator behavior on a manually annotated subset.
5. After approval and resource planning, train a small matched-data baseline and the larger expert views, saving checkpoints, seeds, metrics, reference fingerprints and exact exposure counts.
6. Validate individual experts first; freeze merge selection and compare compatible composition methods on the same benchmark.
7. Analyze held-out and scenario-generalization results separately; do not treat a failed or unreliable evaluator as evidence for a method improvement.

## 9. Open decisions before implementation

- Confirm whether gravity means learning plausible **falling motion** or controllable **variable gravitational acceleration**; the latter needs verified counterfactual data.
- Confirm whether 49-frame real-time training is acceptable for v2, or whether the 97-frame retimed legacy convention is mandatory.
- After the inventory, agree on the train/validation/test counts, scenario-held-out protocol, resource budget and licenses.

No new jobs are requested by this plan. Existing scheduled work is unaffected.
