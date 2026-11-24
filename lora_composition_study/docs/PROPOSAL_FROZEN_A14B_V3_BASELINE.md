# Proposal: Frozen A14B Physics-Control Baseline

## Decision

Use the completed `evaluation_v3_multiseed` A14B suite as the thesis baseline for every subsequent physics-control experiment. This is a render-and-tracker baseline, not a claim that any adapter is physically correct.

The V-JEPA 2 PhyCo predictor is **not** used for reranking or as a benchmark metric in this baseline: its held-out real-video calibration gate failed, so it did not establish condition sensitivity beyond chance.

## Frozen benchmark contract

| Item | Fixed value |
| --- | --- |
| Base model | Wan 2.2 T2V-A14B |
| Evaluation ID | `evaluation_v3_multiseed` |
| Prompt/control cells | 32: low/high force × low/high friction × low/high restitution × four directions |
| Shared random seeds | 8 (`seed_00`–`seed_07`) |
| Render tasks | 256 (= 32 cells × 8 seeds) |
| Methods per task | 11 |
| Render inventory | 2,816 MP4s (= 256 × 11) |
| Video contract | 97 frames, 12 fps, 448×256, 20 inference steps, CFG 5.0 |
| Independent outcome | Frozen generated-video Hough/motion tracker report |

The canonical files are:

- `runs/wan22_t2v_a14b/evaluation_v3_multiseed/renders/`
- `runs/wan22_t2v_a14b/evaluation_v3_multiseed/generated_physics/per_video.jsonl`
- `runs/wan22_t2v_a14b/evaluation_v3_multiseed/generated_physics/report.json`

Do not overwrite these files. A new method must write to a new evaluation directory and retain the same cell manifest, prompts, seeds, render settings, tracker version, and comparison code.

## Baseline methods

1. Base Wan, no adapter
2. Force, friction, and restitution individual experts
3. Task arithmetic
4. LoRAHub
5. TIES
6. DARE+TIES
7. ZipLoRA force+friction
8. ZipLoRA force+friction+restitution
9. Physics router

## Completed baseline observations

The table is descriptive only. `Coverage` is mean track coverage; `Direction` is the tracker’s requested-direction compliance rate among scorable videos. The three property columns are continuous soft-adherence scores; `0.50` is neutral.

| Method | Scorable / 256 | Coverage | Direction | Force | Friction | Restitution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Wan | 237 | 0.938 | 0.353 | 0.506 | 0.461 | 0.499 |
| Force expert | 250 | 0.983 | 0.324 | 0.471 | 0.497 | 0.439 |
| Friction expert | 250 | 0.984 | 0.293 | 0.530 | 0.478 | 0.488 |
| Restitution expert | 256 | 0.998 | 0.320 | 0.476 | 0.518 | 0.508 |
| Task arithmetic | 163 | 0.740 | 0.399 | 0.454 | 0.520 | 0.564 |
| LoRAHub | 250 | 0.983 | 0.320 | 0.471 | 0.500 | 0.438 |
| TIES | 252 | 0.986 | 0.378 | 0.523 | 0.504 | 0.515 |
| DARE+TIES | 232 | 0.941 | 0.378 | 0.476 | 0.513 | 0.496 |
| ZipLoRA F+Mu | 253 | 0.989 | 0.384 | 0.514 | 0.497 | 0.500 |
| ZipLoRA F+Mu+E | 252 | 0.988 | 0.367 | 0.467 | 0.496 | 0.521 |
| Physics router | 186 | 0.815 | 0.324 | 0.489 | 0.459 | 0.517 |

These results do **not** identify a universal winner. Several bootstrap intervals overlap the neutral value and methods trade controllability against trackability. This is precisely why subsequent claims must use matched seed-level paired comparisons, confidence intervals, and the same tracker coverage requirement.

## Proposed next experiment

### Question

Can a revised physics-control method improve a preregistered tracker outcome over Base Wan and the strongest relevant existing composition baselines, without lowering track coverage?

### Candidate interventions

- A revised LoRA-composition method, trained independently from the frozen v3 assets.
- A corrected V-JEPA-based evaluator only after it passes real-PhyCo calibration; it must not select videos or tune weights before that gate passes.
- A new expert or router trained only from `worldmodel_v1/train`; development controls are used for tuning and the 384 frozen test IDs stay held out.

### Evaluation protocol

1. Render the candidate on the same 32 cells and eight shared seeds: 256 new MP4s.
2. Preserve Base Wan’s existing 256 MP4s as the common-random-number comparator; do not regenerate them.
3. Run the unchanged tracker and save a separate `per_video.jsonl` and `report.json`.
4. Compute seed/cell-matched bootstrap confidence intervals versus Base Wan and the relevant fusion baseline.
5. Report direction compliance, force/friction/restitution contrast rates and soft-adherence, track coverage, and scorable-video count.

### Decision rules

- A physics-control improvement requires a paired 95% confidence interval above zero on its preregistered primary outcome versus Base Wan.
- It must not reduce mean track coverage by more than 0.02 unless the coverage trade-off is explicitly the experimental objective.
- A method may not be called a general physics improvement from a single property result; report all properties and method failures.
- Human preference study and native-video packets remain the final validation layer; tracker metrics are automatic diagnostics, not ground truth.

## V-JEPA follow-up boundary

The first V-JEPA run trained successfully but failed the real-video calibration gate. Its generated-video score and reranking results are therefore absent by design. The correct next V-JEPA study is a calibration-repair ablation (temporal control alignment, control-conditioning design, and no-control predictor), evaluated first on the frozen 384 real PhyCo test clips. It becomes eligible to augment this baseline only after its paired calibration lower bounds exceed zero and 50% respectively.

