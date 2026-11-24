# Solution Plan for Strengthening the Physics-LoRA Thesis Methodology

## Goal

This document resolves the main methodological issues identified in the current thesis plan for phenomenon-specific LoRA training and composition in text-to-video generation.

The central thesis question remains unchanged:

> Can independently trained LoRA adapters for different physical phenomena acquire distinct behaviors that remain measurable and composable when activated together?

The changes below make the experimental design more reproducible, interpretable, and defensible.

---

# 1. Separate Gravity and Bounce Training Distributions

## Problem

Gravity and Bounce currently draw from the same `ball_drop_v2` scenario. If both adapters see nearly identical trajectories, they may learn the same data distribution rather than different physical skills.

This weakens any later claim about specialization or composition.

## Solution

Create disjoint simulator-run splits before extracting training clips.

No trajectory ID may contribute frames to more than one specialist training split.

Recommended structure:

```text
simulation runs
       |
       +-- gravity-source runs --> pre-contact clips --> D_g
       |
       +-- bounce-source runs --> impact/rebound clips --> D_b
       |
       +-- held-out runs --> evaluator/test set
```

Store the split explicitly:

```text
splits/
    gravity_train.txt
    gravity_val.txt
    bounce_train.txt
    bounce_val.txt
    evaluator_test.txt
```

## Gravity clips

Gravity clips should contain only free-flight motion before the first object-ground contact.

Conceptually:

```text
start ---------------- fall ---------------- stop
                                           contact
                                              X
```

Define:

\[
D_g = \{\text{free-flight segments before first contact}\}
\]

The adapter should primarily learn:

- downward acceleration,
- smooth trajectory curvature,
- increasing downward velocity,
- physically plausible pre-impact motion.

## Bounce clips

Bounce clips should contain:

- a short pre-impact window,
- the contact event,
- the rebound,
- optionally the beginning of the post-bounce descent.

Conceptually:

```text
                contact
                   |
---- short fall -- O ---- rebound ---- apex
```

Define:

\[
D_b = \{\text{pre-impact + impact + post-impact segments}\}
\]

A practical starting allocation is:

- 20-30% pre-impact,
- 70-80% impact and post-impact.

The exact ratio must be fixed before training.

## Balance nuisance variables

The two datasets should have similar distributions of:

- object color,
- object size,
- material appearance,
- camera,
- lighting,
- floor/background,
- starting height.

Otherwise the LoRA may learn visual shortcuts instead of physics.

---

# 2. Separate Evaluator Validation from Generated-Video Evaluation

## Problem

A generated T2V video cannot be compared directly against a particular simulator trajectory because the generated clip can differ in:

- initial position,
- camera pose,
- scale,
- object appearance,
- timing,
- trajectory phase.

Therefore, trajectory RMSE against a paired simulator sample is not a valid primary metric for generated videos.

## Solution

Use two evaluation stages.

---

## Stage A: Validate the evaluator on simulator ground truth

Use synthetic simulator videos for which exact physical state is known.

Available ground truth may include:

- object position,
- velocity,
- acceleration,
- impact time,
- contact position,
- coefficient of restitution,
- camera parameters.

Pipeline:

```text
Simulator ground truth
        |
        v
Rendered video
        |
        v
Tracking / physics evaluator
        |
        v
Estimated physical quantities
        |
        v
Compare against known ground truth
```

Possible validation metrics:

\[
RMSE_{\text{trajectory}}
\]

\[
|t_{\text{impact,pred}} - t_{\text{impact,GT}}|
\]

\[
|e_{\text{pred}} - e_{\text{GT}}|
\]

The purpose of this stage is to answer:

> Can the evaluator recover physical properties from video accurately enough for the thesis experiment?

The evaluator must pass this stage before it is used for the main LoRA comparison.

---

## Stage B: Evaluate generated videos using physical constraints

Do not compare a generated video to a particular simulator trajectory.

Instead evaluate whether its motion satisfies normalized physical constraints.

### Gravity

Normalize vertical position using an observable scale:

\[
\tilde{y}_t =
\frac{y_t-y_{\text{floor}}}
{d_{\text{object}}}
\]

Fit a quadratic model:

\[
\tilde{y}(t)=at^2+bt+c
\]

Possible metrics:

- quadratic-fit residual,
- acceleration sign consistency,
- monotonic downward motion before impact,
- velocity increase before contact,
- excessive jerk,
- trajectory smoothness.

### Bounce

Estimate the contact time \(t_c\).

Fit velocity locally before and after impact:

\[
e_{\text{video}}
=
\frac{|v_{\text{after}}|}
{|v_{\text{before}}|}
\]

Possible metrics:

- rebound occurrence,
- restitution plausibility,
- rebound-height ratio,
- ground penetration,
- upward velocity after impact,
- post-bounce deceleration.

The generated-video evaluator therefore asks:

> Is this generated motion physically plausible?

rather than:

> Does it match one specific simulator sequence?

---

# 3. Freeze Definitions of \(S_g\) and \(S_b\)

## Problem

If normalization, clipping, tracking-failure handling, or aggregation is decided after seeing the results, the physics scores are not reproducible.

## Solution

Define all scoring rules before the main experiment.

---

## Gravity error

Example:

\[
E_g =
w_1E_{\text{trajectory}}
+
w_2E_{\text{acceleration}}
+
w_3E_{\text{direction}}
\]

where all component errors are dimensionless or normalized.

Define:

\[
S_g =
1-\operatorname{clip}
\left(
\frac{E_g}{T_g},
0,
1
\right)
\]

where:

- \(T_g\) is a fixed unacceptable-error threshold,
- \(S_g \in [0,1]\),
- 1 = strong physical behavior,
- 0 = unacceptable behavior.

---

## Bounce error

Example:

\[
E_b =
w_1E_{\text{restitution}}
+
w_2E_{\text{penetration}}
+
w_3E_{\text{rebound}}
\]

Then:

\[
S_b =
1-\operatorname{clip}
\left(
\frac{E_b}{T_b},
0,
1
\right)
\]

with:

\[
S_b \in [0,1]
\]

---

## Threshold selection

Determine \(T_g\) and \(T_b\) using evaluator calibration data.

Do not tune them after observing LoRA results.

Freeze:

- thresholds,
- metric weights,
- clipping rules,
- event-detection rules,
- tracking-failure treatment,
- aggregation order.

---

## Tracking failures

Report both:

### Strict score

Tracking failure receives score 0.

### Conditional score

Score is computed only for videos where tracking succeeded.

Also report:

\[
R_{\text{track}}
=
\frac{N_{\text{success}}}
{N_{\text{total}}}
\]

Example reporting:

```text
Gravity score:          0.78
Conditional score:      0.84
Tracking success rate:  92%
```

This prevents evaluator failure from being confused with physics failure.

---

## Aggregation order

Use:

```text
metric components
      |
      v
per-video physics score
      |
      v
average across seeds for each prompt
      |
      v
average across prompts
      |
      v
final score + bootstrap 95% CI
```

Do not simply pool all generated videos together.

---

# 4. Define the Exact Multi-LoRA Composition Operator

## Problem

The expression

\[
\alpha L_g + \beta L_b
\]

is only conceptual unless the implementation is fixed.

Results depend on whether adapters are:

- activated simultaneously,
- merged,
- fused,
- sequentially applied,
- permanently baked into weights.

## Solution

Use simultaneous runtime activation as the primary composition mechanism.

Conceptually:

\[
M_{\alpha,\beta}
=
M_0
+
\alpha\Delta W_g
+
\beta\Delta W_b
\]

where:

- \(M_0\) = frozen base model,
- \(\Delta W_g\) = gravity LoRA update,
- \(\Delta W_b\) = bounce LoRA update.

Recommended implementation pattern:

```python
pipe.load_lora_weights(
    gravity_path,
    adapter_name="gravity"
)

pipe.load_lora_weights(
    bounce_path,
    adapter_name="bounce"
)

pipe.set_adapters(
    ["gravity", "bounce"],
    adapter_weights=[alpha, beta]
)
```

## Primary rule

For the main experiment:

> Independently trained adapters are activated simultaneously at inference time using explicit adapter weights. They are not permanently fused or sequentially applied.

This should be stated directly in the methodology.

## Record all composition metadata

Record:

- base checkpoint,
- model revision,
- Diffusers version,
- PEFT version,
- Transformers version,
- LoRA rank,
- LoRA alpha,
- target modules,
- dropout,
- adapter names,
- runtime adapter weights,
- random seed,
- scheduler,
- number of inference steps.

---

# 5. Fix the Temporal Protocol at 8 FPS

## Decision

Use **8 FPS as the fixed frame rate for the thesis experiments**.

The existing source clips may contain 98 frames, but the Wan model input/output should use a frame count compatible with the model's temporal constraint:

\[
N = 4k + 1
\]

Therefore use:

\[
\boxed{97\text{ frames at }8\text{ FPS}}
\]

instead of 98 frames as the final Wan clip length.

The resulting duration is:

\[
T = \frac{97-1}{8}
= 12 \text{ s}
\]

So the primary temporal configuration is:

```text
Source / raw clip:
approximately 98 frames

Final Wan-compatible clip:
97 frames @ 8 FPS

Duration:
12.0 seconds
```

## Handling existing 98-frame clips

If a processed source clip already contains exactly 98 frames at 8 FPS, convert it to 97 frames before training or inference.

Preferred options:

1. Drop one boundary frame if the physical event remains fully visible.
2. Re-extract a 97-frame continuous interval from the original source.
3. Do not remove the collision/contact frame.
4. Do not duplicate or irregularly insert frames.

For event-centered bounce clips, preserve:

- pre-impact motion,
- contact,
- rebound,
- post-impact motion.

A practical layout is:

```text
frames 0-30        frames 31-55        frames 56-96
pre-impact    -->     impact      -->      rebound
```

The exact impact frame does not need to be identical across all clips, but the event should remain well inside the temporal window.

---

## Uniform sampling from higher-FPS source videos

If the simulator source is recorded at a higher frame rate, first choose one continuous physical interval and then sample it at 8 FPS.

For target sample times:

\[
t_j = t_0 + \frac{j}{8}
\]

for:

\[
j = 0,\dots,96
\]

For a source video with frame rate \(f_s\), select the nearest source frame:

\[
i_j =
\operatorname{round}
\left(
f_s t_j
\right)
\]

after accounting for the start time of the selected interval.

This gives regularly spaced frames in physical time.

---

## Important rule

"Contiguous clip" means:

> Frames sampled regularly from one continuous physical time interval.

It does **not** mean taking 97 adjacent frames from a 24 FPS source and relabeling them as 8 FPS.

For example:

```text
Wrong:
97 adjacent frames from 24 FPS
then metadata changed to 8 FPS

Correct:
select a continuous 12-second interval
then sample that interval uniformly at 8 FPS
```

---

## Event preservation

For bounce/collision sequences:

1. detect or obtain the ground-truth impact time;
2. select a continuous 12-second interval containing that event;
3. sample uniformly at 8 FPS;
4. ensure the impact remains represented by one of the sampled frames or falls very close to one;
5. if necessary, shift the clip start slightly rather than inserting a special frame.

Do not manually insert an impact frame because this breaks constant temporal spacing.

---

## Why 8 FPS is acceptable

For the planned gravity and bounce experiments, the evaluator primarily needs to recover:

- long-range trajectory shape,
- pre-impact velocity trend,
- impact timing,
- rebound direction,
- rebound height,
- post-impact velocity evolution.

Using 97 frames at 8 FPS provides a 12-second observation window while retaining enough samples for trajectory fitting.

However, fast collision dynamics may occur between sampled frames. Therefore:

- use simulator ground truth to validate how accurately the evaluator estimates impact-related quantities at 8 FPS;
- avoid claiming sub-frame collision dynamics that cannot be observed;
- report evaluator uncertainty for quantities that are sensitive to temporal sampling.

If restitution or short-duration impact behavior cannot be estimated reliably at 8 FPS, use more robust quantities such as:

\[
R_h =
\frac{h_{\text{rebound}}}
{h_{\text{drop}}}
\]

instead of relying only on instantaneous pre/post-impact velocities.

---

## Fixed protocol for the main experiment

Use the following unless Phase 0 reveals a major evaluator failure:

```text
Frame rate:          8 FPS
Frame count:         97
Duration:            12.0 s
Sampling:            uniform in physical time
Clip type:           one continuous interval
Impact handling:     preserve naturally through interval alignment
Temporal padding:    no duplicated frames
Frame insertion:     prohibited
```

This protocol must be identical for:

- Base Wan,
- Gravity LoRA,
- Bounce LoRA,
- Gravity + Bounce composition,
- Joint-LoRA baseline.

---

# 6. Make Camera and Scale Calibration a Hard Gate

## Problem

Raw quantities such as:

- \(g\),
- velocity,
- momentum,
- physical friction coefficients,

are not reliable unless camera geometry and scale are known.

## Solution

Use two evaluator modes.

---

## Mode A: Calibrated physical evaluation

Use SI-unit quantities only when all required information is available:

```text
camera intrinsics known
+
camera pose known
+
floor plane known
+
metric scale known
+
tracking quality passes threshold
        |
        v
SI-unit physical evaluation
```

Then quantities such as:

\[
g \ [m/s^2]
\]

and

\[
v \ [m/s]
\]

can be reported.

---

## Mode B: Uncalibrated generated-video evaluation

Otherwise use dimensionless metrics.

Recommended metrics:

- displacement in object diameters,
- normalized trajectory residual,
- velocity ratios,
- rebound-height ratio,
- restitution estimate,
- penetration depth / object diameter,
- temporal event consistency.

For example:

\[
R_h =
\frac{h_{\text{rebound}}}
{h_{\text{drop}}}
\]

This is safer than reporting an absolute \(g\) value from an unknown camera.

---

## Collision extension

For future collision experiments, do not claim momentum conservation unless:

- object masses are known,
- camera geometry is calibrated,
- scale is known,
- motion is measured in a valid physical coordinate system.

Otherwise use normalized motion-change metrics.

---

# 7. Verify Dataset Licensing Before Publishing Derivatives

## Problem

Converted clips, generated captions, and derived subsets may have different redistribution restrictions than the original dataset.

## Solution

Create:

```text
DATA_LICENSE.md
```

with:

```text
Dataset/source:
Official URL:
Version / commit:
Primary license:
Training permitted?
Modification permitted?
Derivative clips permitted?
Redistribution permitted?
Generated captions redistributable?
Required attribution:
Third-party asset licenses:
Simulator license:
Date checked:
```

Use the authoritative source:

- official repository,
- institutional page,
- primary dataset documentation.

Do not rely only on mirrors.

If the dataset was simulator-generated internally, verify licenses for:

- simulator,
- 3D models,
- textures,
- environments,
- third-party assets.

Until licensing is verified, avoid promising public redistribution of converted clips or annotations.

---

# 8. Reduce the Weeks 9-10 Experiment Scope

## Problem

The current schedule includes:

- composition,
- 25-cell weight sweep,
- evaluation,
- interference analysis,
- joint-LoRA training,

within a short period.

This is risky for a large T2V model.

## Solution

Define a mandatory minimum experiment.

---

## Required conditions

| Condition | Purpose |
|---|---|
| Base Wan | pretrained reference |
| \(L_g\) | gravity specialist |
| \(L_b\) | bounce specialist |
| \(L_g + L_b\) with weights (1,1) | primary composition |
| \(L_{\text{joint}}\) | multi-skill joint baseline |

Use:

- identical evaluation prompts,
- identical random seeds,
- identical inference settings.

---

# 9. Define Interference Metrics

On the same composite-prompt set:

\[
I_g =
S_g(L_g+L_b)-S_g(L_g)
\]

\[
I_b =
S_b(L_g+L_b)-S_b(L_b)
\]

Interpretation:

- \(I \approx 0\): little interference,
- \(I < 0\): composition hurts specialist ability,
- \(I > 0\): composition improves the measured behavior.

Do not compute these scores on different prompt sets.

---

# 10. Define an Overall Composition Score

Use the harmonic mean:

\[
S_{\text{comp}}
=
\frac{2S_gS_b}
{S_g+S_b+\epsilon}
\]

This is preferable to a simple arithmetic average because it penalizes failure on one skill.

Example:

```text
Gravity = 1.0
Bounce  = 0.0
```

Arithmetic mean:

\[
0.5
\]

which may appear moderate.

Harmonic composition score:

\[
\approx 0
\]

which correctly indicates failure to compose both behaviors.

---

# 11. Make the Joint-LoRA Baseline Fair

## Problem

Two rank-\(r\) specialist LoRAs may have roughly twice the adapter parameter capacity of a single rank-\(r\) joint LoRA.

## Solution

Compare against a joint adapter with approximately matched capacity.

Recommended baseline:

\[
L_{\text{joint},2r}
\]

trained using:

\[
D_g \cup D_b
\]

with approximately matched:

- data exposure,
- optimizer steps,
- training compute,
- adapter parameter count.

This enables a stronger research question:

> Given approximately equal adapter capacity, is modular specialization and composition better than learning both phenomena inside one joint adapter?

---

# 12. Make the Weight Sweep Conditional

Do not make the full 5x5 grid mandatory.

## Stage 1: Mandatory

```text
(alpha, beta) = (1.0, 1.0)
```

## Stage 2: Coarse sweep

If runtime allows:

\[
\alpha,\beta \in \{0.5,1.0,1.5\}
\]

This produces:

\[
3 \times 3 = 9
\]

combinations.

## Stage 3: Local refinement

Only refine around promising regions.

Avoid an automatic full:

\[
5 \times 5 = 25
\]

grid unless justified by runtime and scientific value.

---

# 13. Benchmark Runtime Before Finalizing the Sweep

Measure one complete generation configuration first.

Estimate:

\[
T_{\text{experiment}}
=
N_{\text{conditions}}
\times
N_{\text{prompts}}
\times
N_{\text{seeds}}
\times
T_{\text{video}}
\]

Also estimate storage:

\[
Storage =
N_{\text{videos}}
\times
\text{mean video size}
\]

Use these estimates to decide whether the full sweep is feasible.

---

# 14. Revised Experimental Pipeline

The thesis workflow should become:

```text
1. Build disjoint phenomenon-specific datasets
                    |
                    v
2. Validate evaluator on simulator ground truth
                    |
                    v
3. Verify calibration requirements
                    |
                    v
4. Freeze metrics, thresholds, and failure rules
                    |
                    v
5. Train Gravity LoRA
                    |
                    v
6. Train Bounce LoRA
                    |
                    v
7. Verify specialist behavior independently
                    |
                    v
8. Runtime-compose Gravity + Bounce
                    |
                    v
9. Train matched-capacity joint baseline
                    |
                    v
10. Compare:
    - Base
    - Gravity LoRA
    - Bounce LoRA
    - Gravity + Bounce
    - Joint LoRA
                    |
                    v
11. Report:
    - S_g
    - S_b
    - S_comp
    - I_g
    - I_b
    - tracking-success rate
    - confidence intervals
                    |
                    v
12. Optional coarse composition-weight sweep
```

---

# 15. Recommended Priority Order

## Priority 1

Fix the dataset construction.

Implement:

- disjoint trajectory IDs,
- gravity-only pre-contact clips,
- bounce-centered event clips,
- nuisance-variable balancing.

Without this, the specialization claim is weak.

---

## Priority 2

Separate evaluator validation from generated-video evaluation.

Simulator data should validate the measurement system.

Generated videos should be judged using normalized physical constraints rather than paired trajectory RMSE.

---

## Priority 3

Freeze the score definitions.

Before the main experiment, write down:

- \(S_g\),
- \(S_b\),
- \(S_{\text{comp}}\),
- \(I_g\),
- \(I_b\),
- thresholds,
- clipping,
- aggregation,
- tracking-failure handling.

---

## Priority 4

Lock the exact LoRA composition implementation.

Use simultaneous runtime activation as the primary method and record all software/model versions.

---

## Priority 5

Fix temporal sampling at the chosen thesis setting:

```text
97 frames @ 8 FPS
12.0-second duration
uniform sampling in physical time
```

Existing 98-frame clips should be converted to 97 frames without removing the physical event.

---

## Priority 6

Enforce the calibration gate.

Use SI quantities only when calibration is valid.

Otherwise use dimensionless measurements.

---

## Priority 7

Verify licensing.

Complete `DATA_LICENSE.md` before publishing any derivative dataset artifacts.

---

## Priority 8

Reduce the experiment schedule.

Treat:

```text
Base
Gravity
Bounce
Gravity + Bounce
Joint baseline
```

as mandatory.

Treat all larger weight sweeps as optional.

---

# Final Experimental Claim

After these changes, the thesis should avoid claiming that generated videos reproduce specific simulator trajectories.

Instead, the core claim becomes:

> The study evaluates whether independently trained phenomenon-specific LoRA adapters produce measurable specialization in physical behavior, whether those behaviors remain present under simultaneous adapter composition, and how composition compares with a matched-capacity joint multi-phenomenon adapter.

This formulation is experimentally cleaner and easier to defend.
