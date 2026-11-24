# Thesis Implementation Plan
## Composing Physical Behaviors in Wan with Phenomenon-Specific LoRA Adapters

**Working research question**

> Can independently trained LoRA adapters teach an open Wan video-generation model distinct physical phenomena, and can those adapters be composed so that multiple learned physical behaviors appear together without destructive interference?

---

## 1. Model Choice

### Primary model

Use the latest official openly available general-purpose Wan text-to-video checkpoint that is practical for the project:

- **Model family:** Wan 2.2
- **Primary checkpoint:** `Wan-AI/Wan2.2-T2V-A14B`
- **Task:** Text-to-video
- **License:** Apache-2.0
- **Architecture:** Mixture-of-Experts video diffusion model
- **Official repository:** https://github.com/Wan-Video/Wan2.2
- **Official checkpoint:** https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B

The experimental design should remain **model-version independent**. If a newer official open Wan checkpoint is released before training begins, replace the base checkpoint only after verifying:

1. weights are openly downloadable;
2. LoRA fine-tuning is supported or can be implemented;
3. multiple LoRAs can be loaded simultaneously;
4. the model supports text-to-video generation;
5. training fits the available compute budget.

### Compute fallback

The first task is a **LoRA feasibility test** on the selected Wan model.

If `Wan2.2-T2V-A14B` cannot be trained reliably with available GPU memory, use a smaller official open Wan 2.2 checkpoint where possible while keeping the experimental protocol unchanged.

The scientific contribution is the **phenomenon-specific adaptation + composition + quantitative physics evaluation**, not the parameter count of the base model.

---

# 2. Main Hypothesis

Train independent adapters from the same frozen base model:

\[
L_{\text{gravity}}
\]

\[
L_{\text{bounce}}
\]

\[
L_{\text{collision}}
\]

\[
L_{\text{friction}}
\]

Then test compositions such as:

\[
L_{\text{gravity}} + L_{\text{bounce}}
\]

and

\[
L_{\text{gravity}} + L_{\text{collision}}
\]

The primary hypothesis is:

> Independently trained phenomenon-specific LoRA adapters can improve individual physical behaviors and can be composed while retaining the physical behavior learned by each adapter.

---

# 3. Scope Strategy

Do **not** begin with four physical phenomena.

Start with the minimum complete experiment:

1. Gravity LoRA
2. Bounce LoRA
3. Gravity + Bounce composition
4. Joint Gravity+Bounce LoRA baseline

Only after this pipeline works end-to-end, extend to:

5. Collision LoRA
6. Friction LoRA
7. Additional pairwise compositions
8. Three-adapter composition if time permits

This keeps the thesis feasible even if the larger extension is not completed.

---

# 4. Repository Structure

Recommended project structure:

```text
physics-lora-wan/
│
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml
│   ├── gravity.yaml
│   ├── bounce.yaml
│   ├── collision.yaml
│   └── friction.yaml
│
├── data/
│   ├── gravity/
│   ├── bounce/
│   ├── collision/
│   ├── friction/
│   └── composition/
│
├── simulator/
│   ├── generate_gravity.py
│   ├── generate_bounce.py
│   ├── generate_collision.py
│   └── generate_friction.py
│
├── training/
│   ├── train_lora.py
│   ├── validate.py
│   └── utils.py
│
├── inference/
│   ├── generate_baseline.py
│   ├── generate_single_lora.py
│   └── generate_composed_loras.py
│
├── evaluation/
│   ├── tracking.py
│   ├── trajectory.py
│   ├── gravity_metrics.py
│   ├── bounce_metrics.py
│   ├── collision_metrics.py
│   ├── friction_metrics.py
│   ├── composition_metrics.py
│   └── statistics.py
│
├── adapters/
│   ├── gravity/
│   ├── bounce/
│   ├── collision/
│   ├── friction/
│   └── joint/
│
├── results/
│   ├── videos/
│   ├── trajectories/
│   ├── metrics/
│   ├── figures/
│   └── tables/
│
└── notebooks/
    ├── 01_baseline_analysis.ipynb
    ├── 02_gravity_analysis.ipynb
    ├── 03_bounce_analysis.ipynb
    └── 04_composition_analysis.ipynb
```

---

# 5. Phase 0 — Reproduce the Base Model

Before fine-tuning anything:

## Tasks

- [ ] Clone/install the official Wan 2.2 code.
- [ ] Download the selected checkpoint.
- [ ] Generate several baseline videos.
- [ ] Record exact inference configuration.
- [ ] Confirm deterministic seeds work as expected.
- [ ] Measure generation runtime and peak VRAM.
- [ ] Verify that LoRA-compatible modules can be identified.
- [ ] Test loading one dummy LoRA.
- [ ] Test loading two LoRAs simultaneously.

## Baseline prompts

Use simple scenes first:

```text
A red ball is released above a flat floor and falls vertically.
```

```text
A rubber ball falls onto a rigid floor and bounces.
```

```text
A blue block slides horizontally across a rough flat surface.
```

```text
Two balls move toward each other and collide.
```

## Deliverable

`results/baseline_report.md`

Record:

- checkpoint;
- commit/version;
- resolution;
- number of frames;
- FPS;
- inference steps;
- guidance settings;
- random seed;
- runtime;
- GPU memory;
- sample outputs.

---

# 6. Phase 1 — Build Controlled Physics Data

Prefer **controlled synthetic data** for the core quantitative experiments.

Possible simulators:

- Blender + Bullet
- PyBullet
- NVIDIA Isaac Sim

The simulator must provide both:

1. rendered video;
2. exact physical state.

For every frame save:

```text
time
position x, y, z
velocity vx, vy, vz
object dimensions
mass
collision state
```

Also save phenomenon parameters such as:

```text
gravity
coefficient of restitution
coefficient of friction
initial position
initial velocity
object mass
```

Recommended sample format:

```text
sample_000001/
├── video.mp4
├── metadata.json
├── trajectory.csv
└── prompt.txt
```

---

# 7. Dataset Design

## 7.1 Gravity Dataset

Vary:

- object type;
- object color;
- object size;
- starting height;
- initial vertical velocity;
- background;
- camera viewpoint;
- surface appearance;
- lighting.

Keep the physical phenomenon simple:

\[
y(t)=y_0+v_0t+\frac{1}{2}gt^2
\]

Initial target:

- **500–1,500 training videos**
- **100+ validation/test videos**

Do not overproduce data until a small pilot confirms LoRA learning.

---

## 7.2 Bounce Dataset

Vary:

- starting height;
- object appearance;
- coefficient of restitution;
- surface;
- camera;
- lighting;
- object size.

Physics quantity:

\[
e=\frac{|v_{\text{after}}|}{|v_{\text{before}}|}
\]

Also use:

\[
e \approx \sqrt{\frac{h_{n+1}}{h_n}}
\]

for successive bounce heights.

---

## 7.3 Collision Dataset

Add only after Gravity+Bounce succeeds.

Vary:

- mass ratio;
- initial velocities;
- object sizes;
- collision directions;
- object appearances.

Measure momentum behavior:

\[
p=m_1v_1+m_2v_2
\]

---

## 7.4 Friction Dataset

Vary:

- initial velocity;
- coefficient of friction;
- object mass;
- surface type;
- object appearance.

Expected approximate deceleration:

\[
a=-\mu g
\]

---

# 8. Prevent Dataset Shortcut Learning

The model should not learn:

> red ball = gravity

or

> tennis ball = bounce.

Therefore randomize nuisance variables independently of the physical law.

For example:

```text
TRAIN
red sphere
blue sphere
yellow cube
metal floor
wood floor

HELD-OUT TEST
green sphere
orange cube
concrete floor
new camera height
new initial velocity range
```

Create a specific **out-of-distribution test split**.

The thesis should distinguish:

1. in-distribution performance;
2. unseen visual combinations;
3. unseen physical parameter combinations.

---

# 9. Phase 2 — Build Evaluation Before Fine-Tuning

Do this **before LoRA training**.

The evaluation pipeline should be able to score baseline Wan generations first.

Pipeline:

```text
Generated video
      ↓
Frame extraction
      ↓
Object segmentation/detection
      ↓
Object tracking
      ↓
Trajectory x(t), y(t)
      ↓
Physical-model fitting
      ↓
Quantitative metrics
```

Possible tools:

- OpenCV
- SAM/SAM2
- CoTracker
- YOLO
- SciPy
- NumPy

For controlled synthetic scenes, prefer a simple robust tracker when possible.

Example:

- fixed object color;
- known background;
- centroid extraction from mask.

This reduces evaluation noise.

---

# 10. Gravity Evaluation

Track vertical position:

\[
y_0,y_1,\ldots,y_T
\]

Fit:

\[
y(t)=at^2+bt+c
\]

Then:

\[
\hat g=2a
\]

## Metric G1 — Acceleration Error

\[
E_g=
\frac{|\hat g-g_{\text{target}}|}
{|g_{\text{target}}|+\epsilon}
\]

Lower is better.

---

## Metric G2 — Trajectory RMSE

\[
RMSE=
\sqrt{
\frac{1}{T}
\sum_t
(y_t-y_t^{GT})^2
}
\]

Normalize by scene height:

\[
NRMSE=\frac{RMSE}{H}
\]

---

## Metric G3 — Ballistic Fit

Report:

\[
R^2
\]

between observed trajectory and the best quadratic trajectory.

Higher is better.

---

# 11. Bounce Evaluation

Detect impact frame.

Estimate velocity immediately before and after impact.

## Metric B1 — Restitution Error

\[
\hat e=
\frac{|v_{\text{after}}|}
{|v_{\text{before}}|}
\]

\[
E_e=
|\hat e-e_{\text{target}}|
\]

---

## Metric B2 — Bounce Height Error

For consecutive peaks:

\[
e_h=
\sqrt{\frac{h_{n+1}}{h_n}}
\]

Compare against target restitution.

---

## Metric B3 — Contact Consistency

Measure:

- floor penetration;
- disappearing object;
- object teleportation;
- incorrect contact frame;
- no rebound after impact.

Possible quantitative variables:

```text
penetration depth
penetration duration
contact-frame error
number of discontinuities
```

---

# 12. Collision Evaluation

## Metric C1 — Momentum Conservation Error

\[
E_p=
\frac{
\left|
(m_1v_1+m_2v_2)-
(m_1v'_1+m_2v'_2)
\right|
}{
|m_1v_1|+|m_2v_2|+\epsilon
}
\]

---

## Metric C2 — Collision Response Error

Compare generated post-collision velocity with simulator ground truth.

\[
E_v=
\frac{1}{N}
\sum_i
\|v_i^{gen}-v_i^{GT}\|
\]

---

## Metric C3 — Penetration

Measure overlap between objects after contact.

---

# 13. Friction Evaluation

Fit horizontal motion:

\[
x(t)=x_0+v_0t+\frac{1}{2}at^2
\]

Estimate:

\[
\hat \mu=\frac{|\hat a|}{g}
\]

## Metric F1 — Friction Error

\[
E_\mu=
\frac{|\hat\mu-\mu_{\text{target}}|}
{\mu_{\text{target}}+\epsilon}
\]

## Metric F2 — Stopping Distance Error

\[
d=\frac{v_0^2}{2\mu g}
\]

Compare expected and generated stopping distance.

---

# 14. Important Measurement Rule

Avoid estimating acceleration through repeated finite differences unless necessary.

Do not rely mainly on:

\[
v_t = \frac{x_{t+1}-x_t}{\Delta t}
\]

followed by:

\[
a_t = \frac{v_{t+1}-v_t}{\Delta t}
\]

because tracking noise becomes amplified.

Prefer fitting the complete physical trajectory directly.

Examples:

### Gravity

\[
y(t)=at^2+bt+c
\]

### Friction

\[
x(t)=at^2+bt+c
\]

Then derive acceleration from the fitted coefficient.

---

# 15. Pixel-to-World Calibration

A generated image does not automatically give metric world coordinates.

Therefore, for strict physical measurements, use controlled scenes with:

- fixed camera;
- known focal parameters;
- known floor position;
- known object size;
- known scene scale.

Then convert pixel coordinates to world coordinates.

If this calibration is unreliable, use scale-independent measurements such as:

- trajectory shape;
- normalized displacement;
- bounce-height ratio;
- velocity ratio;
- restitution estimate;
- normalized trajectory RMSE.

Do not claim real \(9.81\,m/s^2\) acceleration from arbitrary pixel motion without calibration.

---

# 16. Phase 3 — Gravity LoRA

Start all adapters from the **same frozen base checkpoint**.

Do not train sequentially.

Correct:

```text
                  Frozen Wan
                  /       \
                 /         \
        Gravity data       Bounce data
             ↓                 ↓
       Gravity LoRA        Bounce LoRA
```

Incorrect for the primary experiment:

```text
Wan
 ↓
Gravity tuning
 ↓
Bounce tuning
```

because the latter does not isolate independently learned skills.

---

# 17. Initial LoRA Hyperparameters

Start with a small controlled pilot.

Suggested initial search:

```text
rank:             8 or 16
alpha:            rank or 2 × rank
learning rate:    1e-4 initial candidate
optimizer:        AdamW
precision:        bf16 if supported
```

Target modules must be determined from the actual Wan2.2 implementation.

Use identical target modules for all phenomenon-specific LoRAs.

Keep constant:

- LoRA rank;
- LoRA alpha;
- optimizer;
- scheduler;
- number of training examples;
- batch strategy;
- resolution;
- training steps where possible.

Record every configuration in YAML.

---

# 18. Pilot Training Strategy

Before full training:

## Pilot 1

Train Gravity LoRA on approximately:

```text
50–100 videos
```

Goal:

> Verify that the training code works and the model reacts to the adapter.

Not a scientific result.

## Pilot 2

Increase to:

```text
200–500 videos
```

Evaluate on unseen scenes.

Only after quantitative improvement is measurable should the dataset be expanded.

---

# 19. Phase 4 — Bounce LoRA

Repeat exactly the same training protocol using the bounce dataset.

The evaluation should show specialization.

Expected pattern:

```text
Gravity LoRA
→ improves gravity metrics strongly
→ should not automatically dominate bounce metrics

Bounce LoRA
→ improves bounce metrics strongly
→ should not automatically dominate gravity metrics
```

This is important evidence that the adapters encode distinct behaviors.

---

# 20. Phase 5 — Adapter Composition

Main experiment:

```text
Gravity LoRA
      +
Bounce LoRA
```

Generate compound prompts such as:

```text
A rubber ball is released above a rigid floor. It accelerates downward,
hits the floor, rebounds upward, slows, and begins falling again.
```

Compare:

1. Base Wan
2. Gravity LoRA
3. Bounce LoRA
4. Gravity + Bounce LoRAs
5. Joint Gravity+Bounce LoRA

Use exactly the same prompts, seeds and generation settings.

---

# 21. Composition Metrics

Convert each phenomenon error to a normalized score:

\[
S_g \in [0,1]
\]

\[
S_b \in [0,1]
\]

where larger values indicate better physical consistency.

Use a geometric composition score:

\[
S_{\text{comp}}=\sqrt{S_g S_b}
\]

Reason:

If:

\[
S_g=1
\]

and

\[
S_b=0
\]

then:

\[
S_{\text{comp}}=0
\]

The model must satisfy both physical behaviors.

---

# 22. Composition Gain

Define:

\[
G_{\text{comp}}
=
S_{\text{comp}}(L_g+L_b)
-
\max
\left(
S_{\text{comp}}(L_g),
S_{\text{comp}}(L_b),
S_{\text{comp}}(\text{base})
\right)
\]

Positive values indicate that composition adds capability beyond either adapter alone.

---

# 23. Interference Metrics

Measure whether adding another adapter damages a learned skill.

Gravity interference:

\[
I_g=
S_g(L_g)
-
S_g(L_g+L_b)
\]

Bounce interference:

\[
I_b=
S_b(L_b)
-
S_b(L_g+L_b)
\]

Ideal:

\[
I_g \approx 0
\]

\[
I_b \approx 0
\]

Negative interference would mean the composed model improves beyond the single adapter.

Positive interference indicates skill degradation.

---

# 24. Adapter Weight Sweep

Do not only test:

\[
L_g+L_b
\]

Test:

\[
\alpha L_g+\beta L_b
\]

For example:

\[
\alpha,\beta\in
\{0.25,0.5,0.75,1.0,1.25\}
\]

Record:

```text
alpha
beta
gravity score
bounce score
composition score
visual-quality score
```

Produce a heatmap of:

\[
S_{\text{comp}}(\alpha,\beta)
\]

This tests whether the skills have an optimal mixing ratio.

---

# 25. Essential Baseline — Joint LoRA

Train:

\[
L_{\text{joint}}
\]

on a combined Gravity + Bounce dataset.

Compare:

```text
Separate modular learning:
L_gravity + L_bounce

versus

Joint learning:
L_joint
```

This answers an important research question:

> Is modular adapter composition competitive with conventional joint fine-tuning?

---

# 26. Full Experiment Matrix

## Experiment A — Baseline

```text
Base Wan
```

Measure all metrics.

---

## Experiment B — Individual specialization

```text
Base
Gravity LoRA
Bounce LoRA
```

Test on:

```text
gravity-only prompts
bounce-only prompts
```

---

## Experiment C — Cross-phenomenon transfer

Evaluate:

```text
Gravity LoRA → bounce test set
Bounce LoRA → gravity test set
```

This reveals unintended cross-skill effects.

---

## Experiment D — Composition

Evaluate:

```text
Base
Gravity
Bounce
Gravity + Bounce
Joint
```

on compound scenes.

---

## Experiment E — Adapter weighting

Sweep:

\[
\alpha,\beta
\]

---

## Experiment F — LoRA rank

Optional ablation:

\[
r\in\{8,16,32\}
\]

---

## Experiment G — Dataset scale

Optional:

```text
25%
50%
100%
```

of training data.

---

## Experiment H — Extended phenomena

If time permits:

```text
Collision
Friction
Gravity + Collision
Gravity + Friction
Bounce + Friction
```

---

# 27. Statistical Protocol

For each evaluation condition:

- use the same prompt across models;
- use the same random seed across models;
- use multiple seeds;
- aggregate over many unseen physical parameter settings.

Recommended minimum:

```text
50–100 unique test conditions
×
3–4 random seeds
```

Report:

- mean;
- median;
- standard deviation;
- 95% bootstrap confidence interval.

For direct comparisons use paired tests because the same prompt/seed conditions are evaluated across methods.

Also report effect sizes.

---

# 28. Visual Quality Controls

Physics improvement must not come at the cost of unusable video quality.

Add secondary metrics for:

- prompt adherence;
- temporal consistency;
- object identity consistency;
- general visual quality.

Possible secondary evaluation families:

- VBench-style video quality metrics;
- physics-aware VLM evaluation;
- small blinded human evaluation.

These should remain **secondary** to the trajectory-based physics measurements.

---

# 29. Primary Result Table

A central thesis table should look like:

| Model | Gravity Error ↓ | Gravity R² ↑ | Restitution Error ↓ | Bounce Error ↓ | Composition Score ↑ |
|---|---:|---:|---:|---:|---:|
| Base Wan | | | | | |
| Gravity LoRA | | | | | |
| Bounce LoRA | | | | | |
| Gravity + Bounce | | | | | |
| Joint LoRA | | | | | |

Do not fill this with expected numbers before experiments.

---

# 30. Secondary Result Table

| Method | Gravity Skill | Bounce Skill | Modular | Composition | Interference |
|---|---:|---:|---|---:|---:|
| Base | | | No | | |
| Gravity LoRA | | | Yes | | |
| Bounce LoRA | | | Yes | | |
| Gravity + Bounce | | | Yes | | |
| Joint LoRA | | | No | | |

---

# 31. Success Criteria

The project succeeds scientifically if at least the following are demonstrated.

## Criterion 1 — Individual learning

\[
L_g
\]

significantly improves gravity metrics relative to base Wan.

and:

\[
L_b
\]

significantly improves bounce metrics relative to base Wan.

---

## Criterion 2 — Specialization

Each adapter shows a stronger effect on its target phenomenon than on the unrelated phenomenon.

---

## Criterion 3 — Composition

\[
L_g+L_b
\]

achieves good scores on **both** behaviors in compound scenes.

---

## Criterion 4 — Controlled interference

Composition does not catastrophically destroy either learned skill.

---

## Criterion 5 — Modular comparison

Compare composed adapters against:

\[
L_{\text{joint}}
\]

to quantify the cost or benefit of modularity.

---

# 32. Minimum Viable Thesis

If compute or time becomes limiting, finish only:

```text
Base Wan
Gravity LoRA
Bounce LoRA
Gravity + Bounce
Joint Gravity+Bounce LoRA
```

with:

```text
gravity acceleration error
trajectory NRMSE
ballistic R²
coefficient-of-restitution error
bounce-height error
composition score
interference score
```

This is already a complete thesis experiment.

Collision and friction should be treated as extensions.

---

# 33. Practical Execution Order

## Stage 1 — Infrastructure

- [ ] Reproduce Wan inference.
- [ ] Freeze base model.
- [ ] Identify LoRA target modules.
- [ ] Verify single-LoRA loading.
- [ ] Verify multi-LoRA loading.
- [ ] Measure memory requirements.

---

## Stage 2 — Baseline evaluation

- [ ] Create 20–30 simple controlled prompts.
- [ ] Generate baseline videos.
- [ ] Build tracker.
- [ ] Fit trajectories.
- [ ] Compute gravity metrics.
- [ ] Compute bounce metrics.
- [ ] Manually validate metric correctness.

---

## Stage 3 — Synthetic data

- [ ] Generate small gravity pilot dataset.
- [ ] Generate small bounce pilot dataset.
- [ ] Store physics metadata.
- [ ] Create held-out test conditions.

---

## Stage 4 — Gravity LoRA

- [ ] Train pilot.
- [ ] Evaluate.
- [ ] Tune training configuration.
- [ ] Train final adapter.
- [ ] Freeze final checkpoint.

---

## Stage 5 — Bounce LoRA

- [ ] Repeat the same protocol.
- [ ] Evaluate specialization.
- [ ] Freeze final checkpoint.

---

## Stage 6 — Composition

- [ ] Load both adapters.
- [ ] Test equal weighting.
- [ ] Evaluate compound scenes.
- [ ] Measure interference.
- [ ] Sweep adapter weights.

---

## Stage 7 — Joint baseline

- [ ] Train one joint Gravity+Bounce LoRA.
- [ ] Compare with composed adapters.

---

## Stage 8 — Extensions

- [ ] Collision.
- [ ] Friction.
- [ ] Additional compositions.
- [ ] LoRA rank ablation.

---

# 34. Suggested 12-Week Schedule

## Weeks 1–2

**Infrastructure + literature**

- reproduce Wan2.2;
- establish LoRA training;
- finalize physics definitions;
- create baseline prompts;
- build result logging.

Deliverable:

```text
working base inference + experiment config
```

---

## Weeks 3–4

**Evaluation pipeline**

- object tracking;
- trajectory extraction;
- gravity metric;
- bounce metric;
- validation with simulator ground truth.

Deliverable:

```text
automatic evaluator producing CSV results
```

---

## Weeks 5–6

**Gravity**

- generate gravity dataset;
- pilot LoRA;
- final LoRA;
- quantitative evaluation.

Deliverable:

```text
L_gravity + gravity result table
```

---

## Weeks 7–8

**Bounce**

- generate bounce dataset;
- train LoRA;
- evaluate;
- test cross-phenomenon behavior.

Deliverable:

```text
L_bounce + specialization analysis
```

---

## Weeks 9–10

**Composition**

- combine adapters;
- run compound prompts;
- adapter weight sweep;
- calculate interference;
- train joint baseline.

Deliverable:

```text
main thesis composition result
```

---

## Weeks 11–12

**Ablations + thesis figures**

Priority order:

1. statistical analysis;
2. held-out generalization;
3. joint-vs-composed comparison;
4. LoRA-rank ablation;
5. collision/friction extension if time permits.

---

# 35. Logging Requirements

Every generated video should have a corresponding metadata file.

Example:

```json
{
  "model": "Wan2.2-T2V-A14B",
  "adapter": ["gravity", "bounce"],
  "adapter_weights": [0.75, 1.0],
  "prompt_id": "gb_042",
  "seed": 1234,
  "num_frames": 81,
  "fps": 16,
  "resolution": "832x480",
  "inference_steps": 40,
  "physics_target": {
    "gravity": 9.81,
    "restitution": 0.7
  }
}
```

Never rely on filenames alone for experiment metadata.

---

# 36. Result Storage

Save raw metrics rather than only aggregate results.

Example CSV:

```text
sample_id
model
adapter_1
adapter_2
weight_1
weight_2
prompt
seed
gravity_error
trajectory_nrmse
gravity_r2
restitution_error
bounce_height_error
composition_score
tracking_confidence
```

This makes later statistical analysis reproducible.

---

# 37. Important Risks

## Risk 1 — Wan2.2-A14B training memory

Mitigation:

- LoRA only;
- mixed precision;
- gradient checkpointing;
- latent/text-embedding caching;
- CPU offload if appropriate;
- smaller resolution for pilots;
- smaller official Wan checkpoint if necessary.

---

## Risk 2 — Tracker error mistaken for physics error

Mitigation:

- simulator-ground-truth validation;
- controlled objects;
- segmentation confidence threshold;
- manual inspection of a subset;
- reject samples with unreliable tracks.

---

## Risk 3 — LoRA memorizes visual appearance

Mitigation:

- visual randomization;
- unseen objects;
- unseen backgrounds;
- held-out camera setups.

---

## Risk 4 — Composition works visually but not physically

Mitigation:

Use first-principles metrics rather than visual inspection alone.

---

## Risk 5 — Pixel motion has no physical scale

Mitigation:

- camera calibration;
- known object scale;
- scale-independent metrics where necessary.

---

## Risk 6 — One adapter dominates another

Mitigation:

- adapter-weight sweep;
- measure interference explicitly;
- analyze layer overlap;
- compare against joint training.

---

# 38. Core Thesis Figures

Plan to produce these figures.

### Figure 1

Architecture:

```text
Frozen Wan
 ├── Gravity LoRA
 ├── Bounce LoRA
 ├── Collision LoRA
 └── Friction LoRA
```

### Figure 2

Physics evaluation pipeline:

```text
Video → Tracking → Trajectory → Physics Fit → Metric
```

### Figure 3

Gravity trajectories:

```text
Ground Truth
Base Wan
Gravity LoRA
Gravity + Bounce
```

### Figure 4

Bounce trajectories before and after collision.

### Figure 5

Adapter-weight composition heatmap.

### Figure 6

Individual vs composed vs joint training comparison.

### Figure 7

Interference plot.

---

# 39. Main Ablations

Priority:

1. Base vs individual LoRA.
2. Individual vs composition.
3. Composition vs joint training.
4. Adapter-weight sweep.
5. Held-out generalization.
6. LoRA rank.
7. Training-data size.
8. Additional physical phenomena.

Do not prioritize rank or dataset-size ablations before the central composition experiment works.

---

# 40. Final Research Questions

### RQ1

Can phenomenon-specific LoRA fine-tuning improve measurable physical consistency in Wan-generated videos?

### RQ2

Do independently trained LoRA adapters learn distinguishable physical behaviors?

### RQ3

Can two phenomenon-specific adapters be composed to generate scenes requiring both behaviors?

### RQ4

How much interference occurs when independently trained physical adapters are combined?

### RQ5

How does modular LoRA composition compare with joint fine-tuning on multiple physical phenomena?

### RQ6

How sensitive is physical composition to adapter mixing weights?

---

# 41. Expected Thesis Contribution

The project should not claim that LoRA automatically creates a general physics simulator.

A defensible contribution is:

> A controlled empirical study of whether modular low-rank adaptation can teach and compose specific physical behaviors in an open text-to-video foundation model, evaluated with trajectory-based first-principles physical measurements.

The contribution consists of:

1. a phenomenon-specific LoRA training protocol;
2. a modular composition protocol;
3. a controlled synthetic-data generation setup;
4. quantitative physical evaluation metrics;
5. composition and interference measures;
6. comparison against joint fine-tuning.

---

# 42. Immediate Next Actions

Complete these in order:

```text
1. Install and reproduce Wan2.2-T2V-A14B inference.
2. Determine whether LoRA training fits available compute.
3. Identify exact transformer modules to target with LoRA.
4. Generate 20 baseline gravity/bounce videos.
5. Implement object tracking.
6. Implement gravity trajectory fitting.
7. Implement restitution estimation.
8. Validate metrics on simulator-rendered ground-truth videos.
9. Generate a 50–100-video gravity pilot dataset.
10. Train the first Gravity LoRA.
11. Compare Base vs Gravity LoRA quantitatively.
12. Only then begin the Bounce LoRA.
```

The **first milestone** is not training four LoRAs.

The first milestone is:

> **Demonstrate that one Gravity LoRA produces a statistically measurable improvement over base Wan under a validated quantitative evaluator.**

Once that is successful, the rest of the thesis pipeline becomes much lower risk.

---
# 43. PhyCo-Sim Dataset Execution Plan

The PhyCo-Sim dataset is now downloaded at:

```text
/home/vault/v123be/v123be36/phyco_kubric
```

The local copy is approximately 55 GB and contains compressed scenario archives.
PhyCo-Sim is generated with Kubric, PyBullet, and Blender rather than Isaac Sim.
It provides the annotations needed for both LoRA training and evaluator
validation:

```text
rgba.mp4
depth.mp4
segmentation.mp4
metadata.json
animation_data.pkl
```

The dataset is licensed CC BY-ND 4.0. Preserve the original files, cite PhyCo,
and do not redistribute modified copies of the dataset. Derived local manifests,
statistics, and model checkpoints must retain the dataset citation and license
notice.

## 43.1 Scenario Mapping

Use the following scenarios for the minimum complete experiment:

| Adapter or evaluation | Source scenario | Available physical supervision |
|---|---|---|
| Gravity | `ball_drop_v2` | ball trajectory and bounciness metadata |
| Bounce | `ball_drop_v2` | restitution/bounciness and post-impact trajectory |
| Collision | `ball_drop_v3`, `ball_wall_collision` | multiple objects or wall response and restitution |
| Friction | `friction_slide_flat_v2` | friction coefficient and movement direction |
| Force extension | `friction_slide_flat_force_v3`, `pool_table_force` | force magnitude/direction, friction, restitution |

Do not begin with all scenarios. The first dataset pilot uses only:

```text
ball_drop_v2
friction_slide_flat_v2
```

Add collision only after multi-object tracking has been implemented. The
`ball_drop_v3/props_of_interest.json` file is absent in the local copy, so use
its per-sample metadata as the source of truth for that scenario.

## 43.2 Dataset Inventory

Create a machine-readable inventory before extracting archives.

For every scenario, record:

```text
scenario
archive path
archive size
generation date
number of samples after extraction
available caption files
available statistics files
```

Expected scenario folders:

```text
ball_drop_v2
ball_drop_v3
ball_drop_soft_v4
ball_wall_collision
cube_deform_soft_v2_noeff
friction_slide_flat_v2
friction_slide_flat_force_v3
jenga_force
pool_table_force
```

Do not unpack the entire 55 GB copy into a second location. Extract one pilot
subset into the project scratch area and keep the original archives read-only.

## 43.3 Pilot Dataset

Start with a reproducible pilot rather than the complete dataset:

```text
Gravity: 200 samples from ball_drop_v2
Bounce:  200 samples from ball_drop_v2
Friction: 200 samples from friction_slide_flat_v2
Validation: 50 samples per phenomenon
Test:       50 samples per phenomenon
```

Use complete simulation samples, not individual frames, as the split unit. The
same sample UUID must never occur in train, validation, and test. Prefer splits
by generation date or UUID hash so the split can be reproduced without storing
large duplicate lists.

Recommended first extraction layout:

```text
video_physical/data/phyco_pilot/
├── raw_links/
├── extracted/
│   ├── gravity/
│   ├── bounce/
│   └── friction/
├── manifests/
├── captions/
└── reports/
```

## 43.4 Sample Conversion

For each selected sample:

1. Extract `rgba.mp4`, `segmentation.mp4`, `depth.mp4`, `metadata.json`, and
      `animation_data.pkl` from its archive member.
2. Verify that RGB, depth, and segmentation contain the same frame count.
3. Read the object segmentation color map from `metadata.json`.
4. Match each object to its segmentation ID and trajectory record.
5. Convert world-space positions into a normalized image/world trajectory while
      retaining the original positions for physics evaluation.
6. Generate a per-sample caption from the scenario and metadata values.
7. Write a manifest row containing the video path, caption path, sample UUID,
      scenario, split, and annotation paths.

The converted sample should have this structure:

```text
sample_uuid/
├── rgba.mp4
├── segmentation.mp4
├── depth.mp4
├── metadata.json
├── animation_data.pkl
├── caption.txt
└── sample.json
```

## 43.5 Caption Construction

The scenario-level `common_caption_cosmos.txt` is not sufficient as the only
training caption because it does not identify each sample's physical value.
Create captions with a stable template and retain the original caption as an
additional field.

Examples:

```text
A rigid ball falls onto a platform and bounces. The scene shows physical motion
with restitution {restitution}.
```

```text
A rectangular object slides across a flat surface with friction coefficient
{friction} and movement direction {move_dir}.
```

Do not expose held-out numeric values in evaluation prompts unless the experiment
specifically tests controllability. Keep a second caption variant without the
numeric parameter for the ordinary physics-consistency benchmark.

## 43.6 Wan Video Conversion

PhyCo-Sim videos are approximately 98 frames at 24 FPS and 768x432. The current
Wan evaluation pipeline uses longer generated clips at 8 FPS. Keep two versions:

```text
Archive-preserving version: 24 FPS, original frame count and resolution
Wan training version:       8 FPS, configured Wan resolution and frame length
```

Never overwrite the archive-preserving version. For the first Wan pilot:

```text
training length: 49 frames
evaluation length: 81 frames where supported
training FPS: 8
```

Document the temporal sampling indices in each manifest. Do not randomly sample
frames independently; sample contiguous clips so the physical motion remains
temporally coherent.

## 43.7 Annotation-Based Evaluator Validation

Before evaluating generated Wan videos, validate the evaluator against PhyCo-Sim
ground truth:

1. Use `animation_data.pkl` as the primary trajectory source.
2. Use `segmentation.mp4` to test object identity and contact-frame extraction.
3. Use `metadata.json` for restitution, friction, mass, and camera information.
4. Compare fitted gravity, bounce, and friction values against simulator values.
5. Measure evaluator error separately from model error.

Required acceptance checks:

```text
gravity trajectory fit: low normalized RMSE and high R2
bounce restitution:     low absolute restitution error
friction fit:           low friction error and stopping-distance error
segmentation tracking:  no object-ID switches on selected pilot samples
```

Only after these checks pass should YOLO tracking be used for generated Wan
videos. For synthetic reference videos, ground-truth segmentation and
trajectories are more reliable than detector output.

## 43.8 LoRA Training Order

Use the same frozen Wan base, target modules, rank, alpha, optimizer, precision,
resolution, and training schedule for every adapter.

Run in this order:

```text
1. Base Wan baseline on PhyCo-style prompts
2. Gravity LoRA pilot from ball_drop_v2
3. Bounce LoRA pilot from ball_drop_v2
4. Gravity + Bounce composition
5. Joint Gravity+Bounce training baseline
6. Friction LoRA from friction_slide_flat_v2
7. Collision LoRA after multi-object tracking is ready
```

Do not train Bounce after Gravity from the Gravity checkpoint. Both phenomenon
adapters must start from the same frozen base to preserve the composition claim.

## 43.9 Required Reports and Artifacts

Every preprocessing, training, and evaluation run must write:

```text
config.yaml
manifest.jsonl
dataset_inventory.json
split_manifest.jsonl
metrics.json
stdout/stderr logs
git commit or working-tree identifier
```

Every generated sample must retain:

```text
prompt
seed
checkpoint
LoRA adapter names and weights
resolution
frame count
FPS
detector and tracker configuration
physics quality flags
```

## 43.10 Immediate Implementation Tasks

Complete these tasks next:

```text
[x] Write a PhyCo archive inventory script.
[x] Write a bounded archive extractor for selected sample UUIDs.
[x] Write metadata/trajectory normalization and manifest generation.
[x] Build a ground-truth trajectory evaluator using animation_data.pkl.
[x] Add segmentation-based contact and object-ID validation.
[ ] Convert the 200+200+200 pilot into Wan training clips and captions.
[ ] Run baseline Wan inference on the pilot caption set.
[ ] Train Gravity LoRA and Bounce LoRA from the same base checkpoint.
[ ] Evaluate adapters on held-out PhyCo scenes and generated Wan videos.
[ ] Produce the first Gravity-vs-Base report.
```

The next concrete milestone is:

> Extract and validate 50 `ball_drop_v2` samples, prove that metadata and
> trajectories agree with the segmentation video, and generate a reproducible
> training manifest before starting LoRA training.


# References

- Official Wan organization: https://github.com/Wan-Video
- Wan 2.2 repository: https://github.com/Wan-Video/Wan2.2
- Wan2.2 T2V A14B checkpoint: https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B
- Hugging Face Diffusers Wan documentation: https://huggingface.co/docs/diffusers/api/pipelines/wan
