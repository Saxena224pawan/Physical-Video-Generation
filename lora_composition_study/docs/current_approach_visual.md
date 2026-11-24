# Physics LoRA Composition Study

## Purpose

This study asks a focused question: can independently trained LoRA experts for force, friction, and restitution be combined to generate physically better pool-table videos than the unadapted Wan base model?

It is a composition study, not a claim that one LoRA has learned all physics. Every method starts from the same base checkpoint, the same frozen PhyCo-Sim pool-table split, the same prompt controls, seeds, 97-frame duration, 12 fps, resolution, and render settings. Deformation is explicitly out of scope because the selected data do not provide a real paired deformation-control experiment.

## Current experiment state

| Component | Current decision |
|---|---|
| Dataset | Open PhyCo-Sim `pool_table_force` only |
| Physical controls | force magnitude, movement direction, pool-table friction, pool-table restitution |
| Clip convention | 97 frames at 12 fps |
| Split | `composition_v1`: 800 train, 192 validation, 384 held-out test clips |
| Experts | independently trained Force, Friction, and Restitution LoRAs |
| Base models | Wan 2.2 1.3B and Wan 2.2 T2V-A14B, completely separate experiments |
| Training status | shared preparation and six expert jobs are queued; no benchmark result is claimed yet |

## Why independent experts can be combined

A LoRA does not replace Wan’s base weights. It learns a low-rank update to selected attention projections. For a base parameter matrix \(W\), each expert produces an update \(\Delta W_i\). At generation time, compatible updates can be added to the same frozen base model:

\[
W_{combined} = W_{base} + w_F\Delta W_{force} + w_\mu\Delta W_{friction} + w_e\Delta W_{restitution}.
\]

The three LoRAs are intentionally trained separately from the same base architecture with the same target modules, rank, and alpha. That makes their tensor layouts compatible. It does **not** guarantee they compose well; interference between updates is the central hypothesis being tested.

```mermaid
flowchart LR
    D[PhyCo Sim pool table force] --> S[Frozen composition v1 split]
    S --> T[Property specific captions]
    T --> F[Force LoRA]
    T --> R[Friction LoRA]
    T --> B[Restitution LoRA]
    W[Same frozen Wan base] --> F
    W --> R
    W --> B
    F --> C{Composition method}
    R --> C
    B --> C
    C --> G[Matched generated videos]
    G --> E[Held out physical evaluation]
```

## One dataset and leakage prevention

The local PhyCo-Sim corpus is sufficient because its metadata records continuous pool-table friction and restitution, force magnitude, and force-vector direction. We use the explicit `pool_table_friction` and `pool_table_restitution` fields, not unrelated object-array entries.

The test set is frozen before method tuning. Validation alone may select static weights, merge density, DARE probability, masks, and router temperature. Human ratings and test results are never used to tune a method.

```mermaid
flowchart TB
    A[All eligible pool table scenes] --> B[32 control cells]
    B --> C[Force low high]
    B --> D[Friction low high]
    B --> E[Restitution low high]
    B --> F[Direction left right up down]
    B --> G[800 training examples]
    B --> H[192 validation examples]
    B --> I[384 held out test examples]
    G --> J[Train only independent experts]
    H --> K[Choose method hyperparameters]
    I --> L[One final comparison for every method]
```

## Expert training

Each new expert is trained from its own unmodified Wan base checkpoint. The data video is the same pool-table video, but captions foreground only the expert’s intended property while balancing the other controls as nuisance variation.

| Expert | Training caption focus | Nuisance controls retained |
|---|---|---|
| Force | low or high push and direction | friction and restitution |
| Friction | low or high table friction | force, direction, restitution |
| Restitution | low or high restitution/collision response | force, direction, friction |

There are two separate adapter families. A 1.3B LoRA is never loaded into A14B, and vice versa. The scheduler reflects that constraint: the 1.3B experts run on A40 GPUs; the memory-heavier A14B experts run on A100 GPUs. This is not duplicate training.

Before loading a set of experts, the framework checks base fingerprint, target-module keys, LoRA rank, alpha, and tensor shapes. A mismatch stops the job before generation.

## Five composition approaches

| Method | What is combined | What is selected on validation | Output |
|---|---|---|---|
| Task arithmetic | active expert updates added at runtime | no tuned weights; equal L2-normalized weights | dynamic multi-adapter run |
| LoRAHub-style | runtime adapter-weight vector | non-negative L2-bounded static weights with L1 penalty | frozen property-family weight vector |
| TIES plus DARE | dense per-layer LoRA deltas | trim density and DARE dropout | rank-16 serialized fused adapter |
| ZipLoRA-style | compatible expert pair | source-preservation masks and overlap penalty | immutable pair-fused adapter only |
| Physics router | retrieved relevant experts | router temperature | prompt-specific normalized weights |

### 1 Task arithmetic

For a prompt specifying force, friction, and restitution, activate those three experts only. Give each raw weight 1, then L2-normalize:

\[
(1,1,1) \rightarrow (1/\sqrt3,1/\sqrt3,1/\sqrt3).
\]

This is the transparent baseline. It does not activate every expert by default; an `NA` property is excluded.

### 2 LoRAHub-style composition

Search a single static vector on the validation denoising objective. We constrain weights to be non-negative and L2-bounded, add L1 regularization to discourage unnecessary experts, and freeze the winning vector before any test render.

### 3 TIES with DARE ablation

Convert every LoRA layer’s A/B factors into a dense delta \(BA\). TIES removes low-magnitude entries, elects an aligned sign, merges compatible entries, and re-factorizes the result to rank 16 with truncated SVD. The DARE ablation applies configured random dropout and rescaling before the merge. Both density and dropout are validation-only choices.

### 4 ZipLoRA-style pair fusion

ZipLoRA is evaluated only for valid pairs, such as Force plus Friction. It optimizes masks over frozen LoRA updates to preserve each source behavior while discouraging overlap. A four-way ZipLoRA claim is deliberately excluded: that would extend the method beyond the pair-fusion design being tested.

### 5 Physics-constrained router

The prompt is parsed into structured controls. The router applies a compatibility mask, retrieves only experts that match the controls, and produces normalized prompt-level weights. Version 1 is deterministic retrieval, not an end-to-end differentiable router. Static adapter weights are used because the current Wan Diffusers route exposes `set_adapters()` weights rather than layer/timestep gates.

```mermaid
flowchart LR
    P[Prompt with controls] --> Q[Parse force friction restitution direction]
    Q --> M{Method}
    M --> A[Task arithmetic]
    M --> H[LoRAHub static vector]
    M --> T[TIES fused adapter]
    M --> Z[ZipLoRA pair adapter]
    M --> U[Physics router]
    A --> V[Same base and inference settings]
    H --> V
    T --> V
    Z --> V
    U --> V
    V --> X[MP4 plus provenance record]
```

## Fair benchmark protocol

For each base model and each frozen test prompt/seed, compare:

1. Base Wan without LoRA.
2. The relevant single expert.
3. Task arithmetic.
4. LoRAHub-style composition.
5. TIES and TIES plus DARE.
6. Valid ZipLoRA pair fusion.
7. Physics router.

Every generated clip stores base ID and checkpoint fingerprint, adapter fingerprints, conditions, active experts, raw and normalized weights, seed, prompt, 97-frame and 12-fps convention, resolution, and inference settings.

Primary outcomes are blinded human physical-preference win rate, semantic fidelity, and temporal coherence, with per-property results and bootstrap confidence intervals. Qwen criterion scores are diagnostic only. The held-out test set and human ratings cannot tune any composition method.

## Interpretation rules

A successful result would be a statistically credible improvement over Base Wan on held-out physical-preference ratings without materially degrading semantic fidelity or temporal coherence. A result where one property improves while another collapses is evidence of LoRA interference, not a successful universal composition method.

No conclusion should be reported until the queued expert training completes, composition selection is performed on validation only, and the frozen test evaluation is run.
