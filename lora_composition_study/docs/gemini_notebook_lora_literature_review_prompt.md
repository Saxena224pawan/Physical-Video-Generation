# Gemini Notebook Prompt: Literature Review on LoRA Composition for Physics Video Generation

Copy everything below into Gemini Notebook. Attach the relevant primary papers or links where possible.

---

You are a meticulous research assistant helping prepare a reproducible master’s thesis study on combining independently trained LoRA adapters for physics-aware text-to-video generation.

## Research context

The experiment trains three independent LoRA experts from the same frozen Wan text-to-video base model:

- force and direction
- surface friction
- restitution or bounciness

The dataset is one fixed open simulated pool-table dataset. We compare task arithmetic, LoRAHub-style weight search, TIES with a DARE ablation, ZipLoRA-style pair fusion, and deterministic input-aware routing. We need to understand what each prior paper actually supports, not simply collect attractive method names.

## Your task

Create a critical literature review of LoRA composition, adapter merging, multi-task model merging, and conditional routing that informs this exact experiment.

Prioritize the original paper, official project page, official code, or peer-reviewed version. Do not rely on blogs as evidence for technical claims. If a paper or implementation is unavailable, mark the claim as unverified rather than guessing.

Cover all these method families:

1. Task arithmetic and model arithmetic.
2. LoRAHub or validation-time adapter-weight optimization.
3. TIES-Merging and DARE or Drop And REscale.
4. ZipLoRA and pairwise LoRA fusion.
5. Input-aware, mixture-of-experts, or router-based adapter composition.
6. LoRA-Flow or other layer/time-dependent composition approaches, if relevant to diffusion or video diffusion.
7. Any prior work specifically on diffusion, image generation, text-to-video, motion control, or physics-aware adapter composition.

## Required output structure

### A. Source ledger

For every included work, give:

- full title, authors, year, venue or arXiv identifier
- direct primary-source link
- code link, if official code exists
- task domain and base-model family
- whether it merges full models, LoRA adapters, or dense deltas
- whether it is static, prompt-conditioned, layer-conditioned, timestep-conditioned, or optimized per request
- exact evidence location: page, section, figure, algorithm, table, or code file

### B. Comparison table

Create a concise table with one row per method and these columns:

| Method | Inputs | Combination mechanism | Tuned variables | Training required after experts exist | Validation/test separation | Output form | Evidence limitations | Relevance to Wan physics study |

### C. Method cards

For each of the five candidate approaches, write a short method card:

- mechanism in mathematical or algorithmic terms
- what the method’s paper actually evaluates
- compatibility assumptions
- expected failure modes when combining force, friction, and restitution experts
- which variables may be tuned only on validation in our study
- what claim would be invalid or overextended

Be particularly strict about these distinctions:

- A static weight search is not an end-to-end router.
- Pairwise ZipLoRA evidence does not automatically justify a four-way fusion.
- Full-model merging evidence does not automatically transfer to rank-16 LoRA updates.
- A demonstration on images does not automatically establish validity for Wan video diffusion.
- Quality metrics and physical correctness are different evaluation targets.

### D. Recommendations for the thesis protocol

Recommend a defensible implementation protocol for each method in this study. Include:

- fair baselines
- adapter compatibility checks
- which samples can be used for training, validation selection, and held-out testing
- fixed seeds and render settings
- how to avoid test leakage
- appropriate human-study and automated diagnostic roles
- the minimum artifact/provenance fields needed for reproduction

### E. Gap analysis

Identify what is genuinely novel or underexplored in this thesis. Separate:

- established prior-method behavior,
- reasonable engineering adaptations,
- hypotheses that require empirical validation,
- unsupported claims we should avoid.

### F. Annotated bibliography

Provide 10–20 prioritized papers. For each, include a 100–150 word annotation in your own words, followed by a one-sentence statement of how it affects our design.

## Citation and accuracy rules

- Cite every factual statement with a direct link.
- Quote at most one short phrase from a source; otherwise paraphrase.
- Identify paper versions and dates precisely.
- If two sources disagree, state the disagreement and favor the primary source.
- Do not invent results, code availability, loss functions, or benchmark scores.
- Label all extrapolations to Wan text-to-video as “inference” and explain why they may fail.
- End with a checklist of primary papers or implementation details that still need manual verification.

## Final thesis-facing deliverables

At the end, produce:

1. A one-page related-work narrative suitable for a thesis draft.
2. A table mapping each proposed experiment method to its primary paper and the exact modification needed for this Wan physics setting.
3. A ranked list of the three most defensible methods to implement first, with reasons based on evidence quality and reproducibility.

---
