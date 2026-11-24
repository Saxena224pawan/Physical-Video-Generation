# New LoRA Merging Tracks

This addition keeps the previous A14B v3 benchmark frozen. None of these
commands writes to `adapters/<base_id>/` or overwrites an existing `ties`,
`dare_ties`, `ziplora`, or `router` artifact.

## 1. KnOTS-TIES and KnOTS-DARE-TIES

`methods/knots.py` obtains a common left/right SVD basis from the three
independent dense LoRA updates for every target module. It projects each update
into that common core, applies TIES sign election and trimming there, then
factorizes the merged update back to a rank-16 adapter. The DARE variant adds
the configured 0.2 dropout/rescaling before sign election.

Selection searches basis rank `{16, 32, 48}` and TIES density `{0.25, 0.5,
0.75}` only on the immutable validation manifest. It writes, respectively:

```text
runs/<base_id>/knots_ties/fused_adapter/
runs/<base_id>/knots_dare_ties/fused_adapter/
```

## 2. CAT LoRA-Soup

`methods/cat_soup.py` materializes the exact weighted sum of compatible LoRAs
without dense merging or SVD compression. For every expert weight `w`, it
concatenates `sqrt(w) A` by rank and `sqrt(w) B` by rank. With the three
rank-16 experts, the result is a rank-48 adapter. Weights are selected with the
existing validation-only LoRAHub grid; the generated adapter is:

```text
runs/<base_id>/cat_soup/fused_adapter/
```

The method intentionally retains rank 48. A later rank-16 compression would be
a separate ablation, not CAT itself.

## 3. OSRM-style mergeability-aware expert training

OSRM requires new experts: it cannot honestly be retrofitted to existing
independent LoRAs. The new branch sequentially trains:

```text
force
  → friction, penalized for dense-update overlap with force
  → restitution, penalized for overlap with force and friction
```

The regularizer is the mean squared cosine overlap of each target module's
dense LoRA update with frozen prior-expert updates. It is combined with the Wan
denoising loss at `orthogonality_weight=0.05`. These artifacts are isolated at:

```text
adapters_osrm/<base_id>/{force,friction,restitution}/
runs/<base_id>/osrm_knots_ties/fused_adapter/
```

This is an **OSRM-style sequential approximation**, not a claim of an exact
reproduction of the original paper's full joint training procedure.

## Submission and evaluation

After confirming GPU availability, submit one base-specific graph:

```bash
bash video_physical/lora_composition_study/slurm/submit_new_merging_methods.sh wan22_t2v_a14b
```

It submits KnOTS-TIES, KnOTS-DARE-TIES, and CAT immediately from immutable
independent experts. It separately submits the OSRM chain, then fuses the new
OSRM experts with KnOTS-TIES after all three have succeeded. Job identifiers
are recorded in `runs/<base_id>/new_merging_method_jobs.txt`.

For a fair result, render every resulting fused adapter using the fixed v3
32-cell × 8-seed settings, then evaluate with the existing tracker. Do not tune
any new hyperparameter against the frozen test render outcomes.
