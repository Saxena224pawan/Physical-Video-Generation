# Composition Study Status and Measured Training Results

## What can be reported today

This is a factual status report. It contains measured training optimization values, not video-physics scores. No five-method generation or held-out evaluation had run at the time this report was created.

## Training completion

| Base family | Force | Friction | Restitution | Interpretation |
|---|---:|---:|---:|---|
| Wan 2.2 1.3B | completed | completed | completed | Ready for 1.3B visualization and composition work |
| Wan 2.2 T2V-A14B | completed | completed | failed | Not eligible for three-expert composition |

The A14B restitution run (`4429002`) failed after 7:08:11. It did not write a completed LoRA weight file, so it must not be mixed into an A14B comparison.

## 1.3B measured optimization values

| Expert | Steps | First 100-step mean loss | Last 100-step mean loss | Reduction | Best 50-step rolling mean |
|---|---:|---:|---:|---:|---:|
| Force | 1,500 | 2.0721 | 0.3629 | 82.5% | 0.2345 |
| Friction | 1,500 | 2.0772 | 0.3633 | 82.5% | 0.2443 |
| Restitution | 1,500 | 2.0225 | 0.3215 | 84.1% | 0.2010 |

These numbers establish that each independent LoRA optimized on its own training objective. They do **not** compare Base Wan against a composition method and cannot establish physics improvement.

## Method-result matrix

| Method | 1.3B compatible experts available | Validation selection completed | Held-out videos | Physical score | Status |
|---|---|---|---|---|---|
| Base Wan | yes | n/a | not yet | not measured | visualization scheduled |
| Single expert | yes | n/a | not yet | not measured | visualization scheduled |
| Task arithmetic | yes | fixed equal L2 weights | not yet | not measured | visualization scheduled |
| LoRAHub-style | yes | no | no | not measured | not run |
| TIES / DARE | yes | no density/dropout selection | no | not measured | not run |
| ZipLoRA pair fusion | yes | no mask optimization | no | not measured | not run |
| Physics router | yes | no temperature selection | no | not measured | not run |

## Evaluation policy

The 192-scene validation partition is reserved for static-weight, density/dropout, mask, and router-temperature selection. The frozen 384-scene test partition is reserved for the final matched evaluation. Qwen scores are diagnostic only; the final claim requires blinded human physical-preference ratings, semantic fidelity, temporal coherence, per-property results, and bootstrap confidence intervals.
