# Fine-Grained Automated Evaluation Pilot

**Scope.** Eight seed-matched held-out Base-vs-LoRA pairs (four gravity and four bounce). Qwen2.5-VL scored 12 ordered frames per video against six criteria on a 1--5 scale, then judged each pair in blinded A/B orientation. This is an *unvalidated automated pilot*, not the human-evaluation endpoint defined in `fine_grained_evaluation.md`.

## Mean individual ratings

| Action | Method | Semantic | Permanence | Trajectory | Contact | Response | Temporal |
|---|---|---:|---:|---:|---:|---:|---:|
| Gravity (n=4) | Base | 2.50 | 2.75 | 2.75 | 2.75 | 2.50 | 3.25 |
| Gravity (n=4) | Gravity LoRA | 2.50 | 2.75 | 2.50 | 2.75 | 2.50 | 3.25 |
| Bounce (n=4) | Base | 2.50 | 2.75 | 2.75 | 2.75 | 2.75 | 3.00 |
| Bounce (n=4) | Bounce LoRA | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.25 |
| All (n=8) | Base | 2.50 | 2.75 | 2.75 | 2.75 | 2.62 | 3.12 |
| All (n=8) | Action LoRA | 2.25 | 2.38 | 2.25 | 2.38 | 2.25 | 2.75 |

Higher is better. `Trajectory` means pre-contact trajectory plausibility; `Response` means post-contact behavior.

## Blinded pairwise physical preference

| Action | Base wins | LoRA wins | Ties |
|---|---:|---:|---:|
| Gravity (n=4) | 3 | 1 | 0 |
| Bounce (n=4) | 2 | 2 | 0 |
| All (n=8) | 5 | 3 | 0 |

## Interpretation

This pilot finds **no evidence that either LoRA improves physical plausibility over Base Wan** on this small held-out set. The weak automated signal favors Base for gravity and is tied for bounce.

It is not a publishable conclusion. The Qwen judge is not calibrated against human labels and is internally inconsistent: for example, some individual ratings are all `1`, while its pairwise decision describes plausible motion; it also mentioned deformation despite deformation not being a requested criterion for a rigid-ball clip. Therefore neither these scores nor the pairwise win rate may be used as an optimization reward.

The next valid stage is the blinded human protocol: native-video viewing, three raters, criterion-level 1--5 labels, `cannot judge`, and a pairwise physical-preference choice. Qwen may be retained only after agreement against those labels is measured and reported.
