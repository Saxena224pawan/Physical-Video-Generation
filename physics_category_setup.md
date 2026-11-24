# Property-Based LoRA Categories

The experiment uses adapters for **restitution**, **friction**, **force**, and
**deformation**. These match PhyCo's physical-control families. `ball drop`,
`collision`, and `sliding` identify scene templates; they are not adapter
labels by themselves.

## Dataset rule

Every category must be split by its metadata property before training. For
example, restitution clips are selected by `object_data.restitution`, not by a
random `gravity`/`bounce` folder name. Each category must retain disjoint
held-out clips, selected before training.

## Readiness

| Category | Local source status | First experiment |
|---|---|---|
| Restitution | Available: `ball_drop_v2` | Low (<=0.30) vs high (>=0.70) restitution |
| Friction | Scenario archive needed | Low vs high friction sliding |
| Force | Scenario archive needed | Opposite force directions at two magnitudes |
| Deformation | Scenario archive needed | Soft vs stiff impact response |

The detailed source scenarios, metadata fields, condition bands, and evaluation
targets are machine-readable in `physics_categories.json`.
