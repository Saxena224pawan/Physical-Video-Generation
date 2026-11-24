# PhyCo V-JEPA 2 Action-Conditioned Physics Experiment

This package trains a new action-conditioned predictor on frozen generic `facebook/vjepa2-vitl-fpc64-256` features. It never loads Meta's robot-action predictor and it never updates Wan or a LoRA.

## Locked data boundaries

- `worldmodel_v1/train`: all usable `pool_table_force` records except frozen `composition_v1` validation and test IDs.
- `worldmodel_v1/development`: the 192 frozen `composition_v1` validation samples.
- Real-video audit: the 384 frozen `composition_v1` test samples.
- Generated-video audit: the 32 frozen test cells × eight already-rendered `evaluation_v3_multiseed` seeds.

Run preparation with `python -m video_physical.lora_composition_study.vjepa_physics_v1.prepare_worldmodel_data --extract`. It only extracts selected RGB videos temporarily and creates 97-frame/12-fps clips under `/home/vault/v123be/v123be36/video_physical/vjepa_physics_v1`. The shared vault location is required because independent Slurm stages may run on different nodes. The supplied preflight command then decodes every declared clip before caching or training begins.

## Model contract

Each 97-frame clip yields a deterministic 16-frame 4-fps window. The first four frames are context; the predictor rolls out the next twelve states. The frozen encoder's spatial grid is adaptively pooled to 4×4 tokens. The predictor is six causal Transformer layers, 1024 hidden units, and 16 heads. `force_x, force_y` are nonzero solely on the context-to-future transition; normalized friction and restitution persist at every transition.

`score_worldmodel` blocks generated-video scoring unless the held-out real-video calibration gate passes for every single-property counterfactual. Reranking uses only correct-condition energy to choose between four immutable candidate videos; tracker metrics are joined afterwards and are never used for selection.

## Execution

The Slurm dependency chain is ready at `slurm/submit_worldmodel.sh`. It performs checkpoint preflight, preparation, three cache splits, predictor training, calibration, generated-video scoring, reranking, and reporting. It is intentionally not submitted by this implementation step.
