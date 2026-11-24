# Wan 2.2 1.3B Physics LoRA Training Results

This report visualizes optimization logs for the three completed independent LoRAs. It is **not** evidence that the adapters improve generated-video physics; that claim requires matched held-out generation and evaluation.

![Training loss overview](training_loss_overview.png)

## Summary

| Expert | Steps | First 100 mean | Last 100 mean | Change | Best 50-step mean | Best window ends at step | Final step loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Force | 1500 | 2.0721 | 0.3629 | -82.5% | 0.2345 | 1347 | 0.3464 |
| Friction | 1500 | 2.0772 | 0.3633 | -82.5% | 0.2443 | 1346 | 0.2972 |
| Restitution | 1500 | 2.0225 | 0.3215 | -84.1% | 0.2010 | 1347 | 0.3148 |

## Reading the plot

- All runs completed 1,500 steps on the same 800-clip training partition, using the Wan 2.2 1.3B base and rank-16 LoRAs.
- The smoothed losses decline substantially from the first to last 100 steps, which is consistent with stable optimization. The raw per-step variation is expected because each step uses one different video/control instance.
- The lower best-window loss for one expert is not a ranking of physical quality: its caption/task distribution can have a different inherent loss scale.
- No validation loss, generated-video score, or human preference result is shown here. Those must be measured on the frozen 192 validation and 384 held-out test scenes in the composition stage.

## Next evidence needed

1. Load the three completed experts with the 1.3B base and run the five composition methods.
2. Select method hyperparameters only on validation denoising loss.
3. Generate matched held-out clips and evaluate physical preference, semantic fidelity, and temporal coherence.
