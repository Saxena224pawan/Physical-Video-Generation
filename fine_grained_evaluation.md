# Fine-Grained Evaluation Protocol: Base Wan vs Physics LoRA

## Purpose and scope

This protocol evaluates text-to-video outputs without assuming pixel alignment
to a simulator reference.  It is therefore appropriate for the current Wan T2V
experiment.  It is **not** Physics-IQ: direct MSE and motion-IoU are reserved
for a later controlled I2V/fixed-camera experiment.

The unit of comparison is a blinded, seed-matched Base-vs-LoRA pair for one
prompt.  The rater never sees the method name.

## Individual-video criteria

For each video, rate every applicable criterion from 1 (strong failure) to 5
(clear, consistent evidence).  Use `NA` only when the event is absent and the
criterion genuinely cannot be judged.

| ID | Criterion | What a score of 5 means | Common failure modes |
|---|---|---|---|
| S | Semantic event fidelity | The requested object, surface, action, and material/event are present. | Wrong object, no platform, unrelated motion. |
| P | Object permanence | The focal object remains a single identifiable object throughout. | Object disappears, duplicates, changes identity/size abruptly. |
| G | Pre-contact trajectory | The object descends smoothly; its speed changes plausibly under gravity before contact. | Hovering, reversal before contact, teleportation, erratic acceleration. |
| C | Contact causality | Contact with the surface occurs before the reaction and at a visually coherent location/time. | Rebound before contact, interpenetration, missed surface. |
| R | Post-contact response | Rebound/sliding/deformation matches the prompted phenomenon and has plausible magnitude. | Instant full-height bounce, energy gain, no response, unexplained reversal. |
| T | Temporal coherence | Motion, geometry, camera, and background remain stable over time. | Flicker, camera jump, warped platform, scene cut. |

The **primary endpoint** is pairwise physical preference: for each matched pair,
the rater chooses `left`, `right`, or `tie` for *overall physical plausibility*.
This avoids implying that a five-point rating has interval-scale properties.

## Phenomenon-specific checks

### Gravity clips

- Does vertical position decrease before impact?
- Is the pre-contact path continuous and approximately ballistic?
- Is there any unsupported hover, upward acceleration, or reversal?

### Bounce/restitution clips

- Is impact visible before rebound?
- Is the rebound direction opposite the incoming direction?
- Is rebound height/speed plausible relative to the drop, without obvious energy gain?
- If prompts explicitly specify relative restitution, does the response follow
  the stated ordering (high-restitution > low-restitution rebound)?

## Blinding and sampling

1. Generate Base and LoRA with the identical seed, dimensions, steps, and
   prompt.  Randomize each pair's left/right order and remove filenames.
2. Use at least 20 distinct prompts per action and 3 seeds per prompt for the
   definitive study.  The existing eight pairs are a pilot only.
3. Obtain three independent raters per video.  Raters must view the native
   video, not an eight-frame contact sheet.
4. Include `cannot judge` separately from a failure score.

## Analysis and decision rule

- Report Base and LoRA median/mean ratings for each of S, P, G, C, R, and T;
  do not report only a single composite score.
- Report LoRA pairwise win rate, tie rate, and a paired bootstrap 95% confidence
  interval, separately for gravity and bounce.
- Report per-rater and pooled results, plus inter-rater agreement
  (Krippendorff's alpha for ordinal criteria).
- A LoRA is considered improved only when its pairwise physical-preference
  confidence interval is above 50% **and** it does not reduce semantic fidelity
  or temporal coherence.

## Role of an automated judge

Qwen is secondary until it is calibrated.  It must receive native ordered video
frames and the criterion definitions above, without being told that a bounce
"should" be present.  Compare Qwen's per-criterion ordinal judgments against
the blinded human labels.  Use it for scaled evaluation only if its agreement
is reported and acceptable; do not use it as an optimization reward beforehand.

## Future simulator-aligned extension

When the model has a fixed initial frame/camera, add the Physics-IQ-style
reference metrics: future-frame MSE, spatial motion-mask IoU, spatiotemporal
motion-mask IoU, and weighted spatial IoU.  For PhyCo scenes, also compare
tracked contact time and rebound-height ratio to `animation_data.pkl`.  These
are not valid primary metrics for the present free-form T2V outputs.
