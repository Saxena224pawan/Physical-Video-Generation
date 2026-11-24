"""Create a detailed, standalone PDF for the property's evaluation protocol."""
from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT=Path('video_physical/results/physics_evaluation_method.pdf')
def add_page(pdf,title,blocks):
 fig=plt.figure(figsize=(8.27,11.69)); ax=fig.add_axes([.07,.06,.86,.89]); ax.axis('off'); ax.text(0,1,title,fontsize=18,fontweight='bold',va='top'); y=.945
 for h,b in blocks:
  ax.text(0,y,h,fontsize=12,fontweight='bold',va='top'); y-=.027
  lines=[]
  for q in b.split('\n'): lines+=textwrap.wrap(q,104,break_long_words=False) or ['']
  ax.text(.01,y,'\n'.join(lines),fontsize=9.1,va='top',linespacing=1.38); y-=.0205*len(lines)+.026
 pdf.savefig(fig); plt.close(fig)
def main():
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with PdfPages(OUT) as pdf:
  add_page(pdf,'Fine-grained evaluation of property LoRAs',[
   ('Goal','Determine whether a property-conditioned LoRA improves controllable physical behavior over the same frozen Base Wan model. This is not a test of attractive imagery alone.'),
   ('What is evaluated','Four properties: restitution, friction, applied force, and deformation. Each has a held-out low/high or directional condition defined from PhyCo metadata before training.'),
   ('Core principle','Compare Base and LoRA with the same prompt, seed, resolution, frames, and inference steps. Randomize method labels for raters. A claim requires better held-out physical behavior without lower semantic fidelity or temporal coherence.'),
   ('Status','The benchmark selection is frozen, but post-training Base-vs-new-LoRA evaluation has not yet been completed. Any numerical examples in this document are illustrative unless explicitly marked as a completed pilot.')])
  add_page(pdf,'1. Why this method is necessary',[
   ('Why not pixel MSE','Wan T2V can choose a different camera, ball color, platform position, and background from the simulator reference. Pixel MSE would largely measure appearance and geometry mismatch, not physical correctness.'),
   ('Why not a one-question VLM score','Our first Qwen rubric gave every source, Base, and LoRA ball-drop video 4/4. It recognized the story “a ball falls and bounces,” but could not judge acceleration, impact timing, or energy loss.'),
   ('Design response','We separate condition adherence, event-level physical rules, visual temporal quality, and pairwise preference. Each score says what failed, rather than hiding failures in a single aggregate.'),
   ('Prior-work basis','Physics-IQ motivates reference motion metrics only when camera/input are controlled. VideoPhy and VideoPhy-2 motivate separate semantic and physical ratings plus calibrated automatic judging. PhyCo motivates targeted questions tied to physical-property ranges.')])
  add_page(pdf,'2. Frozen benchmark and matched generation',[
   ('Benchmark','400 PhyCo IDs are fixed in data/phyco_benchmark/manifests/benchmark_selection.jsonl and excluded from all training. Restitution, friction, and deformation each have 40 low + 40 high samples. Force has 20 samples for every low/high x right/up/left/down cell.'),
   ('Generation unit','For a benchmark cell, create one Base video and one corresponding LoRA video with an identical seed. Repeat across several seeds in the definitive study. Store prompt, seed, adapter weights, model commit, dimensions, steps, and FPS beside every MP4.'),
   ('Example: restitution','Low condition prompt: “A rigid ball falls onto a platform and has low restitution.” High condition prompt replaces low with high. The intended observable difference is smaller versus larger rebound, after visible contact.'),
   ('Blinding','Present outputs as Video A and Video B, not Base and LoRA. Randomize side/order independently for every pair. Raters view native video rather than a small contact sheet.')])
  add_page(pdf,'3. Individual-video scoring sheet',[
   ('Six criteria, each 1–5','Semantic fidelity: requested object/event/property present. Object permanence: one trackable object without duplication or disappearance. Pre-contact trajectory: smooth, plausible motion before impact. Contact causality: reaction follows visible contact. Post-contact response: rebound/slide/deformation fits the requested property. Temporal coherence: no scene cut, severe flicker, or geometry warp.'),
   ('Scale','1 = strong failure; 2 = major failure; 3 = mixed or uncertain; 4 = mostly plausible; 5 = clear, consistent evidence. Use “cannot judge” when the event is absent or hidden; do not convert that into either success or failure.'),
   ('Example annotation, illustrative only','A low-restitution ball hits the platform then barely rises: semantic 5, permanence 5, pre-contact 4, contact 5, response 5, temporal 4. A ball rises before it reaches the platform: contact causality 1 regardless of its visual quality.'),
   ('Why no early composite','The criteria diagnose different failure modes. A model cannot offset rebound-before-contact with a pretty background. Report the six values separately; any summary must retain the component table.')])
  add_page(pdf,'4. Property-specific rules and examples',[
   ('Restitution','Rule: impact precedes rebound; the high-restitution condition should have a larger post-impact rebound than the low condition. If measured heights are available, the ordering test is I(h_high > h_low). Do not compare absolute pixels across unrelated camera views without calibration.'),
   ('Friction','Rule: a high-friction brick should decelerate more rapidly or travel less far than a low-friction brick under comparable setup. Human raters identify unsupported acceleration, stopping, and direction changes.'),
   ('Force','Rule: displacement begins after the applied-force event and agrees with the specified direction. For magnitude, high force should produce greater displacement than low force when all else is controlled. Example: “toward the left” must not move right merely because the clip looks smooth.'),
   ('Deformation','Rule: soft should exhibit more visible impact deformation or slower recovery than stiff; object identity must persist through the deformation. Avoid evaluating softness by texture alone.')])
  add_page(pdf,'5. Pairwise decision and statistics',[
   ('Primary outcome','After scoring both videos, each rater selects which is more physically plausible: A, B, or tie. Reveal model identity only after labels are locked. The principal number is LoRA pairwise win rate, separately for each property.'),
   ('Example calculation','Illustrative restitution result: 36 LoRA wins, 20 Base wins, 4 ties out of 60 pairs. Report win=60%, Base=33.3%, tie=6.7%, not merely “LoRA better.” Compute a paired bootstrap 95% confidence interval for the win rate.'),
   ('Decision rule','Call improvement only if the confidence interval is above 50%, the LoRA does not reduce semantic or temporal scores, and the expected low/high or direction ordering is observed on held-out cells.'),
   ('Reliability','Use at least three independent raters. Report Krippendorff’s alpha for ordinal criterion ratings and disagreement/cannot-judge rates. Low agreement is a result: it means the condition is not visually evaluable with the current protocol.')])
  add_page(pdf,'6. Automated evaluation: calibration, not substitution',[
   ('Current evidence','The early generic Qwen evaluator saturated; the later criterion-level Qwen pilot was non-saturated but internally inconsistent. It is therefore not a valid reward or final metric.'),
   ('Calibration protocol','Use the blinded human-labelled set. Give Qwen the ordered frames and criterion definitions without saying what outcome it should find. Compare its per-criterion ordinal scores and pairwise choices with humans; report correlation, agreement, and error by property.'),
   ('Use threshold','Only after acceptable agreement is demonstrated may Qwen score additional samples. Even then, retain a human-audited subset. Never train against a judge merely because it can emit JSON.'),
   ('Future trajectory proxy','If a ball/brick segmentation tracker is validated on generated clips, report contact-time error, rebound-height ordering, displacement direction, and object continuity. The existing saturated-colour tracker selected large scene regions, so it is not yet acceptable.')])
  add_page(pdf,'7. Reproducible execution checklist',[
   ('Before inference','Verify benchmark IDs are absent from training_manifest.jsonl. Record adapter checkpoint SHA/path, Base model path, prompt, seed, 97/98-frame convention, resolution, FPS, guidance, and denoising steps.'),
   ('During review','Build a randomized review package with no filenames containing “base” or “lora.” Keep a mapping file private until all annotations are complete. Use fine_grained_annotations.csv and fine_grained_evaluation.md.'),
   ('After review','Compute criterion tables by property and method; pairwise wins/ties with confidence intervals; property-order pass rate; rater agreement; failure examples. Publish raw annotations and the blinding map after lock.'),
   ('What cannot be claimed yet','The new adapters have completed training, but no post-training benchmark comparison is complete. Therefore no claim that restitution, friction, force, or deformation improved is justified today.')])
  add_page(pdf,'References',[
   ('Sources','PhyCo: https://phyco-video.github.io/ ; PhyCo-Sim: https://github.com/nnsriram97/phyco-sim ; Physics-IQ: https://physics-iq.github.io/ ; VideoPhy: https://arxiv.org/abs/2406.03520 ; VideoPhy-2: https://arxiv.org/abs/2503.06800 ; PhysCtrl: https://arxiv.org/abs/2509.20358 .'),
   ('Project artifacts','Benchmark: video_physical/data/phyco_benchmark/manifests/benchmark_selection.jsonl . Protocol: video_physical/fine_grained_evaluation.md . Annotation schema: video_physical/fine_grained_annotations.csv .')])
 print(OUT)
if __name__=='__main__': main()
