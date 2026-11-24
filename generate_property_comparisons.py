"""Generate deterministic Base-vs-property-LoRA videos from frozen benchmark cells."""
import json
from pathlib import Path
from collections import defaultdict

PROMPTS={
 'restitution':lambda r:f"A rigid ball falls onto a platform and has {r['condition']} restitution.",
 'friction':lambda r:f"A rectangular brick slides on a flat surface with {r['condition']} friction.",
 'deformation':lambda r:f"A deformable elastic ball falls onto a surface with {r['condition']} stiffness.",
 'force':lambda r:f"A brick is pushed with {r['condition']} force toward the {r['direction']}.",
}
def safe(s): return s.replace(':','_')
def main():
 import torch
 from diffusers import WanPipeline
 from diffusers.utils import export_to_video
 root=Path('video_physical'); out=root/'results/property_base_vs_lora'; out.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(x) for x in (root/'data/phyco_benchmark/manifests/benchmark_selection.jsonl').read_text().splitlines() if x]
 cells=defaultdict(list)
 for r in rows: cells[(r['category'],r['condition'],r.get('direction'))].append(r)
 selected=[sorted(v,key=lambda r:r['sample_id'])[0] for _,v in sorted(cells.items())]
 neg='blurry, distorted, scene cut, extra objects, people, text, teleportation'
 pipe=WanPipeline.from_pretrained('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers',torch_dtype=torch.bfloat16).to('cuda')
 for method in ('base','lora'):
  loaded=None
  for i,r in enumerate(selected):
   category=r['category']; label=f"{category}_{r['condition']}_{r.get('direction','na')}"; d=out/category/label; d.mkdir(parents=True,exist_ok=True); target=d/f'{method}.mp4'
   if target.exists(): continue
   if method=='lora' and loaded!=category:
    if loaded is not None: pipe.unload_lora_weights()
    pipe.load_lora_weights(str(root/'adapters_properties'/category)); loaded=category
   prompt=PROMPTS[category](r); seed=150000+i
   frames=pipe(prompt=prompt,negative_prompt=neg,height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.0,generator=torch.Generator('cuda').manual_seed(seed)).frames[0]
   export_to_video(frames,str(target),fps=12)
   (d/'comparison.json').write_text(json.dumps({**r,'prompt':prompt,'seed':seed,'base':'base.mp4','lora':'lora.mp4','num_frames':97,'fps':12},indent=2)+'\n')
   print(json.dumps({'method':method,'cell':label,'done':i+1,'total':len(selected)}),flush=True)
if __name__=='__main__': main()
