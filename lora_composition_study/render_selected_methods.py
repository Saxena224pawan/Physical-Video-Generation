"""Render one held-out control cell with selected 1.3B composition methods."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from .methods.router import route
ROOT=Path('video_physical/lora_composition_study')

def cells(manifest):
 rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]; out=[]; seen=set()
 for row in rows:
  k=(row['force_band'],row['friction_band'],row['restitution_band'],row['direction'])
  if k not in seen: out.append(row); seen.add(k)
 return out

def weights(summary):
 data=json.loads(summary.read_text()); return data.get('selected_weights') or data.get('selected',{}).get('normalized_weights') or {}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--index',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))); p.add_argument('--output',type=Path,default=ROOT/'runs/wan22_1_3b/a100_replica/test_renders_v1'); a=p.parse_args()
 rows=cells(ROOT/'data/composition_v1/manifests/test.jsonl'); row=rows[a.index]
 import torch
 from diffusers import WanPipeline
 from diffusers.utils import export_to_video
 base='/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers'; ar=ROOT/'adapters/wan22_1_3b'; runs=ROOT/'runs/wan22_1_3b/a100_replica'
 pipe=WanPipeline.from_pretrained(base,torch_dtype=torch.bfloat16).to('cuda')
 for name in ('force','friction','restitution'): pipe.load_lora_weights(str(ar/name),adapter_name=name)
 fused={'ties':runs/'ties/fused_adapter','dare_ties':runs/'dare_ties/fused_adapter','ziplora':runs/'ziplora/fused_pair_force_friction'}
 for name,path in fused.items(): pipe.load_lora_weights(str(path),adapter_name=name)
 lh=weights(runs/'lorahub/selected_weights.json')
 zr_raw=weights(runs/'ziplora_plus_restitution/method_summary.json'); zr={'ziplora':zr_raw.get('ziplora_force_friction',0.0),'restitution':zr_raw.get('restitution',0.0)}
 methods={'base':None,'task_arithmetic':{'force':1/3**.5,'friction':1/3**.5,'restitution':1/3**.5},'lorahub':lh,'ties':{'ties':1.},'dare_ties':{'dare_ties':1.},'ziplora_force_friction':{'ziplora':1.},'ziplora_plus_restitution':zr}
 active,raw,rw=route({'force':row['force_band'],'friction':row['friction_band'],'restitution':row['restitution_band']},.5); methods['router']=rw
 case=f"{a.index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"; out=a.output/case; out.mkdir(parents=True,exist_ok=True)
 for method,w in methods.items():
  target=out/f'{method}.mp4'
  if target.exists(): continue
  if w:
   names=tuple(k for k,v in w.items() if v>0); pipe.set_adapters(names,adapter_weights=[w[n] for n in names])
  else: pipe.disable_lora()
  frames=pipe(prompt=row['caption'],height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.,generator=torch.Generator('cuda').manual_seed(760000+a.index)).frames[0]
  export_to_video(frames,str(target),fps=12)
  (out/f'{method}.json').write_text(json.dumps({'method':method,'sample_id':row['sample_id'],'prompt':row['caption'],'conditions':{k:row[k] for k in ('force_band','friction_band','restitution_band','direction')},'seed':760000+a.index,'weights':w,'frames':97,'fps':12,'base_id':'wan22_1_3b'},indent=2)+'\n')
if __name__=='__main__': main()
