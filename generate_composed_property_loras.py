"""Generate fixed-normalized and parameterized compositions of four LoRAs."""
import argparse,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser(); p.add_argument('--mode',choices=('fixed','parameterized'),required=True); p.add_argument('--weights',default='1,1,1,1'); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 import torch
 from diffusers import WanPipeline
 from diffusers.utils import export_to_video
 names=['restitution','friction','force','deformation']; raw=[float(x) for x in a.weights.split(',')]
 if len(raw)!=4: raise ValueError('--weights must be restitution,friction,force,deformation')
 # Fixed composition: equal L2-normalized coefficients. Parameterized: normalize
 # a user supplied vector so composition scale is comparable across sweeps.
 norm=sum(x*x for x in raw)**.5
 weights=[x/norm for x in raw] if norm else [0.0]*4
 if a.mode=='fixed': weights=[0.5]*4
 pipe=WanPipeline.from_pretrained('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers',torch_dtype=torch.bfloat16).to('cuda')
 root=Path('video_physical/adapters_properties')
 for name in names: pipe.load_lora_weights(str(root/name),adapter_name=name)
 pipe.set_adapters(names,adapter_weights=weights)
 prompt='A soft elastic ball is pushed across a rough flat surface, strikes a platform, deforms, and rebounds naturally.'
 frames=pipe(prompt=prompt,negative_prompt='blurry, distorted, scene cut, extra objects, people, text, teleportation',height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.0,generator=torch.Generator('cuda').manual_seed(170001)).frames[0]
 a.output.parent.mkdir(parents=True,exist_ok=True); export_to_video(frames,str(a.output),fps=12)
 a.output.with_suffix('.json').write_text(json.dumps({'mode':a.mode,'adapter_order':names,'normalized_weights':weights,'prompt':prompt,'seed':170001,'frames':97,'fps':12},indent=2)+'\n')
if __name__=='__main__': main()
