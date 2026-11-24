"""Matched Base/fixed/parameterized composition prompt suite."""
import json
from pathlib import Path
SUITE=[
 ('restitution_low','A rigid ball falls onto a platform with low restitution and barely rebounds.'),
 ('restitution_high','A rigid ball falls onto a platform with high restitution and rebounds high.'),
 ('friction_low','A rectangular brick slides far across a smooth flat surface with low friction.'),
 ('friction_high','A rectangular brick slides a short distance across a rough flat surface with high friction.'),
 ('force_left','A brick is pushed strongly toward the left across a flat surface.'),
 ('force_right','A brick is pushed strongly toward the right across a flat surface.'),
 ('deformation_soft','A soft elastic ball falls onto a platform, visibly deforms on impact, then recovers.'),
 ('deformation_stiff','A stiff elastic ball falls onto a platform with little deformation.'),
]
def main():
 import torch
 from diffusers import WanPipeline
 from diffusers.utils import export_to_video
 root=Path('video_physical'); out=root/'results/composition_prompt_suite'; out.mkdir(parents=True,exist_ok=True)
 pipe=WanPipeline.from_pretrained('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers',torch_dtype=torch.bfloat16).to('cuda'); names=['restitution','friction','force','deformation']
 for method in ('base','fixed','parameterized'):
  if method!='base':
   for n in names: pipe.load_lora_weights(str(root/'adapters_properties'/n),adapter_name=n)
   weights=[.5]*4 if method=='fixed' else [1/(1+.25+.5625+1.5625)**.5,.5/(1+.25+.5625+1.5625)**.5,.75/(1+.25+.5625+1.5625)**.5,1.25/(1+.25+.5625+1.5625)**.5]
   pipe.set_adapters(names,adapter_weights=weights)
  for i,(label,prompt) in enumerate(SUITE):
   d=out/label; d.mkdir(parents=True,exist_ok=True); f=d/f'{method}.mp4'
   if not f.exists(): export_to_video(pipe(prompt=prompt,height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.,generator=torch.Generator('cuda').manual_seed(180000+i)).frames[0],str(f),fps=12)
   (d/'spec.json').write_text(json.dumps({'label':label,'prompt':prompt,'seed':180000+i,'frames':97,'fps':12},indent=2)+'\n')
  if method!='base': pipe.unload_lora_weights()
if __name__=='__main__': main()
