"""Generate matched Base-Wan and action-LoRA videos for held-out PhyCo clips."""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,default=Path('video_physical/data/phyco_pilot/manifests/training_manifest.jsonl')); p.add_argument('--output-root',type=Path,default=Path('video_physical/results/heldout_base_vs_lora')); p.add_argument('--model-dir',type=Path,default=Path('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers')); p.add_argument('--per-action',type=int,default=4); a=p.parse_args()
    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    entries=[json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    selected=[]
    for action in ('gravity','bounce'):
        selected += [x for x in entries if x['split']==action][-a.per_action:]
    a.output_root.mkdir(parents=True,exist_ok=True); negative='blurry, distorted, scene cut, extra objects, people, text, teleportation'
    for method in ('base','lora'):
        pipe=WanPipeline.from_pretrained(str(a.model_dir),torch_dtype=torch.bfloat16).to('cuda')
        if method=='lora':
            # Adapter is selected per action below; unload between actions.
            loaded=None
        for index,e in enumerate(selected):
            action=e['split']; sample=e['sample_id'].replace(':','_'); d=a.output_root/action/sample; d.mkdir(parents=True,exist_ok=True); out=d/f'{method}.mp4'
            if out.is_file(): continue
            if method=='lora':
                adapter=Path('video_physical/adapters')/action
                if loaded != action:
                    if loaded is not None: pipe.unload_lora_weights()
                    pipe.load_lora_weights(str(adapter)); loaded=action
            prompt=Path(e['caption']).read_text().strip(); seed=92000+index
            frames=pipe(prompt=prompt,negative_prompt=negative,height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.0,generator=torch.Generator('cuda').manual_seed(seed)).frames[0]
            export_to_video(frames,str(out),fps=12)
            (d/'comparison.json').write_text(json.dumps({'sample_id':e['sample_id'],'action':action,'prompt':prompt,'seed':seed,'ground_truth':e['video'],'base':'base.mp4','lora':'lora.mp4'},indent=2)+'\n')
            print(json.dumps({'method':method,'completed':index+1,'total':len(selected),'sample_id':e['sample_id']}),flush=True)
        del pipe; torch.cuda.empty_cache()
if __name__=='__main__': main()
