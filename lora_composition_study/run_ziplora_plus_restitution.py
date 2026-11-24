"""Validation-select a ZipLoRA Force+Friction pair plus Restitution adapter."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from video_physical.lora_composition_study.run_composition_method import records, cache_validation, loss_for

ROOT=Path('video_physical/lora_composition_study')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base-id',choices=('wan22_1_3b','wan22_t2v_a14b'),default='wan22_1_3b'); p.add_argument('--zip-run',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--validation-limit',type=int,default=24); a=p.parse_args()
    pair=a.zip_run/'fused_pair_force_friction'
    rest=ROOT/'adapters'/a.base_id/'restitution'
    if not (pair/'pytorch_lora_weights.safetensors').is_file(): raise FileNotFoundError(f'Missing completed ZipLoRA pair: {pair}')
    if not (rest/'pytorch_lora_weights.safetensors').is_file(): raise FileNotFoundError(f'Missing Restitution expert: {rest}')
    from diffusers import WanPipeline
    base={'wan22_1_3b':'/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers','wan22_t2v_a14b':'/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers'}[a.base_id]
    pipe=WanPipeline.from_pretrained(base,torch_dtype=torch.bfloat16)
    if a.base_id == 'wan22_t2v_a14b': pipe.transformer.to('cuda'); pipe.vae.to('cpu'); pipe.text_encoder.to('cpu')
    else: pipe.to('cuda')
    # Cache validation latents/prompts before replacing adapters.
    cached=cache_validation(pipe,records(ROOT/'data/composition_v1/manifests/validation.jsonl',a.validation_limit))
    pipe.load_lora_weights(str(pair),adapter_name='ziplora_force_friction')
    pipe.load_lora_weights(str(rest),adapter_name='restitution')
    candidates=[]
    for raw_rest in (.25,.5,.75,1.):
        raw={'ziplora_force_friction':1.,'restitution':raw_rest}
        norm=sum(v*v for v in raw.values())**.5; weights={k:v/norm for k,v in raw.items()}
        candidates.append({'raw_weights':raw,'normalized_weights':weights,'validation_loss':loss_for(pipe,cached,tuple(weights),weights)})
    best=min(candidates,key=lambda x:x['validation_loss'])
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'method_summary.json').write_text(json.dumps({'method':'ziplora_force_friction_plus_restitution','base_id':a.base_id,'selection_split':'validation','validation_case_count':len(cached),'pair_adapter':str(pair),'restitution_adapter':str(rest),'candidates':candidates,'selected':best},indent=2)+'\n')
if __name__=='__main__': main()
