"""Render V2 step-1500 merges on the frozen V1 matched prompt/seed suite."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .contract import validate_adapter_set
from .methods.router import route
from .render_comparison_v2 import cells
from .run_composition_method import BASES

ROOT=Path('/home/vault/v123be/v123be36/video_physical/composition_v2_diverse')
ADAPTERS=ROOT/'adapters/wan22_t2v_a14b'
MERGES=ROOT/'merges/wan22_t2v_a14b'
OUTPUT=ROOT/'renders_v1_matched_1500'
EXPERTS=('force','friction','restitution')
METHODS=('task_arithmetic','lorahub','router','ties','dare_ties','ziplora','cat_soup','knots_ties','knots_dare_ties')
EXPERT_HASHES={
 'force':'8bb3c62baa3bc3de60870a48222e5d3d5267cfc2fde83d9105605e0a7c583a6e',
 'friction':'6316aab4d5cafde76d813acb2595fcf5144c83be41326f47f90f75456c974b3e',
 'restitution':'6e5447fece80c171ab2c4c55ed878c335e2815d32015d44040ec2a4335ed6d09',
}
SUMMARY_HASHES={
 'task_arithmetic':'e65268da274834432dfbb998ffaa6333de8ad3e2b03c985671fd423a921eeb71',
 'lorahub':'9334f25cc5abce3b71762db1815728dcf9f48219b88f93cc452bdc601892f5af',
 'router':'8b0b5200b7fb0e27392d23d68f6a3f9d1e8b6f5e343daafb9b7d172982e8bc52',
 'ties':'1bc3b224cc8ce8dd51297528ab472e5bf5ae2bf54fb6401873d57eec1877254d',
 'dare_ties':'084e36896ea9b7387dd6725f0389dced6048ccbc79f36b75dd9c88a9d5d5ad44',
 'ziplora':'fdcb200477f9035d27e79172d4ea18d428512f539249d2a7f5d514d78c0de8c8',
 'cat_soup':'0cd1ea8bb0a29354ac8593c18411b3474129a6f5bbb65621bc4f7c845fbd81f1',
}
FUSED_HASHES={
 'ties':'095a4817ea38003d0cd2eb7f8802b96941052c02628a92705af21e96ee9a71c9',
 'dare_ties':'15426f92ad6aaf0ff392857973d33a8ad9d64e4fc1712c9ddf1f42dd15fe43cd',
 'ziplora':'46dcecd0cc8f7741f6e23aff0f71c16efeecffa74883ef15a1cdfca89c67f2cc',
 'cat_soup':'f73a580e5ff06d094f52b2993718acd15cfeef824e1299a7011f512bfb13cab9',
}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def method_config(method, provenance):
    if method not in METHODS: raise ValueError('unknown method')
    directory=MERGES/(f'{method}_selected_sharded_v3' if method.startswith('knots_') else method)
    summary_path=directory/'method_summary.json'
    if method in SUMMARY_HASHES and digest(summary_path)!=SUMMARY_HASHES[method]:
        raise ValueError(f'{method} selection summary changed since scheduling')
    summary=json.loads(summary_path.read_text())
    if summary.get('method')!=method or summary.get('selection_split')!='validation': raise ValueError('invalid method summary')
    source=summary
    if method.startswith('knots_'): source=json.loads(Path(summary['selected']['grid_summary']).read_text())
    actual=source['provenance']['adapters']
    for name in EXPERTS:
        if actual[name]['sha256']!=provenance['adapters'][name]['sha256']:
            raise ValueError(f'{method} was selected using a different {name} adapter')
    if method in ('task_arithmetic','lorahub','router'):
        return summary_path,summary,{n:ADAPTERS/n for n in EXPERTS}
    adapter=directory/('fused_pair_force_friction' if method=='ziplora' else 'fused_adapter')
    if not (adapter/'pytorch_lora_weights.safetensors').is_file(): raise FileNotFoundError(adapter)
    weight_hash=digest(adapter/'pytorch_lora_weights.safetensors')
    if method in FUSED_HASHES and weight_hash!=FUSED_HASHES[method]:
        raise ValueError(f'{method} fused adapter changed since scheduling')
    if method.startswith('knots_'):
        selected=Path(summary['selected']['fused_adapter'])/'pytorch_lora_weights.safetensors'
        if weight_hash!=digest(selected): raise ValueError('selected KnOTS adapter differs from validated candidate')
    return summary_path,summary,{'fused':adapter}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--seed-index',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')))
    p.add_argument('--max-cases',type=int,default=None); a=p.parse_args()
    if not 0<=a.seed_index<8: p.error('seed index must be 0..7')
    if a.max_cases is not None and not 1<=a.max_cases<=32: p.error('max cases must be between 1 and 32')
    prov=validate_adapter_set({n:ADAPTERS/n for n in EXPERTS},'wan22_t2v_a14b')
    for name in EXPERTS:
        meta=prov['adapters'][name]['run']
        if meta.get('steps')!=1500 or meta.get('frames')!=49 or prov['adapters'][name]['sha256']!=EXPERT_HASHES[name]:
            raise ValueError(f'wrong or changed 1500-step expert checkpoint: {name}')
    summary_path,summary,adapters=method_config(a.method,prov)
    adapter_hash={name:digest(path/'pytorch_lora_weights.safetensors') for name,path in adapters.items()}
    summary_hash=digest(summary_path); seed=861000+a.seed_index
    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    from .preflight_videos import validate_clip
    pipe=WanPipeline.from_pretrained(str(BASES['wan22_t2v_a14b']),torch_dtype=torch.bfloat16)
    for name,path in adapters.items(): pipe.load_lora_weights(str(path),adapter_name=name)
    pipe.enable_model_cpu_offload(device='cuda'); pipe.enable_lora()
    rows=cells()
    if a.max_cases is not None: rows=rows[:a.max_cases]
    for i,row in enumerate(rows):
        if a.method=='router':
            _,_,weights=route({'force':row['force_band'],'friction':row['friction_band'],'restitution':row['restitution_band']},float(summary['selected']['temperature']))
        elif a.method in ('task_arithmetic','lorahub'): weights=summary['selected_weights']
        else: weights={'fused':1.0}
        names=tuple(n for n,v in weights.items() if v>0)
        if not names: raise ValueError('empty adapter selection')
        pipe.set_adapters(names,adapter_weights=[float(weights[n]) for n in names])
        case=f"{i:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
        dest=OUTPUT/a.method/f'seed_{a.seed_index:02d}'/case; dest.mkdir(parents=True,exist_ok=True)
        target=dest/'video.mp4'; metadata=dest/'video.json'
        if target.exists() or metadata.exists():
            if target.is_file() and metadata.is_file():
                saved=json.loads(metadata.read_text())
                if saved.get('video_sha256')==digest(target) and saved.get('adapter_sha256')==adapter_hash and saved.get('method_summary_sha256')==summary_hash and validate_clip(target,97,2)['ok']:
                    print(f'already complete {a.method} seed={a.seed_index} cell={i}',flush=True); continue
            raise RuntimeError(f'output incomplete or incompatible: {dest}')
        print(f'render start {a.method} seed={a.seed_index} cell={i}',flush=True)
        frames=pipe(prompt=row['caption'],height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.0,
                    generator=torch.Generator('cuda').manual_seed(seed)).frames[0]
        temp=dest/'.render_in_progress.mp4'
        if temp.exists(): raise FileExistsError(temp)
        export_to_video(frames,str(temp),fps=12)
        if not validate_clip(temp,97,2)['ok']: raise ValueError(f'failed decode: {temp}')
        sha=digest(temp); temp.rename(target)
        metadata.write_text(json.dumps({'method':a.method,'dataset':'composition_v2_diverse',
          'expert_checkpoint_steps':1500,'base_id':'wan22_t2v_a14b','prompt_dataset':'composition_v1_heldout',
          'sample_id':row['sample_id'],'prompt':row['caption'],
          'conditions':{k:row[k] for k in ('force_band','friction_band','restitution_band','direction')},
          'seed':seed,'seed_index':a.seed_index,'cell_index':i,'frames':97,'fps':12,'height':256,'width':448,
          'weights':weights,'adapter_sha256':adapter_hash,'method_summary':str(summary_path),
          'method_summary_sha256':summary_hash,'video_sha256':sha,
          'training_frame_caveat':'experts trained on 49 frames; 97-frame generation for matching baseline'},indent=2)+'\n')
        print(f'render complete {a.method} seed={a.seed_index} cell={i}',flush=True)


if __name__=='__main__': main()
