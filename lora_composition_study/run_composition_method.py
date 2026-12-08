"""Validation-only selector/materializer for five 1.3B LoRA composition branches."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file
from video_physical.wan_lora_train import read_video
from .contract import validate_adapter_set, l2_normalize
from .methods.lorahub import select as lorahub_select
from .methods.ties import merge as ties_merge
from .methods.ziplora import fuse_pair
from .methods.router import route
from .methods.knots import merge as knots_merge
from .methods.cat_soup import compose as cat_compose
from .a14b_v1_safety import flow_inputs, high_noise_sigma, sha256, verify_checkpoint_manifest

ROOT=Path('video_physical/lora_composition_study')
EXPERTS=('force','friction','restitution')
BASES={'wan22_1_3b':Path('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers'),'wan22_t2v_a14b':Path('/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers')}

def records(path:Path, limit:int):
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    # Split manifests deliberately contain only immutable metadata. Join the
    # converted MP4 path by sample ID; never derive it from validation/test data.
    clips=ROOT/'data/composition_v1/manifests/composition_clips.jsonl'
    video_by_id={x['sample_id']:x['video'] for x in (json.loads(line) for line in clips.read_text().splitlines() if line.strip())}
    result=[]; seen=set()
    for row in rows:
        if row['sample_id'] not in video_by_id: raise KeyError(f"No converted video for {row['sample_id']}")
        key=(row['force_band'],row['friction_band'],row['restitution_band'],row['direction'])
        if key not in seen:
            result.append(row | {'video':video_by_id[row['sample_id']]}); seen.add(key)
        if len(result)==limit: break
    return result

def diverse_validation_records(path:Path, limit:int):
    """Select only the new held-out validation pool-table clips, never test."""
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if not rows or any(row.get('split')!='validation' for row in rows):
        raise ValueError('New validation manifest must contain only validation records')
    result=[]
    for row in rows:
        if row.get('scenario')!='pool_table_force': continue
        bands=row.get('bands',{})
        if any(bands.get(k) not in ('low','mid','high') for k in EXPERTS): continue
        if not row.get('video') or not row.get('direction_image'): continue
        direction=row['direction_image']
        caption=(f'A pool table scene. An applied {bands["force"]} force points {direction}. '
                 f'The surface friction is {bands["friction"]} and restitution is {bands["restitution"]}.')
        result.append(row | {'caption':caption,'force_band':bands['force'],
            'friction_band':bands['friction'],'restitution_band':bands['restitution'],'direction':direction})
        if len(result)>=limit: break
    if not result: raise ValueError('No eligible new pool-table validation records')
    return result

def setup(adapter_root:Path, base_id:str):
    from diffusers import WanPipeline
    if base_id not in BASES: raise ValueError(f'Unknown base: {base_id}')
    adapters={name:adapter_root/name for name in EXPERTS}
    provenance=validate_adapter_set(adapters,base_id)
    pipe=WanPipeline.from_pretrained(str(BASES[base_id]),torch_dtype=torch.bfloat16)
    if base_id == 'wan22_t2v_a14b':
        pipe.transformer.to('cuda'); pipe.vae.to('cpu'); pipe.text_encoder.to('cpu')
    else:
        pipe.to('cuda')
    for name,path in adapters.items(): pipe.load_lora_weights(str(path),adapter_name=name)
    return pipe,provenance

def cache_validation(pipe, rows, frames=97):
    cached=[]
    total = len(rows)
    print(f"[cache] starting immutable validation cache: {total} videos", flush=True)
    with torch.no_grad():
        for i,row in enumerate(rows):
            label = f"{i + 1:02d}/{total:02d} sample_id={row['sample_id']}"
            print(f"[cache {label}] decoding {row['video']}", flush=True)
            video=read_video(row['video'],256,448,frames).to('cuda',dtype=torch.bfloat16)
            print(f"[cache {label}] decoded; encoding video and prompt", flush=True)
            pipe.vae.to('cuda'); pipe.text_encoder.to('cuda')
            if pipe.config.boundary_ratio is not None:
                latent_gen=torch.Generator('cuda').manual_seed(810000+i)
                lat=pipe.vae.encode(video).latent_dist.sample(generator=latent_gen)
            else:
                lat=pipe.vae.encode(video).latent_dist.sample()
            mean=torch.tensor(pipe.vae.config.latents_mean,device='cuda',dtype=lat.dtype).view(1,-1,1,1,1)
            std=torch.tensor(pipe.vae.config.latents_std,device='cuda',dtype=lat.dtype).view(1,-1,1,1,1)
            lat=(lat-mean)/std
            prompt,_=pipe.encode_prompt(row['caption'],do_classifier_free_guidance=False,device='cuda',dtype=torch.bfloat16)
            gen=torch.Generator('cuda').manual_seed(910000+i)
            noise=torch.randn(lat.shape,generator=gen,device='cuda',dtype=lat.dtype)
            if pipe.config.boundary_ratio is not None:
                if pipe.transformer_2 is None: raise ValueError('Two-stage model has no low-noise transformer')
                sigma=high_noise_sigma(i,total,pipe.config.boundary_ratio)
                noisy,target,time=flow_inputs(lat,noise,sigma,pipe.scheduler.config.num_train_timesteps)
                timestep=torch.tensor([time],device='cuda',dtype=torch.float32)
            else:
                timestep=torch.tensor([(i*7919) % pipe.scheduler.config.num_train_timesteps],device='cuda').long()
                noisy=pipe.scheduler.add_noise(lat,noise,timestep); target=noise-lat
            cached.append((row,noisy.cpu(),target.cpu(),prompt.cpu(),timestep.cpu()))
            pipe.vae.to('cpu'); pipe.text_encoder.to('cpu'); torch.cuda.empty_cache()
            print(f"[cache {label}] cached ({i + 1}/{total})", flush=True)
    pipe.vae.to('cpu'); pipe.text_encoder.to('cpu'); torch.cuda.empty_cache()
    print(f"[cache] complete: {len(cached)} videos", flush=True)
    return cached

def loss_for(pipe, cached, names, weights, label="validation"):
    # `disable_lora()` persists in PEFT. Selecting weights alone does not turn
    # adapters back on, so every non-base condition must explicitly re-enable.
    pipe.enable_lora()
    pipe.set_adapters(tuple(names),adapter_weights=[weights[x] for x in names])
    losses=[]
    total = len(cached)
    print(f"[{label}] evaluating {total} cached videos with adapters={','.join(names)}", flush=True)
    with torch.no_grad():
        for i,(row,noisy,target,prompt,t) in enumerate(cached):
            print(f"[{label} {i + 1:02d}/{total:02d}] sample_id={row['sample_id']} transformer pass", flush=True)
            pred=pipe.transformer(hidden_states=noisy.to('cuda'),timestep=t.to('cuda'),encoder_hidden_states=prompt.to('cuda'),return_dict=False)[0]
            loss=torch.nn.functional.mse_loss(pred.float(),target.to('cuda').float()).item()
            losses.append(loss)
            print(f"[{label} {i + 1:02d}/{total:02d}] mse={loss:.8f}", flush=True)
    return sum(losses)/len(losses)

def fused_loss(pipe,cached,path):
    print(f"[fused] loading candidate adapter {path}", flush=True)
    pipe.unload_lora_weights(); pipe.load_lora_weights(str(path),adapter_name='fused')
    return loss_for(pipe,cached,('fused',),{'fused':1.0},label=f"fused:{path.name}")

def masks(path:Path, scalar:float):
    data=load_file(str(path/'pytorch_lora_weights.safetensors'))
    return {k:torch.full_like(v,scalar) for k,v in data.items()}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base-manifest',type=Path,default=ROOT/'runs/wan22_t2v_a14b/evaluation_v1_repaired_diagnostic/base_checkpoint_manifest.json'); p.add_argument('--method',choices=['task_arithmetic','lorahub','ties','dare_ties','ziplora','router','knots_ties','knots_dare_ties','cat_soup'],required=True); p.add_argument('--base-id',choices=tuple(BASES),default='wan22_1_3b'); p.add_argument('--adapter-root',type=Path,default=None,help='directory containing force/friction/restitution adapters; defaults to immutable independent experts'); p.add_argument('--validation-limit',type=int,default=24); p.add_argument('--knots-basis-ranks',type=int,nargs='+',default=(16,32,48),help='validation-only KnOTS shared-basis ranks'); p.add_argument('--knots-densities',type=float,nargs='+',default=(.25,.5,.75),help='validation-only KnOTS TIES densities'); p.add_argument('--output',type=Path,required=True); p.add_argument('--diverse-validation-manifest',type=Path,default=None); p.add_argument('--frames',type=int,default=97); a=p.parse_args()
    if a.validation_limit < 1 or a.frames < 1 or (a.frames-1)%4: p.error('invalid validation limit or frame count')
    if a.base_id == 'wan22_t2v_a14b' and a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite an existing A14B selection: {a.output}')
    base_manifest_sha = None
    if a.base_id == 'wan22_t2v_a14b':
        if not a.base_manifest.is_file(): raise FileNotFoundError(f'Create A14B base checkpoint manifest: {a.base_manifest}')
        verify_checkpoint_manifest(BASES[a.base_id], json.loads(a.base_manifest.read_text()))
        base_manifest_sha = sha256(a.base_manifest)
    adapters=a.adapter_root or ROOT/'adapters'/a.base_id
    rows=diverse_validation_records(a.diverse_validation_manifest,a.validation_limit) if a.diverse_validation_manifest else records(ROOT/'data/composition_v1/manifests/validation.jsonl',a.validation_limit)
    print(f"[setup] base={a.base_id} method={a.method} validation_cases={len(rows)}", flush=True)
    pipe,prov=setup(adapters,a.base_id)
    print("[setup] pipeline and independent experts loaded", flush=True)
    cached=cache_validation(pipe,rows,a.frames)
    a.output.mkdir(parents=True,exist_ok=True)
    print(f"[setup] cache complete; writing candidates under {a.output}", flush=True)
    meta={'method':a.method,'base_id':a.base_id,'selection_split':'validation','validation_case_count':len(rows),'validation_manifest':str(a.diverse_validation_manifest) if a.diverse_validation_manifest else 'composition_v1', 'validation_sample_ids':[r['sample_id'] for r in rows], 'frames':a.frames,'provenance':prov, 'base_manifest_sha256':base_manifest_sha, 'selection_objective': ('high_noise_flow_v1_seeded' if a.base_id == 'wan22_t2v_a14b' else 'legacy_scheduler'), 'scope': 'diagnostic; expert training objective remains unverified'}
    if a.method=='task_arithmetic':
        weights=l2_normalize({name:1.0 for name in EXPERTS})
        meta['selected_weights']=weights
        meta['weight_selection']='fixed equal L2-normalized weights; not tuned'
        meta['validation_loss']=loss_for(pipe,cached,EXPERTS,weights,label='task_arithmetic')
    elif a.method=='lorahub':
        def score(w): return loss_for(pipe,cached,EXPERTS,w)
        weights=lorahub_select(EXPERTS,score,a.output/'selected_weights.json',l1=.01,step=.5)
        meta['selected_weights']=weights
    elif a.method in ('ties','dare_ties'):
        variants=[.25,.5,.75]; scored=[]
        for density in variants:
            candidate=a.output/f'candidate_density_{density}'
            audit=ties_merge([adapters/x for x in EXPERTS],candidate,density=density,dare_drop=(.2 if a.method=='dare_ties' else 0.),seed=42)
            scored.append({'density':density,'validation_loss':fused_loss(pipe,cached,candidate),'path':str(candidate),'audit':audit})
        best=min(scored,key=lambda x:x['validation_loss']); final=a.output/'fused_adapter'; shutil.copytree(best['path'],final,dirs_exist_ok=True); meta['candidates']=scored; meta['selected']=best
    elif a.method in ('knots_ties','knots_dare_ties'):
        # Both subspace dimensionality and trimming are selected only on the
        # immutable validation subset; the test set is never read in this CLI.
        scored=[]
        for basis_rank in a.knots_basis_ranks:
            for density in a.knots_densities:
                candidate=a.output/f'candidate_basis_{basis_rank}_density_{density}'
                print(f"[knots] merging basis_rank={basis_rank} density={density}", flush=True)
                audit=knots_merge([adapters/x for x in EXPERTS],candidate,density=density,dare_drop=(.2 if a.method=='knots_dare_ties' else 0.),basis_rank=basis_rank,rank=16,seed=42)
                validation_loss=fused_loss(pipe,cached,candidate)
                print(f"[knots] completed basis_rank={basis_rank} density={density} validation_loss={validation_loss:.8f}", flush=True)
                scored.append({'basis_rank':basis_rank,'density':density,'validation_loss':validation_loss,'path':str(candidate),'audit':audit})
        best=min(scored,key=lambda x:x['validation_loss']); final=a.output/'fused_adapter'; shutil.copytree(best['path'],final,dirs_exist_ok=True); meta['candidates']=scored; meta['selected']=best
    elif a.method == 'cat_soup':
        # Reuse the validation-only coefficient search, then materialise the
        # exact rank-preserving factor concatenation for fair fused inference.
        def score(weights):
            candidate=a.output/'candidate_runtime'
            cat_compose({name: adapters/name for name in EXPERTS},weights,candidate)
            return fused_loss(pipe,cached,candidate)
        weights=lorahub_select(EXPERTS,score,a.output/'selected_weights.json',l1=.01,step=.5)
        final=a.output/'fused_adapter'; audit=cat_compose({name: adapters/name for name in EXPERTS},weights,final)
        meta['selected_weights']=weights; meta['fused_rank']=sum(load_file(str(adapters/x/'pytorch_lora_weights.safetensors'))[next(k for k in load_file(str(adapters/x/'pytorch_lora_weights.safetensors')) if 'lora_A' in k)].shape[0] for x in EXPERTS); meta['audit']=audit
    elif a.method=='ziplora':
        # Faithful scope: a pair only. Validation selects scalar complementary masks.
        scored=[]
        for alpha in (.25,.5,.75):
            candidate=a.output/f'pair_force_friction_mask_{alpha}'
            fuse_pair(adapters/'force',adapters/'friction',candidate,masks(adapters/'force',alpha),masks(adapters/'friction',1-alpha))
            scored.append({'force_mask':alpha,'friction_mask':1-alpha,'validation_loss':fused_loss(pipe,cached,candidate),'path':str(candidate)})
        best=min(scored,key=lambda x:x['validation_loss']); final=a.output/'fused_pair_force_friction'; shutil.copytree(best['path'],final,dirs_exist_ok=True); meta['pair']= ['force','friction']; meta['candidates']=scored; meta['selected']=best
    else:
        scored=[]
        for temp in (.5,1.,2.):
            vals=[]
            for row,noisy,target,prompt,t in cached:
                names,_,weights=route({'force':row['force_band'],'friction':row['friction_band'],'restitution':row['restitution_band']},temp)
                pipe.enable_lora()
                pipe.set_adapters(names,adapter_weights=[weights[x] for x in names])
                with torch.no_grad():
                    pred=pipe.transformer(hidden_states=noisy.to('cuda'),timestep=t.to('cuda'),encoder_hidden_states=prompt.to('cuda'),return_dict=False)[0]
                    vals.append(torch.nn.functional.mse_loss(pred.float(),target.to('cuda').float()).item())
            scored.append({'temperature':temp,'validation_loss':sum(vals)/len(vals)})
        meta['candidates']=scored; meta['selected']=min(scored,key=lambda x:x['validation_loss'])
    if a.base_id == 'wan22_t2v_a14b':
        meta['selection_code_sha256'] = sha256(Path(__file__))
        final = a.output / ('fused_pair_force_friction' if a.method == 'ziplora' else 'fused_adapter')
        if (final/'pytorch_lora_weights.safetensors').is_file(): meta['output_adapter_sha256'] = sha256(final/'pytorch_lora_weights.safetensors')
        if (a.output/'selected_weights.json').is_file(): meta['selected_weights_sha256'] = sha256(a.output/'selected_weights.json')
    (a.output/'method_summary.json').write_text(json.dumps(meta,indent=2,default=str)+'\n')
if __name__=='__main__': main()
