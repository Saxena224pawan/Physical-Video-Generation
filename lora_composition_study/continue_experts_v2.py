"""Warm-start V2 independent LoRAs with balanced, reproducible sampling."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from video_physical.wan_lora_train import read_video, save_validated_lora, validate_preflight


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


class BalancedSampler:
    """Round-robin scenarios; independently shuffled complete cycles within each."""
    def __init__(self, records, seed):
        self.groups=defaultdict(list)
        for r in records: self.groups[r['scenario']].append(r)
        self.names=sorted(self.groups)
        if not self.names or any(not self.groups[n] for n in self.names): raise ValueError('empty scenario')
        self.rng=random.Random(seed); self.orders={}; self.pos={n:0 for n in self.names}; self.step=0
        for name in self.names: self._reshuffle(name)
    def _reshuffle(self,name):
        self.orders[name]=list(range(len(self.groups[name]))); self.rng.shuffle(self.orders[name]); self.pos[name]=0
    def next(self):
        name=self.names[self.step % len(self.names)]; self.step+=1
        if self.pos[name]>=len(self.orders[name]): self._reshuffle(name)
        index=self.orders[name][self.pos[name]]; self.pos[name]+=1
        return self.groups[name][index]
    def state(self):
        return {'names':self.names,'orders':self.orders,'pos':self.pos,'step':self.step,'rng_state':self.rng.getstate()}


def load_lora_exact(transformer, weight_path):
    """Copy every serialized LoRA factor into exactly matching live PEFT parameters."""
    import torch
    from safetensors.torch import load_file
    tensors=load_file(str(weight_path),device='cpu')
    params={name:p for name,p in transformer.named_parameters() if '.lora_A.default.weight' in name or '.lora_B.default.weight' in name}
    mapping={}
    for key,value in tensors.items():
        if not key.startswith('transformer.'): raise ValueError(f'unexpected adapter tensor: {key}')
        name=key.removeprefix('transformer.').replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight')
        if name in mapping or name not in params or params[name].shape!=value.shape: raise ValueError(f'incompatible adapter tensor: {key}')
        mapping[name]=value
    if not mapping or set(mapping)!=set(params): raise ValueError(f'adapter parameter mismatch: saved={len(mapping)} live={len(params)}')
    with torch.no_grad():
        for name,value in mapping.items(): params[name].copy_(value.to(device=params[name].device,dtype=params[name].dtype))
    return len(mapping)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--expert',choices=('force','friction','restitution','gravity'),required=True)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--start-step',type=int,default=1500); p.add_argument('--end-step',type=int,default=4800)
    p.add_argument('--checkpoints',nargs='+',type=int,default=[2400,3200,4000,4800])
    p.add_argument('--output-root',type=Path,default=None); a=p.parse_args()
    checkpoints=sorted(set(a.checkpoints))
    if not checkpoints or checkpoints[-1]!=a.end_step or checkpoints[0]<=a.start_step: p.error('checkpoints must be after start step and end at end step')
    import torch
    from diffusers import WanPipeline
    from peft import LoraConfig
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    study=Path('/home/hpc/v123be/v123be36/video_physical/lora_composition_study')
    root=Path('/home/vault/v123be/v123be36/video_physical/composition_v2_diverse')
    model=Path('/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers')
    initial=root/'adapters/wan22_t2v_a14b'/a.expert
    metadata=json.loads((initial/'run.json').read_text())
    fingerprint=digest(model/'model_index.json')
    if metadata.get('base_id')!='wan22_t2v_a14b' or metadata.get('base_fingerprint')!=fingerprint or metadata.get('rank')!=16 or metadata.get('steps')!=a.start_step or metadata.get('frames')!=49 or metadata.get('expert')!=a.expert:
        raise ValueError('initial checkpoint metadata does not match expected V2 base/expert/step')
    manifest=study/f'data/composition_v2_diverse/manifests/expert_{a.expert}_candidate.jsonl'
    records=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    if any(r.get('split')!='train' or r.get('expert')!=a.expert for r in records): raise ValueError('manifest contains wrong split or expert')
    validate_preflight(records,study/'data/composition_v2_diverse/preflight/train_4800_49f.json',49)
    sampler=BalancedSampler(records,a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    out=(a.output_root or root/'continued_balanced_v2/wan22_t2v_a14b')/a.expert
    out.mkdir(parents=True,exist_ok=False)
    run={'expert':a.expert,'base_id':'wan22_t2v_a14b','base_model':str(model),'base_fingerprint':fingerprint,
         'rank':16,'lr':a.lr,'frames':49,'fps':12,'height':256,'width':448,'seed':a.seed,
         'start_step':a.start_step,'end_step':a.end_step,'initial_adapter':str(initial),
         'initial_adapter_sha256':digest(initial/'pytorch_lora_weights.safetensors'),
         'manifest':str(manifest),'manifest_sha256':digest(manifest),'scenario_counts':{k:len(v) for k,v in sampler.groups.items()},
         'sampling':'round-robin scenarios, reshuffled without replacement inside each scenario cycle',
         'warm_start':'LoRA weights restored; AdamW optimizer and random states restarted',
         'training_method':'independent','checkpoints':checkpoints,'event_labels':'candidates, not verified'}
    (out/'run.json').write_text(json.dumps(run,indent=2,sort_keys=True)+'\n')
    pipe=WanPipeline.from_pretrained(str(model),torch_dtype=torch.bfloat16)
    pipe.transformer.to('cuda'); pipe.vae.to('cpu'); pipe.text_encoder.to('cpu')
    pipe.vae.requires_grad_(False); pipe.text_encoder.requires_grad_(False); pipe.transformer.requires_grad_(False)
    pipe.transformer.enable_gradient_checkpointing()
    pipe.transformer.add_adapter(LoraConfig(r=16,lora_alpha=16,target_modules=['to_q','to_k','to_v','to_out.0'],bias='none'))
    count=load_lora_exact(pipe.transformer,initial/'pytorch_lora_weights.safetensors')
    print(json.dumps({'event':'warm_start_loaded','tensors':count,'expert':a.expert}),flush=True)
    opt=torch.optim.AdamW([x for x in pipe.transformer.parameters() if x.requires_grad],lr=a.lr)
    seen=set(); scenario_counts=Counter()
    with (out/'metrics.jsonl').open('x',buffering=1) as log:
        for step in range(a.start_step+1,a.end_step+1):
            item=sampler.next(); seen.add(item['sample_id']); scenario_counts[item['scenario']]+=1
            video=read_video(item['video'],256,448,49).to('cuda',dtype=torch.bfloat16)
            with torch.no_grad():
                pipe.vae.to('cuda'); pipe.text_encoder.to('cuda'); lat=pipe.vae.encode(video).latent_dist.sample()
                mean=torch.tensor(pipe.vae.config.latents_mean,device='cuda',dtype=lat.dtype).view(1,-1,1,1,1)
                std=torch.tensor(pipe.vae.config.latents_std,device='cuda',dtype=lat.dtype).view(1,-1,1,1,1); lat=(lat-mean)/std
                prompt,_=pipe.encode_prompt(item['caption'],do_classifier_free_guidance=False,device='cuda',dtype=torch.bfloat16)
                pipe.vae.to('cpu'); pipe.text_encoder.to('cpu'); torch.cuda.empty_cache()
            noise=torch.randn_like(lat); t=torch.randint(0,pipe.scheduler.config.num_train_timesteps,(1,),device='cuda').long()
            noisy=pipe.scheduler.add_noise(lat,noise,t); target=noise-lat
            pred=pipe.transformer(hidden_states=noisy,timestep=t,encoder_hidden_states=prompt,return_dict=False)[0]
            loss=torch.nn.functional.mse_loss(pred.float(),target.float()); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            row={'step':step,'loss':float(loss.detach()),'sample_id':item['sample_id'],'scenario':item['scenario']}
            log.write(json.dumps(row)+'\n'); print(json.dumps(row),flush=True)
            if step in checkpoints:
                checkpoint=out/f'checkpoint-{step}'; checkpoint.mkdir(exist_ok=False)
                save_validated_lora(pipe,checkpoint)
                state={'step':step,'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),
                       'cuda_rng':torch.cuda.get_rng_state_all(),'sampler':sampler.state(),'seen_sample_ids':sorted(seen),
                       'scenario_counts':dict(scenario_counts)}
                temp=checkpoint/'.training_state.tmp'; torch.save(state,temp); temp.replace(checkpoint/'training_state.pt')
                (checkpoint/'run.json').write_text(json.dumps(run|{'steps':step,'additional_updates':step-a.start_step,
                    'unique_clips_seen_since_warm_start':len(seen),'scenario_presentations':dict(scenario_counts)},indent=2,sort_keys=True)+'\n')
                print(json.dumps({'event':'checkpoint_saved','step':step,'unique_clips':len(seen),'scenario_counts':dict(scenario_counts)}),flush=True)


if __name__=='__main__': main()
