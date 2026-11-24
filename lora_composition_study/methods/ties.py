"""Pair/group TIES(+DARE) merge over dense LoRA deltas, then rank-r SVD."""
from __future__ import annotations
import random
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

def _pairs(tensors):
    for key in tensors:
        if 'lora_A' not in key: continue
        b=key.replace('lora_A','lora_B')
        if b in tensors: yield key,b
def merge(paths:list[Path], output:Path, density:float=.5, dare_drop:float=0., seed:int=0, rank:int=16):
    if not 0 < density <= 1: raise ValueError('density must be in (0,1]')
    all_t=[load_file(str(p/'pytorch_lora_weights.safetensors')) for p in paths]
    if any(set(x)!=set(all_t[0]) for x in all_t[1:]): raise ValueError('adapter tensors mismatch')
    result={}; audit={}; rng=random.Random(seed)
    for a_key,b_key in _pairs(all_t[0]):
        deltas=[]
        for tensors in all_t:
            a,b=tensors[a_key].float(),tensors[b_key].float(); delta=b@a
            k=max(1,int(delta.numel()*density)); threshold=torch.topk(delta.abs().flatten(),k).values[-1]
            delta=torch.where(delta.abs()>=threshold,delta,torch.zeros_like(delta))
            if dare_drop:
                mask=torch.rand(delta.shape,generator=torch.Generator().manual_seed(rng.randrange(2**31)))>=dare_drop
                delta=delta*mask/(1-dare_drop)
            deltas.append(delta)
        stack=torch.stack(deltas); signs=torch.sign(stack.sum(0)); aligned=torch.where(torch.sign(stack)==signs,stack,torch.zeros_like(stack))
        merged=aligned.sum(0)/(aligned.ne(0).sum(0).clamp_min(1))
        u,s,vh=torch.linalg.svd(merged,full_matrices=False); r=min(rank,len(s)); root=s[:r].sqrt()
        result[a_key]=(root[:,None]*vh[:r]).to(all_t[0][a_key].dtype); result[b_key]=(u[:,:r]*root[None,:]).to(all_t[0][b_key].dtype)
        recon=result[b_key].float()@result[a_key].float(); audit[a_key]={'relative_svd_error':float((recon-merged).norm()/(merged.norm()+1e-12))}
    # SVD/transposes can leave view-backed tensors; SafeTensors requires packed storage.
    result={key:value.contiguous() for key,value in result.items()}
    output.mkdir(parents=True,exist_ok=True); save_file(result,str(output/'pytorch_lora_weights.safetensors'))
    (output/'run.json').write_text(__import__('json').dumps({'method':'ties','inputs':[str(x) for x in paths],'density':density,'dare_drop':dare_drop,'rank':rank,'audit':audit},indent=2)+'\n')
    return audit
