"""Pairwise factor-mask fusion scaffold; this is not validated ZipLoRA."""
from __future__ import annotations
from pathlib import Path
import json, torch
from safetensors.torch import load_file, save_file

def fuse_pair(first:Path, second:Path, output:Path, mask_a:dict[str,torch.Tensor], mask_b:dict[str,torch.Tensor], overlap_weight:float=.01):
    """Serialize a masked pair fusion. Caller owns validation-only mask optimization."""
    a,b=load_file(str(first/'pytorch_lora_weights.safetensors')),load_file(str(second/'pytorch_lora_weights.safetensors'))
    if set(a)!=set(b): raise ValueError('adapter tensors mismatch')
    merged={key:(mask_a[key].to(a[key])*a[key]+mask_b[key].to(b[key])*b[key]) for key in a}
    output.mkdir(parents=True,exist_ok=True); save_file(merged,str(output/'pytorch_lora_weights.safetensors'))
    (output/'run.json').write_text(json.dumps({'method':'factor_mask_fusion_scaffold','warning':'Separate factor mixing introduces cross terms; not a validated ZipLoRA implementation','inputs':[str(first),str(second)],'selection_split':'validation','overlap_weight':overlap_weight},indent=2)+'\n')
