"""Strict low-rank OSRM-style overlap penalty for new, isolated experiments."""
from pathlib import Path
import torch
from safetensors.torch import load_file

def _canonical(name):
    name = name.removeprefix('transformer.')
    return name.replace('.lora_A.default.weight', '.lora_A.weight')

def load_references(paths):
    refs = {}
    for path in paths:
        data = load_file(str(Path(path) / 'pytorch_lora_weights.safetensors'), device='cpu')
        keys = [k for k in data if '.lora_A.weight' in k]
        if not keys:
            raise ValueError(f'No LoRA A factors in {path}')
        seen = set()
        for key in keys:
            other = key.replace('.lora_A.weight', '.lora_B.weight')
            if other not in data:
                raise ValueError(f'Missing B factor for {key}')
            canon = _canonical(key)
            if canon in seen:
                raise ValueError(f'Duplicate canonical reference: {canon}')
            seen.add(canon)
            a, b = data[key].float(), data[other].float()
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f'Invalid factors for {key}: {a.shape}, {b.shape}')
            refs.setdefault(canon, []).append((a, b))
    return refs

def bind_references(model, references, expected_references):
    """Match all reference tensors exactly to live PEFT factors; fail closed."""
    params = dict(model.named_parameters())
    live = {}
    for name in params:
        if '.lora_A.default.weight' not in name:
            continue
        canon = _canonical(name)
        if canon in live:
            raise ValueError(f'Ambiguous live parameter {canon}')
        b_name = name.replace('.lora_A.default.weight', '.lora_B.default.weight')
        if b_name not in params:
            raise ValueError(f'Missing live factor {b_name}')
        live[canon] = (params[name], params[b_name])
    missing = set(references) - set(live)
    extra = set(live) - set(references)
    if missing or extra:
        raise ValueError(f'Adapter key mismatch: missing={len(missing)} extra={len(extra)}; examples={list(sorted(missing))[:3]}, {list(sorted(extra))[:3]}')
    bound = []
    for name, refs in references.items():
        if len(refs) != expected_references:
            raise ValueError(f'{name}: expected {expected_references} references, got {len(refs)}')
        a, b = live[name]
        for ra, rb in refs:
            if a.shape != ra.shape or b.shape != rb.shape:
                raise ValueError(f'{name}: incompatible factor shapes')
        bound.append((a, b, refs))
    if not bound:
        raise ValueError('No matched LoRA parameters')
    return bound

def penalty(bound):
    """Exact squared Frobenius cosine using small rank-space Gram matrices."""
    if not bound:
        raise ValueError('Empty reference binding')
    values = []
    for a_param, b_param, references in bound:
        a, b = a_param.float(), b_param.float()
        norm_sq = torch.sum((b.T @ b) * (a @ a.T)).clamp_min(1e-24)
        for ref_a, ref_b in references:
            ra = ref_a.to(device=a.device, dtype=a.dtype)
            rb = ref_b.to(device=a.device, dtype=a.dtype)
            ref_norm_sq = torch.sum((rb.T @ rb) * (ra @ ra.T)).clamp_min(1e-24)
            inner = torch.sum((b.T @ rb) * (a @ ra.T))
            values.append(inner.square() / (norm_sq * ref_norm_sq))
    return torch.stack(values).mean()
