"""Adapter state, provenance and high-noise flow diagnostic for A14B V1."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def set_and_check_adapter_state(pipe, weights):
    """Set state on every render, including after skipped/restarted conditions."""
    if weights is not None and not weights:
        raise ValueError('Non-base adapter weights cannot be empty')
    active = {name: float(value) for name, value in (weights or {}).items() if float(value) > 0}
    if weights is not None and (not active or any(not math.isfinite(float(x)) or float(x) < 0 for x in weights.values())):
        raise ValueError('Adapter weights must contain finite, nonnegative, nonzero values')
    if active:
        pipe.enable_lora()
        pipe.set_adapters(list(active), adapter_weights=list(active.values()))
    else:
        pipe.disable_lora()
    modules = [module for module in pipe.transformer.modules() if hasattr(module, 'lora_A') and hasattr(module, 'disable_adapters')]
    if not modules:
        raise RuntimeError('No LoRA layers found on high-noise transformer')
    found = set()
    for module in modules:
        if bool(module.disable_adapters) != (not bool(active)):
            raise RuntimeError('LoRA enabled state does not match requested condition')
        if active:
            available = set(module.lora_A.keys())
            selected = set(module.active_adapters)
            if selected != set(active):
                raise RuntimeError(f'Unexpected active adapter names: {selected} vs {set(active)}')
            found.update(available.intersection(active))
    if active and found != set(active):
        raise RuntimeError(f'Adapters missing from transformer: {set(active) - found}')
    return {'enabled': bool(active), 'active_weights': active, 'checked_lora_layers': len(modules), 'component': 'transformer'}


def legacy_ziplora_render_weights(weights):
    """Use the existing pair and its legacy restitution selection for renders."""
    try:
        pair = float(weights['ziplora_force_friction'])
        restitution = float(weights['restitution'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Invalid legacy ZipLoRA selection') from error
    if not math.isfinite(pair) or not math.isfinite(restitution) or pair <= 0 or restitution < 0:
        raise ValueError('Invalid legacy ZipLoRA selection')
    return {
        'ziplora_force_friction': {'ziplora': 1.0},
        'ziplora_plus_restitution': {'ziplora': pair, 'restitution': restitution},
    }


def high_noise_sigma(index: int, total: int, boundary: float) -> float:
    """Even midpoint samples in the high-noise domain used by transformer."""
    if total < 1 or not 0 <= index < total or not 0 < boundary < 1:
        raise ValueError('Invalid sample index or stage boundary')
    return boundary + (1 - boundary) * (index + 0.5) / total


def flow_inputs(latents, noise, sigma: float, train_timesteps: int):
    if not 0 <= sigma <= 1 or train_timesteps <= 0:
        raise ValueError('Invalid flow sigma or timestep count')
    return (1 - sigma) * latents + sigma * noise, noise - latents, sigma * train_timesteps


def checkpoint_manifest(base: Path):
    """Hash checkpoint files once; callers must preserve the resulting manifest."""
    base = base.resolve()
    paths = sorted(p for p in base.rglob('*') if p.is_file() and (p.suffix in ('.safetensors', '.bin', '.pt', '.json')))
    if not (base/'model_index.json').is_file() or not any(p.suffix == '.safetensors' for p in paths):
        raise ValueError(f'Incomplete model checkpoint: {base}')
    files = []
    for path in paths:
        before=path.stat(); digest=sha256(path); after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise RuntimeError(f'Checkpoint changed while hashing: {path}')
        files.append({'path':str(path.relative_to(base)), 'size':after.st_size, 'mtime_ns':after.st_mtime_ns, 'sha256':digest})
    return {'schema_version':1,'base':str(base),'files':files}


def verify_checkpoint_manifest(base: Path, manifest):
    """Fail if the filesystem inventory changed since content hashing.

    This is a freshness check, not a fresh content rehash: immutable model
    storage is required between manifest creation and use.
    """
    base=base.resolve()
    if manifest.get('schema_version')!=1 or manifest.get('base')!=str(base): raise ValueError('Wrong checkpoint manifest')
    rows=manifest.get('files')
    if not isinstance(rows,list) or not rows: raise ValueError('Empty checkpoint manifest')
    expected={r['path']:r for r in rows}
    actual={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file() and p.suffix in ('.safetensors','.bin','.pt','.json')}
    if len(expected)!=len(rows) or set(expected)!=actual: raise ValueError('Checkpoint inventory changed')
    for name,row in expected.items():
        stat=(base/name).stat()
        if stat.st_size!=row['size'] or stat.st_mtime_ns!=row['mtime_ns']: raise ValueError(f'Checkpoint file changed: {name}')
        if not isinstance(row.get('sha256'),str) or len(row['sha256'])!=64: raise ValueError(f'Invalid checkpoint digest: {name}')
    return True


def verify_a14b_selections(method_root: Path, adapter_root: Path, manifest_hash: str):
    """Check selection inputs and output bytes against the recorded A14B selection."""
    import json
    methods=('lorahub','ties','dare_ties','router')
    experts={name:sha256(adapter_root/name/'pytorch_lora_weights.safetensors') for name in ('force','friction','restitution')}
    for name in methods:
        folder=method_root/name
        data=json.loads((folder/'method_summary.json').read_text())
        if data.get('selection_objective')!='high_noise_flow_v1_seeded' or data.get('base_manifest_sha256')!=manifest_hash:
            raise ValueError(f'Legacy or mismatched selection: {folder}')
        recorded=data.get('provenance',{}).get('adapters',{})
        if any(recorded.get(expert,{}).get('sha256')!=digest for expert,digest in experts.items()):
            raise ValueError(f'Expert checkpoint differs from selection: {folder}')
        if name in ('ties','dare_ties'):
            suffix='fused_adapter'
            if data.get('output_adapter_sha256') != sha256(folder/suffix/'pytorch_lora_weights.safetensors'):
                raise ValueError(f'Fused adapter differs from selection: {folder}')
        if name == 'lorahub' and data.get('selected_weights_sha256') != sha256(folder/'selected_weights.json'):
            raise ValueError(f'Weights differ from selection: {folder}')
        if name == 'router':
            value=data.get('selected',{}).get('temperature')
            if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<=0: raise ValueError(f'Invalid selected router temperature: {folder}')
    return True
