"""Shard a KnOTS candidate by complete layers, then assemble and validate it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from .contract import validate_adapter_set
from .methods.knots import merge

ROOT = Path('/home/vault/v123be/v123be36/video_physical/composition_v2_diverse')
ADAPTERS = ROOT / 'adapters/wan22_t2v_a14b'
MERGES = ROOT / 'merges/wan22_t2v_a14b'
VALIDATION = Path('video_physical/lora_composition_study/data/composition_v2_diverse/manifests/validation_clips.jsonl')
EXPERTS = ('force', 'friction', 'restitution')
BASE = 'wan22_t2v_a14b'
SHARDS = 4


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def candidate(task):
    if not 0 <= task < 18: raise ValueError('candidate index must be 0..17')
    method = ('knots_ties', 'knots_dare_ties')[task // 9]
    local = task % 9
    return method, (16, 32, 48)[local // 3], (0.25, 0.5, 0.75)[local % 3]


def paths_for(method, basis, density):
    return MERGES / f'{method}_grid_sharded_v3' / f'basis_{basis}_density_{density}'


def fingerprints():
    return {name: sha256(ADAPTERS / name / 'pytorch_lora_weights.safetensors') for name in EXPERTS}


def create_shard(task):
    if not 0 <= task < 18 * SHARDS: raise ValueError('shard task index out of range')
    method, basis, density = candidate(task // SHARDS)
    index = task % SHARDS
    adapter_paths = {name: ADAPTERS / name for name in EXPERTS}
    validate_adapter_set(adapter_paths, BASE)
    hashes = fingerprints()
    validation_hash = sha256(VALIDATION)
    output = paths_for(method, basis, density) / 'shards' / str(index)
    output.mkdir(parents=True, exist_ok=False)
    merge(list(adapter_paths.values()), output, density=density,
          dare_drop=.2 if method == 'knots_dare_ties' else 0,
          basis_rank=basis, rank=16, seed=42, shard_index=index, num_shards=SHARDS)
    (output / 'shard_provenance.json').write_text(json.dumps({
        'method': method, 'basis': basis, 'density': density, 'shard': index,
        'num_shards': SHARDS, 'adapter_sha256': hashes,
        'validation_manifest_sha256': validation_hash,
        'weights_sha256': sha256(output / 'pytorch_lora_weights.safetensors'),
    }, indent=2)+'\n')
    print(f'Completed {method} basis={basis} density={density} shard={index}', flush=True)


def assemble(task):
    method, basis, density = candidate(task)
    directory = paths_for(method, basis, density)
    adapter_paths = {name: ADAPTERS / name for name in EXPERTS}
    validate_adapter_set(adapter_paths, BASE)
    current = fingerprints()
    validation_hash = sha256(VALIDATION)
    original = load_file(str(ADAPTERS / EXPERTS[0] / 'pytorch_lora_weights.safetensors'))
    expected = set(original)
    combined = {}; audit = {}
    for index in range(SHARDS):
        shard = directory / 'shards' / str(index)
        meta = json.loads((shard / 'shard_provenance.json').read_text())
        required = {'method':method, 'basis':basis, 'density':density, 'shard':index,
                    'num_shards':SHARDS, 'adapter_sha256':current,
                    'validation_manifest_sha256':validation_hash}
        if any(meta.get(k) != v for k, v in required.items()):
            raise ValueError(f'incompatible shard provenance: {shard}')
        weight = shard / 'pytorch_lora_weights.safetensors'
        if sha256(weight) != meta['weights_sha256']: raise ValueError(f'changed shard: {shard}')
        part = load_file(str(weight))
        if set(part) & set(combined): raise ValueError('overlapping layer shards')
        combined.update(part)
        audit.update(json.loads((shard / 'run.json').read_text())['audit'])
    if set(combined) != expected: raise ValueError('shards do not cover exactly the input adapter keys')
    fused = directory / 'fused_adapter'
    fused.mkdir(exist_ok=False)
    save_file(combined, str(fused / 'pytorch_lora_weights.safetensors'))
    (fused / 'run.json').write_text(json.dumps({'method':method, 'base_id':BASE, 'basis_rank':basis,
        'density':density, 'rank':16, 'seed':42, 'inputs':current, 'audit':audit}, indent=2)+'\n')
    from .run_composition_method import setup, diverse_validation_records, cache_validation, fused_loss
    rows = diverse_validation_records(VALIDATION, 24)
    pipe, provenance = setup(ADAPTERS, BASE)
    cached = cache_validation(pipe, rows, 49)
    loss = fused_loss(pipe, cached, fused)
    summary = {'method':method, 'base_id':BASE, 'selection_split':'validation',
        'validation_manifest_sha256':validation_hash, 'validation_sample_ids':[r['sample_id'] for r in rows],
        'validation_case_count':len(rows), 'frames':49, 'provenance':provenance,
        'selected':{'basis_rank':basis, 'density':density, 'validation_loss':loss}}
    (directory / 'method_summary.json').write_text(json.dumps(summary, indent=2, default=str)+'\n')
    print(f'Validated {method} basis={basis} density={density} loss={loss}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('shard','assemble'))
    parser.add_argument('index', type=int)
    args = parser.parse_args()
    (create_shard if args.stage == 'shard' else assemble)(args.index)


if __name__ == '__main__': main()
