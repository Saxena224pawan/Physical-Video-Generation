"""Render a matched base/expert/merge comparison with explicit LoRA state."""
from __future__ import annotations

import argparse, json, os
from pathlib import Path

from .methods.router import route
from .run_composition_method import BASES

ROOT = Path('video_physical/lora_composition_study')
EXPERTS = ('force', 'friction', 'restitution')
METHODS = ('base', 'force_expert', 'friction_expert', 'restitution_expert', 'task_arithmetic', 'lorahub', 'ties', 'dare_ties', 'ziplora_force_friction', 'ziplora_plus_restitution', 'router')


def runs(base_id: str) -> Path:
    root = ROOT / 'runs' / base_id
    return root / 'a100_replica' if base_id == 'wan22_1_3b' else root


def cells() -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / 'data/composition_v1/manifests/test.jsonl').read_text().splitlines() if line.strip()]
    result, seen = [], set()
    for row in rows:
        key = (row['force_band'], row['friction_band'], row['restitution_band'], row['direction'])
        if key not in seen:
            result.append(row); seen.add(key)
    return result


def selected(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    return data.get('selected_weights') or data.get('selected', {}).get('normalized_weights') or {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-id', choices=tuple(BASES), required=True)
    parser.add_argument('--evaluation-id', default='evaluation_v2')
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    args = parser.parse_args()
    heldout = cells()
    if not 0 <= args.index < len(heldout): raise IndexError(f'index {args.index} outside 0..{len(heldout)-1}')
    row = heldout[args.index]; method_runs = runs(args.base_id)
    output = method_runs / args.evaluation_id / 'renders'
    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    pipe = WanPipeline.from_pretrained(str(BASES[args.base_id]), torch_dtype=torch.bfloat16)
    for name in EXPERTS: pipe.load_lora_weights(str(ROOT / 'adapters' / args.base_id / name), adapter_name=name)
    for name, path in {'ties': method_runs / 'ties/fused_adapter', 'dare_ties': method_runs / 'dare_ties/fused_adapter', 'ziplora': method_runs / 'ziplora/fused_pair_force_friction'}.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    if args.base_id == 'wan22_t2v_a14b': pipe.enable_model_cpu_offload(device='cuda')
    else: pipe.to('cuda')
    zip_raw = selected(method_runs / 'ziplora_plus_restitution/method_summary.json')
    specs: dict[str, dict[str, float] | None] = {
        'base': None, 'force_expert': {'force': 1.0}, 'friction_expert': {'friction': 1.0}, 'restitution_expert': {'restitution': 1.0},
        'task_arithmetic': {name: 1 / 3**.5 for name in EXPERTS}, 'lorahub': selected(method_runs / 'lorahub/selected_weights.json'),
        'ties': {'ties': 1.0}, 'dare_ties': {'dare_ties': 1.0}, 'ziplora_force_friction': {'ziplora': 1.0},
        'ziplora_plus_restitution': {'ziplora': zip_raw.get('ziplora_force_friction', 0.0), 'restitution': zip_raw.get('restitution', 0.0)},
    }
    _names, _raw, router_weights = route({'force': row['force_band'], 'friction': row['friction_band'], 'restitution': row['restitution_band']}, .5)
    specs['router'] = router_weights
    if tuple(specs) != METHODS: raise AssertionError('comparison method contract changed')
    case = f"{args.index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
    destination = output / case; destination.mkdir(parents=True, exist_ok=True)
    for method, weights in specs.items():
        target = destination / f'{method}.mp4'
        if target.exists(): continue
        if weights:
            names = tuple(name for name, value in weights.items() if value > 0)
            pipe.enable_lora()
            pipe.set_adapters(names, adapter_weights=[weights[name] for name in names])
        else:
            pipe.disable_lora()
        frames = pipe(prompt=row['caption'], height=256, width=448, num_frames=97, num_inference_steps=20, guidance_scale=5.0, generator=torch.Generator('cuda').manual_seed(760000 + args.index)).frames[0]
        export_to_video(frames, str(target), fps=12)
        (destination / f'{method}.json').write_text(json.dumps({'base_id': args.base_id, 'evaluation_id': args.evaluation_id, 'method': method, 'sample_id': row['sample_id'], 'prompt': row['caption'], 'conditions': {key: row[key] for key in ('force_band','friction_band','restitution_band','direction')}, 'seed': 760000 + args.index, 'weights': weights, 'frames': 97, 'fps': 12, 'height': 256, 'width': 448}, indent=2) + '\n')


if __name__ == '__main__': main()
