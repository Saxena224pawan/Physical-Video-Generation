"""Render matched held-out A14B clips for all expert and merge conditions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .methods.router import route
from .run_composition_method import BASES

ROOT = Path('video_physical/lora_composition_study')
BASE_ID = 'wan22_t2v_a14b'
EXPERTS = ('force', 'friction', 'restitution')
RUNS = ROOT / 'runs' / BASE_ID


def heldout_cells() -> list[dict]:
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
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--output', type=Path, default=RUNS / 'evaluation_v1' / 'renders')
    args = parser.parse_args()
    rows = heldout_cells()
    if not 0 <= args.index < len(rows):
        raise IndexError(f'index {args.index} is outside 0..{len(rows)-1}')
    row = rows[args.index]

    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    pipe = WanPipeline.from_pretrained(str(BASES[BASE_ID]), torch_dtype=torch.bfloat16)
    for name in EXPERTS:
        pipe.load_lora_weights(str(ROOT / 'adapters' / BASE_ID / name), adapter_name=name)
    for name, path in {
        'ties': RUNS / 'ties/fused_adapter',
        'dare_ties': RUNS / 'dare_ties/fused_adapter',
        'ziplora': RUNS / 'ziplora/fused_pair_force_friction',
    }.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    # Matches the memory-reduced A14B training regime while allowing inference.
    pipe.enable_model_cpu_offload(device='cuda')

    zip_rest_raw = selected(RUNS / 'ziplora_plus_restitution/method_summary.json')
    zip_rest = {'ziplora': zip_rest_raw.get('ziplora_force_friction', 0.0), 'restitution': zip_rest_raw.get('restitution', 0.0)}
    methods: dict[str, dict[str, float] | None] = {
        'base': None,
        'force_expert': {'force': 1.0},
        'friction_expert': {'friction': 1.0},
        'restitution_expert': {'restitution': 1.0},
        'task_arithmetic': {name: 1 / 3**.5 for name in EXPERTS},
        'lorahub': selected(RUNS / 'lorahub/selected_weights.json'),
        'ties': {'ties': 1.0},
        'dare_ties': {'dare_ties': 1.0},
        'ziplora_force_friction': {'ziplora': 1.0},
        'ziplora_plus_restitution': zip_rest,
    }
    _names, _raw, weights = route({'force': row['force_band'], 'friction': row['friction_band'], 'restitution': row['restitution_band']}, .5)
    methods['router'] = weights
    case = f"{args.index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
    destination = args.output / case
    destination.mkdir(parents=True, exist_ok=True)
    for method, method_weights in methods.items():
        video = destination / f'{method}.mp4'
        if video.exists():
            continue
        if method_weights:
            names = tuple(name for name, value in method_weights.items() if value > 0)
            pipe.set_adapters(names, adapter_weights=[method_weights[name] for name in names])
        else:
            pipe.disable_lora()
        frames = pipe(
            prompt=row['caption'], height=256, width=448, num_frames=97,
            num_inference_steps=20, guidance_scale=5.0,
            generator=torch.Generator('cuda').manual_seed(760000 + args.index),
        ).frames[0]
        export_to_video(frames, str(video), fps=12)
        (destination / f'{method}.json').write_text(json.dumps({
            'base_id': BASE_ID, 'method': method, 'sample_id': row['sample_id'], 'prompt': row['caption'],
            'conditions': {key: row[key] for key in ('force_band', 'friction_band', 'restitution_band', 'direction')},
            'seed': 760000 + args.index, 'weights': method_weights,
            'frames': 97, 'fps': 12, 'height': 256, 'width': 448,
        }, indent=2) + '\n')


if __name__ == '__main__':
    main()
