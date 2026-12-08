"""Render matched held-out A14B clips for all expert and merge conditions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .methods.router import route
from .run_composition_method import BASES
from .a14b_v1_safety import set_and_check_adapter_state, sha256, verify_checkpoint_manifest, verify_a14b_selections, legacy_ziplora_render_weights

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
    parser.add_argument('--output', type=Path, default=RUNS / 'evaluation_v1_repaired_diagnostic' / 'renders')
    parser.add_argument('--base-manifest', type=Path, default=RUNS / 'evaluation_v1_repaired_diagnostic' / 'base_checkpoint_manifest.json')
    parser.add_argument('--method-root', type=Path, default=RUNS / 'v1_reselection')
    args = parser.parse_args()
    rows = heldout_cells()
    if not 0 <= args.index < len(rows):
        raise IndexError(f'index {args.index} is outside 0..{len(rows)-1}')
    row = rows[args.index]
    if not args.base_manifest.is_file(): raise FileNotFoundError(f'Create the A14B checkpoint manifest first: {args.base_manifest}')
    verify_checkpoint_manifest(BASES[BASE_ID], json.loads(args.base_manifest.read_text()))
    manifest_hash = sha256(args.base_manifest)
    verify_a14b_selections(args.method_root, ROOT/'adapters'/BASE_ID, manifest_hash)

    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    import importlib.metadata
    versions = {name: importlib.metadata.version(name) for name in ('torch','diffusers','peft','transformers')}
    code_hashes = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name('a14b_v1_safety.py'))}

    legacy_summary = RUNS / 'ziplora_plus_restitution/method_summary.json'
    legacy_methods = legacy_ziplora_render_weights(selected(legacy_summary))
    legacy_summary_hash = sha256(legacy_summary)

    pipe = WanPipeline.from_pretrained(str(BASES[BASE_ID]), torch_dtype=torch.bfloat16)
    for name in EXPERTS:
        pipe.load_lora_weights(str(ROOT / 'adapters' / BASE_ID / name), adapter_name=name)
    for name, path in {
        'ziplora': RUNS / 'ziplora/fused_pair_force_friction',
        'ties': args.method_root / 'ties/fused_adapter',
        'dare_ties': args.method_root / 'dare_ties/fused_adapter',
    }.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    adapter_dirs = {name: ROOT / 'adapters' / BASE_ID / name for name in EXPERTS}
    adapter_dirs.update({'ziplora': RUNS / 'ziplora/fused_pair_force_friction', 'ties': args.method_root / 'ties/fused_adapter', 'dare_ties': args.method_root / 'dare_ties/fused_adapter'})
    adapter_hashes = {name: sha256(path / 'pytorch_lora_weights.safetensors') for name, path in adapter_dirs.items()}
    # Matches the memory-reduced A14B training regime while allowing inference.
    pipe.enable_model_cpu_offload(device='cuda')

    router_temperature = json.loads((args.method_root / 'router/method_summary.json').read_text())['selected']['temperature']
    methods: dict[str, dict[str, float] | None] = {
        'base': None,
        'force_expert': {'force': 1.0},
        'friction_expert': {'friction': 1.0},
        'restitution_expert': {'restitution': 1.0},
        'task_arithmetic': {name: 1 / 3**.5 for name in EXPERTS},
        'lorahub': selected(args.method_root / 'lorahub/selected_weights.json'),
        'ties': {'ties': 1.0},
        'dare_ties': {'dare_ties': 1.0},
    }
    _names, _raw, weights = route({'force': row['force_band'], 'friction': row['friction_band'], 'restitution': row['restitution_band']}, router_temperature)
    methods['router'] = weights
    methods.update(legacy_methods)
    case = f"{args.index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
    destination = args.output / case
    destination.mkdir(parents=True, exist_ok=True)
    for method, method_weights in methods.items():
        video = destination / f'{method}.mp4'
        sidecar = destination / f'{method}.json'
        selection_hash = legacy_summary_hash if method == 'ziplora_plus_restitution' else None
        if video.exists() or sidecar.exists():
            if not video.is_file() or not sidecar.is_file():
                raise RuntimeError(f'Incomplete existing output: {video}; use a fresh output directory')
            prior = json.loads(sidecar.read_text())
            if prior.get('schema_version') != 3 or prior.get('legacy_selection_summary_sha256') != selection_hash or prior.get('video_sha256') != sha256(video) or prior.get('weights') != method_weights or prior.get('adapter_hashes') != adapter_hashes or prior.get('base_manifest_sha256') != manifest_hash or prior.get('code_sha256') != code_hashes or prior.get('package_versions') != versions or prior.get('sample_id') != row['sample_id'] or prior.get('prompt') != row['caption'] or prior.get('seed') != 760000 + args.index:
                raise RuntimeError(f'Existing output failed provenance check: {video}; use a fresh output directory')
            continue
        state = set_and_check_adapter_state(pipe, method_weights)
        frames = pipe(
            prompt=row['caption'], height=256, width=448, num_frames=97,
            num_inference_steps=20, guidance_scale=5.0,
            generator=torch.Generator('cuda').manual_seed(760000 + args.index),
        ).frames[0]
        temporary = destination / f'.{method}.tmp.mp4'
        export_to_video(frames, str(temporary), fps=12)
        temporary.replace(video)
        sidecar.write_text(json.dumps({
            'schema_version': 3, 'adapter_state': state, 'adapter_hashes': adapter_hashes, 'video_sha256': sha256(video), 'base_manifest_sha256':manifest_hash, 'code_sha256':code_hashes, 'package_versions':versions,
            'legacy_selection_summary_sha256': selection_hash,
            'interpretation': ('legacy ZipLoRA scaffold, render only; selection predates the repaired diagnostic' if method in legacy_methods else 'diagnostic using existing experts and high-noise reselected merges; expert training remains unverified'),
            'base_id': BASE_ID, 'method': method, 'sample_id': row['sample_id'], 'prompt': row['caption'],
            'conditions': {key: row[key] for key in ('force_band', 'friction_band', 'restitution_band', 'direction')},
            'seed': 760000 + args.index, 'weights': method_weights,
            'frames': 97, 'fps': 12, 'height': 256, 'width': 448,
        }, indent=2) + '\n')


if __name__ == '__main__':
    main()
