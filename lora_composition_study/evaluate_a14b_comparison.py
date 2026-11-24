"""Evaluate the fixed A14B expert/merge comparison and audit every render."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import torch

from .methods.router import route
from .render_a14b_comparison import heldout_cells
from .run_composition_method import ROOT, EXPERTS, records, setup, cache_validation, loss_for

BASE_ID = 'wan22_t2v_a14b'
RUNS = ROOT / 'runs' / BASE_ID
RENDERS = RUNS / 'evaluation_v1' / 'renders'
METHODS = ('base', 'force_expert', 'friction_expert', 'restitution_expert', 'task_arithmetic', 'lorahub', 'ties', 'dare_ties', 'ziplora_force_friction', 'ziplora_plus_restitution', 'router')


def selected(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    return data.get('selected_weights') or data.get('selected', {}).get('normalized_weights') or {}


def base_loss(pipe, cached) -> float:
    pipe.disable_lora(); losses = []
    with torch.no_grad():
        for _row, noisy, target, prompt, timestep in cached:
            pred = pipe.transformer(hidden_states=noisy.to('cuda'), timestep=timestep.to('cuda'), encoder_hidden_states=prompt.to('cuda'), return_dict=False)[0]
            losses.append(torch.nn.functional.mse_loss(pred.float(), target.to('cuda').float()).item())
    return sum(losses) / len(losses)


def audit() -> dict:
    failures, checked = [], 0
    for index, row in enumerate(heldout_cells()):
        case = f"{index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
        for method in METHODS:
            video = RENDERS / case / f'{method}.mp4'
            if not video.is_file():
                failures.append({'case': case, 'method': method, 'reason': 'missing'}); continue
            capture = cv2.VideoCapture(str(video)); opened = capture.isOpened()
            actual = {'frames': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0, 'fps': float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0, 'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0, 'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0}
            capture.release(); checked += 1
            if not (actual['frames'] == 97 and round(actual['fps']) == 12 and (actual['width'], actual['height']) == (448, 256)):
                failures.append({'case': case, 'method': method, 'reason': 'invalid_metadata'} | actual)
    return {'expected_renders': len(heldout_cells()) * len(METHODS), 'checked_renders': checked, 'failure_count': len(failures), 'failures': failures}


def main() -> None:
    pipe, provenance = setup(ROOT / 'adapters' / BASE_ID, BASE_ID)
    cached = cache_validation(pipe, records(ROOT / 'data/composition_v1/manifests/test.jsonl', 32))
    for name, path in {'ties': RUNS / 'ties/fused_adapter', 'dare_ties': RUNS / 'dare_ties/fused_adapter', 'ziplora': RUNS / 'ziplora/fused_pair_force_friction'}.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    zip_rest_raw = selected(RUNS / 'ziplora_plus_restitution/method_summary.json')
    zip_rest = {'ziplora': zip_rest_raw.get('ziplora_force_friction', 0.0), 'restitution': zip_rest_raw.get('restitution', 0.0)}
    specs = {
        'force_expert': {'force': 1.0}, 'friction_expert': {'friction': 1.0}, 'restitution_expert': {'restitution': 1.0},
        'task_arithmetic': {name: 1 / 3**.5 for name in EXPERTS}, 'lorahub': selected(RUNS / 'lorahub/selected_weights.json'),
        'ties': {'ties': 1.0}, 'dare_ties': {'dare_ties': 1.0}, 'ziplora_force_friction': {'ziplora': 1.0}, 'ziplora_plus_restitution': zip_rest,
    }
    scores = {'base': base_loss(pipe, cached)}
    for name, weights in specs.items():
        active = tuple(key for key, value in weights.items() if value > 0)
        scores[name] = loss_for(pipe, cached, active, {key: value for key, value in weights.items() if value > 0})
    router_losses = []
    for item in cached:
        row = item[0]; names, _raw, weights = route({'force': row['force_band'], 'friction': row['friction_band'], 'restitution': row['restitution_band']}, .5)
        router_losses.append(loss_for(pipe, [item], names, weights))
    scores['router'] = sum(router_losses) / len(router_losses)
    render_audit = audit()
    output = RUNS / 'evaluation_v1'; output.mkdir(exist_ok=True)
    (output / 'heldout_comparison.json').write_text(json.dumps({
        'base_id': BASE_ID, 'split': 'held_out_test', 'case_count': len(cached),
        'methods': METHODS, 'metric': 'mean flow-matching denoising MSE; diagnostic only, lower is better',
        'render_settings': {'frames': 97, 'fps': 12, 'height': 256, 'width': 448, 'steps': 20, 'guidance': 5.0, 'seed_rule': '760000 + heldout_cell_index'},
        'scores': scores, 'render_audit': render_audit, 'provenance': provenance,
    }, indent=2) + '\n')
    if render_audit['failure_count']:
        raise RuntimeError(f"Render audit failed for {render_audit['failure_count']} file(s)")


if __name__ == '__main__':
    main()
