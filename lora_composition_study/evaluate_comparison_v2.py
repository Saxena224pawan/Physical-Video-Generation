"""Held-out base/expert/merge diagnostic and MP4 audit for v2 comparisons."""
from __future__ import annotations

import argparse, json
from pathlib import Path
import cv2, torch

from .methods.router import route
from .render_comparison_v2 import METHODS, EXPERTS, cells, runs
from .run_composition_method import ROOT, BASES, records, setup, cache_validation, loss_for


def selected(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    return data.get('selected_weights') or data.get('selected', {}).get('normalized_weights') or {}


def base_loss(pipe, cached) -> float:
    pipe.disable_lora(); values = []
    with torch.no_grad():
        for _row, noisy, target, prompt, timestep in cached:
            prediction = pipe.transformer(hidden_states=noisy.to('cuda'), timestep=timestep.to('cuda'), encoder_hidden_states=prompt.to('cuda'), return_dict=False)[0]
            values.append(torch.nn.functional.mse_loss(prediction.float(), target.to('cuda').float()).item())
    return sum(values) / len(values)


def audit(render_root: Path) -> dict:
    failures, checked = [], 0
    for index, row in enumerate(cells()):
        case = f"{index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
        for method in METHODS:
            video = render_root / case / f'{method}.mp4'
            if not video.is_file(): failures.append({'case': case, 'method': method, 'reason': 'missing'}); continue
            cap = cv2.VideoCapture(str(video)); opened = cap.isOpened(); frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0; fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.; width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0; height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0; cap.release(); checked += 1
            if not (frames == 97 and round(fps) == 12 and (width, height) == (448, 256)): failures.append({'case': case, 'method': method, 'reason': 'invalid_metadata', 'frames': frames, 'fps': fps, 'width': width, 'height': height})
    return {'expected_renders': len(cells()) * len(METHODS), 'checked_renders': checked, 'failure_count': len(failures), 'failures': failures}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument('--base-id', choices=tuple(BASES), required=True); parser.add_argument('--evaluation-id', default='evaluation_v2'); args = parser.parse_args()
    method_runs = runs(args.base_id); output = method_runs / args.evaluation_id; render_root = output / 'renders'
    pipe, provenance = setup(ROOT / 'adapters' / args.base_id, args.base_id)
    cached = cache_validation(pipe, records(ROOT / 'data/composition_v1/manifests/test.jsonl', 32))
    for name, path in {'ties': method_runs / 'ties/fused_adapter', 'dare_ties': method_runs / 'dare_ties/fused_adapter', 'ziplora': method_runs / 'ziplora/fused_pair_force_friction'}.items(): pipe.load_lora_weights(str(path), adapter_name=name)
    zip_raw = selected(method_runs / 'ziplora_plus_restitution/method_summary.json')
    specs = {'force_expert': {'force':1.}, 'friction_expert': {'friction':1.}, 'restitution_expert': {'restitution':1.}, 'task_arithmetic': {name:1/3**.5 for name in EXPERTS}, 'lorahub': selected(method_runs / 'lorahub/selected_weights.json'), 'ties': {'ties':1.}, 'dare_ties': {'dare_ties':1.}, 'ziplora_force_friction': {'ziplora':1.}, 'ziplora_plus_restitution': {'ziplora':zip_raw.get('ziplora_force_friction',0.), 'restitution':zip_raw.get('restitution',0.)}}
    scores = {'base': base_loss(pipe, cached)}
    for name, weights in specs.items(): scores[name] = loss_for(pipe, cached, tuple(key for key,value in weights.items() if value > 0), {key:value for key,value in weights.items() if value > 0})
    router_losses = []
    for item in cached:
        row = item[0]; names, _raw, weights = route({'force':row['force_band'], 'friction':row['friction_band'], 'restitution':row['restitution_band']}, .5); router_losses.append(loss_for(pipe, [item], names, weights))
    scores['router'] = sum(router_losses) / len(router_losses)
    render_audit = audit(render_root); output.mkdir(parents=True, exist_ok=True)
    (output / 'heldout_comparison.json').write_text(json.dumps({'base_id':args.base_id, 'evaluation_id':args.evaluation_id, 'split':'held_out_test', 'case_count':len(cached), 'methods':METHODS, 'metric':'mean flow-matching denoising MSE; diagnostic only, lower is better', 'render_settings':{'frames':97,'fps':12,'height':256,'width':448,'steps':20,'guidance':5.0,'seed_rule':'760000 + heldout_cell_index'}, 'scores':scores, 'render_audit':render_audit, 'provenance':provenance}, indent=2) + '\n')
    if render_audit['failure_count']: raise RuntimeError(f"Render audit failed for {render_audit['failure_count']} file(s)")


if __name__ == '__main__': main()
