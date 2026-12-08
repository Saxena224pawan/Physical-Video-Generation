"""Audit and evaluate repaired A14B V1 renders as a legacy-checkpoint diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .a14b_v1_safety import flow_inputs, high_noise_sigma, set_and_check_adapter_state, sha256, verify_checkpoint_manifest, verify_a14b_selections
from .render_a14b_comparison import BASE_ID, ROOT, RUNS, EXPERTS, heldout_cells, selected

OUTPUT = RUNS / 'evaluation_v1_repaired_diagnostic'
METHODS = ('base', 'force_expert', 'friction_expert', 'restitution_expert', 'task_arithmetic', 'lorahub', 'ties', 'dare_ties', 'router')
RENDER_ONLY_METHODS = ('ziplora_force_friction', 'ziplora_plus_restitution')


def audit(render_root: Path, rows: list[dict], manifest_hash: str) -> dict:
    import cv2
    failures, warnings, checked = [], [], 0
    for index, row in enumerate(rows):
        case = f"{index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
        base_hash = None
        for method in METHODS + RENDER_ONLY_METHODS:
            video = render_root / case / f'{method}.mp4'
            sidecar = video.with_suffix('.json')
            if not video.is_file() or not sidecar.is_file():
                failures.append({'case': case, 'method': method, 'reason': 'missing_video_or_sidecar'}); continue
            try:
                meta = json.loads(sidecar.read_text())
                digest = sha256(video)
                state = meta.get('adapter_state') or {}
                if meta.get('schema_version') != 3 or meta.get('base_manifest_sha256') != manifest_hash or meta.get('method') != method or meta.get('sample_id') != row['sample_id'] or meta.get('video_sha256') != digest or state.get('enabled') != (method != 'base') or (method != 'base' and not state.get('active_weights')):
                    failures.append({'case': case, 'method': method, 'reason': 'invalid_provenance'})
                if method == 'base': base_hash = digest
                elif base_hash == digest:
                    warnings.append({'case': case, 'method': method, 'reason': 'identical_to_base', 'requires_investigation': True})
                cap = cv2.VideoCapture(str(video))
                fps, width, height = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                decoded = 0
                while True:
                    ok, frame = cap.read()
                    if not ok: break
                    if frame is None: break
                    decoded += 1
                cap.release(); checked += 1
                if decoded != 97 or abs(fps - 12) > .01 or (width, height) != (448, 256):
                    failures.append({'case': case, 'method': method, 'reason': 'decode_or_format', 'decoded_frames': decoded, 'fps': fps, 'width': width, 'height': height})
            except (OSError, ValueError, TypeError) as error:
                failures.append({'case': case, 'method': method, 'reason': 'read_error', 'detail': str(error)})
    render_only_failures = [entry for entry in failures if entry['method'] in RENDER_ONLY_METHODS]
    render_only_warnings = [entry for entry in warnings if entry['method'] in RENDER_ONLY_METHODS]
    return {'expected_renders': len(rows)*len(METHODS + RENDER_ONLY_METHODS), 'checked_renders': checked,
            'failures': [entry for entry in failures if entry['method'] not in RENDER_ONLY_METHODS],
            'warnings': [entry for entry in warnings if entry['method'] not in RENDER_ONLY_METHODS],
            'render_only_failures': render_only_failures, 'render_only_warnings': render_only_warnings}


def cache_high_noise(pipe, rows):
    import torch
    from video_physical.wan_lora_train import read_video
    boundary = pipe.config.boundary_ratio
    if boundary is None or pipe.transformer_2 is None:
        raise ValueError('Expected A14B two-stage pipeline with a boundary')
    cached = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            video = read_video(row['video'], 256, 448, 97).to('cuda', dtype=torch.bfloat16)
            pipe.vae.to('cuda'); pipe.text_encoder.to('cuda')
            lat = pipe.vae.encode(video).latent_dist.sample(generator=torch.Generator('cuda').manual_seed(810000 + index))
            mean = torch.tensor(pipe.vae.config.latents_mean, device='cuda', dtype=lat.dtype).view(1,-1,1,1,1)
            std = torch.tensor(pipe.vae.config.latents_std, device='cuda', dtype=lat.dtype).view(1,-1,1,1,1)
            lat = (lat-mean)/std
            prompt, _ = pipe.encode_prompt(row['caption'], do_classifier_free_guidance=False, device='cuda', dtype=torch.bfloat16)
            noise = torch.randn(lat.shape, generator=torch.Generator('cuda').manual_seed(910000 + index), device='cuda', dtype=lat.dtype)
            sigma = high_noise_sigma(index, len(rows), boundary)
            noisy, target, time = flow_inputs(lat, noise, sigma, pipe.scheduler.config.num_train_timesteps)
            timestep = torch.tensor([time], device='cuda', dtype=torch.float32)
            cached.append((row, noisy.cpu(), target.cpu(), prompt.cpu(), timestep.cpu(), sigma))
            pipe.vae.to('cpu'); pipe.text_encoder.to('cpu'); torch.cuda.empty_cache()
    return cached


def score(pipe, cached, weights):
    import torch
    state = set_and_check_adapter_state(pipe, weights)
    losses = []
    first_output = None
    with torch.no_grad():
        for _row, noisy, target, prompt, timestep, _sigma in cached:
            pred = pipe.transformer(hidden_states=noisy.to('cuda'), timestep=timestep.to('cuda'), encoder_hidden_states=prompt.to('cuda'), return_dict=False)[0]
            if first_output is None: first_output = pred.detach().float().cpu()
            losses.append(torch.nn.functional.mse_loss(pred.float(), target.to('cuda').float()).item())
    return sum(losses)/len(losses), state, first_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--base-manifest', type=Path, default=OUTPUT/'base_checkpoint_manifest.json')
    parser.add_argument('--method-root', type=Path, default=RUNS/'v1_reselection')
    parser.add_argument('--limit', type=int, default=32, help='First N matched cases; use 1 for a smoke run')
    args = parser.parse_args()
    if not 1 <= args.limit <= len(heldout_cells()): parser.error('limit out of range')
    rows = heldout_cells()[:args.limit]
    from .run_composition_method import BASES
    if not args.base_manifest.is_file(): raise FileNotFoundError(f'Missing A14B base checkpoint manifest: {args.base_manifest}')
    verify_checkpoint_manifest(BASES[BASE_ID], json.loads(args.base_manifest.read_text()))
    verify_a14b_selections(args.method_root, ROOT/'adapters'/BASE_ID, sha256(args.base_manifest))
    result = audit(args.output / 'renders', rows, sha256(args.base_manifest))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'render_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    if result['failures'] or result['warnings']:
        raise RuntimeError(f"Render audit: {len(result['failures'])} failures, {len(result['warnings'])} identical-to-base warnings; investigate before scoring")
    from .run_composition_method import records, setup
    from .methods.router import route
    pipe, provenance = setup(ROOT/'adapters'/BASE_ID, BASE_ID)
    cached = cache_high_noise(pipe, records(ROOT/'data/composition_v1/manifests/test.jsonl', args.limit))
    for name, path in {'ties': args.method_root/'ties/fused_adapter', 'dare_ties': args.method_root/'dare_ties/fused_adapter'}.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    router_temperature=json.loads((args.method_root/'router/method_summary.json').read_text())['selected']['temperature']
    specs = {'base': None, 'force_expert': {'force': 1.}, 'friction_expert': {'friction': 1.}, 'restitution_expert': {'restitution': 1.}, 'task_arithmetic': {n: 1/3**.5 for n in EXPERTS}, 'lorahub': selected(args.method_root/'lorahub/selected_weights.json'), 'ties': {'ties':1.}, 'dare_ties': {'dare_ties':1.}}
    scores, states, effect = {}, {}, {}
    base_output = None
    for name, weights in specs.items():
        scores[name], states[name], output = score(pipe, cached, weights)
        if name == 'base': base_output = output
        else:
            effect[name] = float((output - base_output).abs().max().item())
            if effect[name] == 0: raise RuntimeError(f'{name} has no observable effect on the first fixed input; investigate before scoring')
    router_scores = []
    for item in cached:
        row=item[0]; _, _, weights=route({'force':row['force_band'],'friction':row['friction_band'],'restitution':row['restitution_band']}, router_temperature)
        value, state, output=score(pipe, [item], weights); router_scores.append(value)
        if item is cached[0]:
            effect['router'] = float((output - base_output).abs().max().item())
            if effect['router'] == 0: raise RuntimeError('router has no observable effect on first fixed input')
    scores['router'] = sum(router_scores)/len(router_scores)
    report = {'base_id':BASE_ID, 'split':'held_out_test', 'case_count':len(cached), 'metric':'high-noise transformer flow MSE; diagnostic only', 'sigma_sampling':'even midpoints between boundary_ratio and 1', 'sigmas':[item[-1] for item in cached], 'vae_seed_rule':'810000 + index', 'noise_seed_rule':'910000 + index', 'base_manifest_sha256':sha256(args.base_manifest), 'scores':scores, 'adapter_states':states, 'first_input_max_abs_delta_vs_base':effect, 'render_audit':result, 'provenance':provenance, 'limitations':['Existing expert checkpoints used a suspect training objective; this reselects but does not retrain them.', 'This high-noise-only diagnostic does not measure generated-video physics or low-noise transformer performance.']}
    (args.output/'heldout_comparison.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__ == '__main__': main()
