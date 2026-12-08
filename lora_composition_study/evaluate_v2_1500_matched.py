"""Score the V2 step-1500 merge renders against the frozen V1 base records."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2

from .evaluate_generated_physics import paired_vs_base, read_video, summarize, track_ball, trajectory_features
from .render_comparison_v2 import cells

STUDY = Path('video_physical/lora_composition_study')
RUNS = STUDY / 'runs/wan22_t2v_a14b'
BASE = RUNS / 'evaluation_v3_multiseed'
RENDERS = Path('/home/vault/v123be/v123be36/video_physical/composition_v2_diverse/renders_v1_matched_1500')
OUTPUT = RUNS / 'evaluation_v2_1500_matched/generated_physics'
METHODS = ('task_arithmetic', 'lorahub', 'router', 'ties', 'dare_ties', 'ziplora', 'cat_soup', 'knots_ties', 'knots_dare_ties')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def case_name(i, row):
    return f"{i:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"


def baseline():
    path = BASE / 'generated_physics/per_video.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get('method') == 'base']
    lookup = {(r['seed_index'], r['sample_id']): r for r in rows}
    if len(rows) != 256 or len(lookup) != 256:
        raise ValueError('Frozen base must contain exactly 256 unique records')
    return lookup


def score(method, limit):
    if method not in METHODS:
        raise ValueError(method)
    reference = baseline()
    chosen = cells()
    if len(chosen) != 32:
        raise ValueError('Expected 32 frozen prompt cells')
    results = []
    for seed in range(8):
        for i, row in enumerate(chosen):
            if limit is not None and len(results) >= limit:
                return results
            case = case_name(i, row)
            folder = RENDERS / method / f'seed_{seed:02d}' / case
            video, meta = folder / 'video.mp4', folder / 'video.json'
            base_meta = BASE / 'renders' / f'seed_{seed:02d}' / case / 'base.json'
            if not video.is_file() or not meta.is_file() or not base_meta.is_file():
                raise FileNotFoundError(f'Missing render or metadata for {folder}')
            m, b = json.loads(meta.read_text()), json.loads(base_meta.read_text())
            keys = ('base_id', 'sample_id', 'prompt', 'conditions', 'seed', 'seed_index', 'cell_index', 'frames', 'fps', 'height', 'width')
            if any(m.get(k) != b.get(k) for k in keys) or m.get('method') != method or m.get('expert_checkpoint_steps') != 1500 or m.get('dataset') != 'composition_v2_diverse':
                raise ValueError(f'Provenance or paired render metadata mismatch: {folder}')
            if sha(video) != m.get('video_sha256'):
                raise ValueError(f'Video hash mismatch: {video}')
            ref = reference[(seed, row['sample_id'])]
            if ref.get('conditions') != m['conditions'] or ref.get('base_id') != m['base_id']:
                raise ValueError('Baseline tracker records do not match render metadata')
            entry = {'base_id': m['base_id'], 'method': method, 'sample_id': row['sample_id'],
                     'case': case, 'seed_index': seed, 'conditions': m['conditions'], 'video': str(video),
                     'video_sha256': m['video_sha256'], 'adapter_sha256': m['adapter_sha256'],
                     'ground_truth': ref['ground_truth']}
            try:
                frames, fps = read_video(video)
                if len(frames) != 97 or abs(fps - 12) > 0.05:
                    raise ValueError(f'Expected 97 frames at 12 fps: {video}')
                track = track_ball(frames)
                entry.update({'decoded_frames': len(frames), 'fps': fps, 'track': track,
                              'features': trajectory_features(track['detections'], track.get('frame_size', [448, 256]), row['direction'])})
            except (FileNotFoundError, cv2.error, OSError) as exc:
                entry.update({'decoded_frames': 0, 'track': {'detections': [], 'coverage': 0.0},
                              'features': {'track_coverage': 0.0, 'scorable': False}, 'error': str(exc)})
            results.append(entry)
            print(f'{method}: {len(results)}/256 seed={seed} cell={i}', flush=True)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('score', 'aggregate'))
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--limit', type=int)
    p.add_argument('--output', type=Path, default=OUTPUT)
    a = p.parse_args()
    if a.stage == 'score':
        method = a.method or METHODS[int(os.environ['SLURM_ARRAY_TASK_ID'])]
        rows = score(method, a.limit)
        a.output.mkdir(parents=True, exist_ok=True)
        target = a.output / f'{method}.jsonl'
        with target.open('x') as out:
            for row in rows:
                out.write(json.dumps(row, sort_keys=True) + '\n')
        return
    base = list(baseline().values())
    records = {'base': base}
    for method in METHODS:
        path = a.output / f'{method}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != 256 or len({(r['seed_index'], r['sample_id']) for r in rows}) != 256 or any(r['method'] != method for r in rows):
            raise ValueError(f'Incomplete method records: {path}')
        records[method] = rows
    report = {'base_id': 'wan22_t2v_a14b', 'dataset': 'composition_v2_diverse',
              'expert_checkpoint_steps': 1500, 'prompt_dataset': 'composition_v1_heldout',
              'caveat': '49-frame expert training; 97-frame generated videos; tracker metrics are proxies, not ground truth',
              'baseline_per_video': str(BASE / 'generated_physics/per_video.jsonl'),
              'baseline_sha256': sha(BASE / 'generated_physics/per_video.jsonl'),
              'methods': {name: summarize(rows) for name, rows in records.items()},
              'paired_vs_base': {name: paired_vs_base(rows, base) for name, rows in records.items() if name != 'base'}}
    with (a.output / 'report.json').open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
