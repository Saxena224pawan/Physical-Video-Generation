"""Describe generated-video image motion using TAPNext++ grid-point tracks."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from .a14b_v1_safety import sha256
from .motion_tracker_evaluator import read_video
from .render_a14b_comparison import RUNS, heldout_cells
from .tapnextpp_motion import CHECKPOINT, TAPNET, query_points, track_frames

# ZipLoRA remains render-only.
METHODS = ('base', 'force_expert', 'friction_expert', 'restitution_expert', 'task_arithmetic', 'lorahub', 'ties', 'dare_ties', 'router')


def motion_score(tracks, width, height, fps):
    """Mean visible adjacent-point speed in percent of frame diagonal per second."""
    if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid video dimensions or FPS')
    speeds = []
    eligible = 0
    for track in tracks:
        for a, b in zip(track, track[1:]):
            eligible += 1
            if all(p['visible'] and p['in_frame'] for p in (a, b)):
                distance = math.hypot(b['x'] - a['x'], b['y'] - a['y'])
                if not math.isfinite(distance): raise ValueError('Non-finite track coordinate')
                speeds.append(distance * fps * 100 / math.hypot(width, height))
    return {'motion_score_percent_frame_diagonal_per_second': sum(speeds)/len(speeds) if speeds else None,
            'visible_adjacent_pairs': len(speeds), 'possible_adjacent_pairs': eligible,
            'visible_pair_fraction': len(speeds)/eligible if eligible else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--output', type=Path, default=RUNS/'evaluation_v1_repaired_diagnostic')
    args = parser.parse_args()
    rows = heldout_cells()
    if not 0 <= args.index < len(rows): parser.error('index out of range')
    row = rows[args.index]
    case = f"{args.index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
    destination = args.output/'motion_scores'/f'{case}.json'
    if destination.exists(): raise FileExistsError(f'Output already exists: {destination}')
    if not CHECKPOINT.is_file(): raise FileNotFoundError(CHECKPOINT)
    sys.path.insert(0, str(TAPNET))
    import torch
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    model = TAPNextPP.from_checkpoint(str(CHECKPOINT), device='cuda', input_resolution=256)
    results = {}
    for method in METHODS:
        video = args.output/'renders'/case/f'{method}.mp4'
        meta = json.loads(video.with_suffix('.json').read_text())
        digest = sha256(video)
        if meta.get('video_sha256') != digest or meta.get('method') != method or meta.get('sample_id') != row['sample_id']:
            raise ValueError(f'Invalid render provenance: {video}')
        frames, fps = read_video(video)
        height, width = frames[0].shape[:2]
        if len(frames) != 97 or (width, height) != (448, 256) or abs(fps - 12) > .01:
            raise ValueError(f'Unexpected render format: {video}')
        points = query_points(width, height, 4, None)
        with torch.no_grad(): tracks = track_frames(model, frames, points)
        results[method] = {'video_sha256': digest, **motion_score(tracks, width, height, fps)}
    report = {'schema_version': 1, 'sample_id': row['sample_id'], 'case': case,
              'tracker': 'TAPNext++ 256', 'checkpoint_sha256': sha256(CHECKPOINT),
              'grid': '4x4 first-frame image points', 'results': results,
              'interpretation': 'Descriptive image motion, not a loss or a quality or physical-correctness score. Background, camera motion, occlusion and tracker errors affect results. Greater is not necessarily better.'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(destination)

if __name__ == '__main__': main()
