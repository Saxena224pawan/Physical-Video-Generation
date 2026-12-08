"""Run the official TAPNext++ model on arbitrary video points."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from .motion_tracker_evaluator import file_sha256, read_video, trajectory_stats

STUDY = Path(__file__).resolve().parent
TAPNET = STUDY / 'external/tapnet'
CHECKPOINT = STUDY / 'external/checkpoints/tapnextpp_ckpt.pt'


def query_points(width, height, grid, points):
    if points:
        coords = [(float(x), float(y)) for x,y in points]
    else:
        if not 1 <= grid <= 16: raise ValueError('grid size must be from 1 to 16')
        coords = [((x+.5)*width/grid, (y+.5)*height/grid) for y in range(grid) for x in range(grid)]
    if not coords or any(not math.isfinite(x) or not math.isfinite(y) or not 0 <= x < width or not 0 <= y < height for x,y in coords):
        raise ValueError('All query points must be finite and inside the first frame')
    return coords


def track_frames(model, frames, coords):
    """Use official BGR/display-coordinate wrapper; retain model visibility."""
    import numpy as np
    q = np.asarray(coords, dtype=np.float32)
    tracks = [[] for _ in coords]
    state = None
    height, width = frames[0].shape[:2]
    for i, frame in enumerate(frames):
        positions, visible, state = model.track_frame(frame, query_points_xy=q if i == 0 else None, state=state)
        if len(positions) != len(coords) or len(visible) != len(coords): raise RuntimeError('Model returned an unexpected number of tracks')
        for n, (pos, is_visible) in enumerate(zip(positions, visible)):
            x,y = float(pos[0]), float(pos[1])
            if not math.isfinite(x) or not math.isfinite(y): raise RuntimeError(f'Non-finite model position at frame {i}, point {n}')
            # Keep raw coordinates even for invisible points in the full JSON.
            tracks[n].append({'x':x, 'y':y, 'visible':bool(is_visible), 'in_frame':0 <= x < width and 0 <= y < height})
    return tracks


def write_overlay(frames, tracks, fps, output):
    import cv2
    height,width=frames[0].shape[:2]
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened(): raise RuntimeError(f'Cannot write {output}')
    previous=[None]*len(tracks)
    try:
        for i,frame in enumerate(frames):
            image=frame.copy()
            for n,trajectory in enumerate(tracks):
                point=trajectory[i]
                if not point['visible'] or not point['in_frame']:
                    previous[n]=None; continue
                xy=(round(point['x']),round(point['y']))
                color=((53*n+70)%255,(97*n+150)%255,(151*n+200)%255)
                if previous[n] is not None: cv2.line(image,previous[n],xy,color,1)
                cv2.circle(image,xy,3,color,-1)
                cv2.putText(image,str(n), (xy[0]+3,xy[1]-3),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1,cv2.LINE_AA)
                previous[n]=xy
            cv2.putText(image,f'Frame {i}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            writer.write(image)
    finally: writer.release()


def run(video, output, checkpoint, device, grid, points):
    import numpy as np
    video=video.resolve(); output=output.resolve(); checkpoint=checkpoint.resolve()
    if not checkpoint.is_file(): raise FileNotFoundError(f'TAPNext++ checkpoint missing: {checkpoint}')
    if not (TAPNET/'tapnet/tapnextpp/votsp2026/model.py').is_file(): raise FileNotFoundError(f'Official TAPNet checkout missing: {TAPNET}')
    if output.exists() and any(output.iterdir()): raise FileExistsError('Choose an empty output directory')
    frames,fps=read_video(video); h,w=frames[0].shape[:2]
    if any(f.shape[:2] != (h,w) for f in frames): raise ValueError('Frame dimensions change within video')
    coords=query_points(w,h,grid,points)
    sys.path.insert(0,str(TAPNET))
    try:
        import torch
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
    except ImportError as e:
        raise RuntimeError('Install the official TAPNet PyTorch dependencies in the selected runtime') from e
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable; request a GPU or use --device cpu')
    model=TAPNextPP.from_checkpoint(str(checkpoint),device=device,input_resolution=256)
    tracks=track_frames(model,frames,coords)
    output.mkdir(parents=True,exist_ok=True)
    vid_hash=file_sha256(video); checkpoint_hash=file_sha256(checkpoint)
    tracks_for_eval=[]
    for tr in tracks:
        tracks_for_eval.append([{'x':p['x'],'y':p['y']} if p['visible'] and p['in_frame'] else None for p in tr])
    report={'schema_version':1,'tracker':'TAPNext++ official PyTorch 256','video':str(video),'video_sha256':vid_hash,
            'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,'fps':fps,'frame_size':[w,h],
            'queries_xy':[list(p) for p in coords],'points':tracks,
            'interpretation':'Tracks represent initialized image points, not object identities, ball centers, or validated physical correctness.'}
    (output/'tracks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'tracks.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['frame','time_seconds','point_id','x_pixels','y_pixels','visible','in_frame'])
        for i in range(len(frames)):
            for n,track in enumerate(tracks):
                p=track[i]; writer.writerow([i,i/fps,n,p['x'],p['y'],p['visible'],p['in_frame']])
    (output/'points').mkdir(exist_ok=True)
    for n,trajectory in enumerate(tracks_for_eval):
        doc={'schema_version':1,'tracker':report['tracker'],'video':str(video),'video_sha256':vid_hash,'fps':fps,'frame_size':[w,h],
             'query_xy':list(coords[n]),'track':trajectory,'summary':trajectory_stats(trajectory,fps)}
        (output/'points'/f'point_{n:03d}.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    annotation={'video_sha256':vid_hash,'frame_size':[w,h],'annotations':[],
                'instructions':'Annotate one selected point independently in reviewed frames: {"frame":0,"visible":true,"x":10,"y":20}; omit unreviewed frames.'}
    (output/'annotations_template.json').write_text(json.dumps(annotation,indent=2)+'\n')
    write_overlay(frames,tracks,fps,output/'overlay.mp4')
    return {'frames':len(frames),'query_points':len(coords),'output':str(output),'visible_detections':sum(p['visible'] and p['in_frame'] for t in tracks for p in t)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT); p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--grid',type=int,default=4,help='Grid width/height, default 4 (16 points). Ignored when --point is supplied.')
    p.add_argument('--point',type=float,nargs=2,action='append',metavar=('X','Y'),help='First-frame pixel coordinates; repeat for multiple points')
    a=p.parse_args(); print(json.dumps(run(a.video,a.output,a.checkpoint,a.device,a.grid,a.point),indent=2))

if __name__=='__main__': main()
