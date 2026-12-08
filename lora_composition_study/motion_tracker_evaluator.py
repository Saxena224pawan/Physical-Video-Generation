"""Track one video and evaluate its ball trajectory against manual annotations.

Example: python -m video_physical.lora_composition_study.motion_tracker_evaluator
    analyze path/to/video.mp4 --output path/to/review
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def trajectory_stats(points, fps):
    """Image-space descriptive metrics; no claim of physical correctness."""
    found = [(i, p) for i, p in enumerate(points) if p is not None]
    result = {'frames': len(points), 'detected_frames': len(found),
              'coverage': len(found)/len(points) if points else None,
              'displacement_pixels': None, 'direction_screen': None,
              'median_adjacent_speed_pixels_per_second': None}
    if len(found) >= 2:
        first, last = found[0][1], found[-1][1]
        dx, dy = last['x']-first['x'], last['y']-first['y']
        result['displacement_pixels'] = math.hypot(dx, dy)
        result['direction_screen'] = {'dx_pixels': dx, 'dy_pixels': dy, 'y_axis': 'down'}
    speeds = [math.hypot(b['x']-a['x'], b['y']-a['y'])*fps
              for a,b in zip(points,points[1:]) if a is not None and b is not None]
    if speeds: result['median_adjacent_speed_pixels_per_second'] = median(speeds)
    return result


def compare_annotations(points, reference, video_hash, frame_size, threshold):
    """Compare only explicitly annotated frames, without interpolating labels.

    visible=false means the reviewer explicitly says the ball is not visible;
    omitted frames are unreviewed. A detection is correct only when it falls
    within threshold pixels of a visible annotated center.
    """
    if not math.isfinite(threshold) or threshold <= 0: raise ValueError('threshold must be positive')
    if reference.get('video_sha256') != video_hash: raise ValueError('Reference video hash does not match')
    if reference.get('frame_size') != list(frame_size): raise ValueError('Reference frame size does not match')
    labels = reference.get('annotations')
    if not isinstance(labels, list) or not labels: raise ValueError('Reference annotations must be a non-empty list')
    seen=set(); errors=[]; rows=[]; visible=0; invisible=0; detected_visible=0; hits=0; false_visible=0
    for label in labels:
        if not isinstance(label,dict): raise ValueError('Each annotation must be an object')
        i=label.get('frame'); is_visible=label.get('visible')
        if isinstance(i,bool) or not isinstance(i,int) or not 0 <= i < len(points) or i in seen: raise ValueError(f'Invalid or duplicate frame: {i}')
        if not isinstance(is_visible,bool): raise ValueError(f'Frame {i}: visible must be true or false')
        seen.add(i); prediction=points[i]; error=None
        if is_visible:
            x,y=label.get('x'),label.get('y')
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (x,y)) or not (0 <= x < frame_size[0] and 0 <= y < frame_size[1]):
                raise ValueError(f'Frame {i}: visible center must be within frame')
            visible+=1
            if prediction is not None:
                detected_visible+=1
                error=math.hypot(prediction['x']-x,prediction['y']-y); errors.append(error)
                hits+=error <= threshold
            status='missed' if prediction is None else ('hit' if error <= threshold else 'wrong_location')
        else:
            invisible+=1
            if prediction is not None: false_visible+=1
            status='correct_absence' if prediction is None else 'false_detection'
        rows.append({'frame':i, 'visible':is_visible, 'predicted':prediction is not None,
                     'error_pixels':error, 'status':status})
    return {'annotated_frames':len(labels),'visible_frames':visible,'not_visible_frames':invisible,
            'visible_frames_detected':detected_visible, 'visible_detection_rate':detected_visible/visible if visible else None,
            'correct_within_threshold':hits, 'localized_recall':hits/visible if visible else None,
            'false_detections_on_invisible_frames':false_visible,
            'false_detection_rate_on_invisible_frames':false_visible/invisible if invisible else None,
            'mean_error_pixels_on_detected_visible_frames':mean(errors) if errors else None,
            'median_error_pixels_on_detected_visible_frames':median(errors) if errors else None,
            'threshold_pixels':threshold, 'per_frame':sorted(rows,key=lambda row:row['frame'])}


def read_video(path):
    import cv2
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise ValueError(f'Cannot open video: {path}')
    fps=float(cap.get(cv2.CAP_PROP_FPS)); expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); frames=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frames.append(frame)
    finally: cap.release()
    if not frames or not math.isfinite(fps) or fps <= 0: raise ValueError('Video has no frames or valid FPS')
    if expected > 0 and len(frames) != expected: raise ValueError(f'Incomplete decode: {len(frames)} of {expected} frames')
    return frames,fps


def write_overlay(frames, points, fps, path):
    import cv2
    height,width=frames[0].shape[:2]
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened(): raise RuntimeError(f'Cannot create overlay: {path}')
    previous=None
    try:
        for index,(frame, point) in enumerate(zip(frames,points)):
            image=frame.copy()
            if point is None:
                previous=None; label='NO DETECTION'
            else:
                pos=(round(point['x']),round(point['y']))
                cv2.circle(image,pos,max(3,round(point.get('radius',4))),(0,255,255),2)
                cv2.circle(image,pos,2,(0,0,255),-1)
                if previous is not None: cv2.line(image,previous,pos,(0,255,0),2)
                previous=pos; label='TRACKED'
            cv2.putText(image,f'Frame {index}  {label}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            writer.write(image)
    finally: writer.release()


def analyze(video, output):
    from .evaluate_generated_physics import track_ball
    video=video.resolve(); output.mkdir(parents=True,exist_ok=True)
    output=output.resolve()
    artifacts = [output/name for name in ('track.json','track.csv','overlay.mp4','annotations_template.json')]
    if video in artifacts: raise ValueError('Output would overwrite input video')
    if any(path.exists() for path in artifacts): raise FileExistsError('Output artifacts already exist; choose a fresh output directory')
    frames,fps=read_video(video); height,width=frames[0].shape[:2]
    if any(f.shape[:2] != (height,width) for f in frames): raise ValueError('Frame dimensions change within video')
    result=track_ball(frames); points=result['detections']
    if len(points)!=len(frames): raise RuntimeError('Tracker did not return one entry per frame')
    digest=file_sha256(video)
    report={'schema_version':1,'video':str(video),'video_sha256':digest,'fps':fps,'frame_size':[width,height],
            'tracker':result.get('tracker'),'track':points,'summary':trajectory_stats(points,fps),
            'interpretation':'Unvalidated image-space measurements; coverage is not tracking accuracy or a physical score.'}
    (output/'track.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'track.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['frame','time_seconds','detected','x_pixels','y_pixels','radius_pixels'])
        for i,p in enumerate(points): writer.writerow([i,i/fps,p is not None,p['x'] if p else '',p['y'] if p else '',p.get('radius','') if p else ''])
    template={'video_sha256':digest,'frame_size':[width,height],'annotations':[],
              'instructions':'Add reviewed frames, e.g. {"frame": 0, "visible": true, "x": 120.5, "y": 82.0}, or {"frame": 1, "visible": false}. Frame indices start at zero. Omit unreviewed frames.'}
    (output/'annotations_template.json').write_text(json.dumps(template,indent=2)+'\n')
    write_overlay(frames,points,fps,output/'overlay.mp4')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('analyze',help='Track a video and write an overlay and annotation template')
    a.add_argument('video',type=Path); a.add_argument('--output',type=Path,required=True)
    c=sub.add_parser('compare',help='Compare a saved track with manually labelled frames')
    c.add_argument('--track',type=Path,required=True); c.add_argument('--reference',type=Path,required=True)
    c.add_argument('--output',type=Path,required=True); c.add_argument('--threshold',type=float,default=10.)
    args=p.parse_args()
    if args.command=='analyze':
        report=analyze(args.video,args.output); print(json.dumps(report['summary'],indent=2))
    else:
        if args.output.resolve() in (args.track.resolve(),args.reference.resolve()): raise ValueError('Output must not overwrite track or reference')
        track=json.loads(args.track.read_text()); reference=json.loads(args.reference.read_text())
        comparison=compare_annotations(track['track'],reference,track['video_sha256'],track['frame_size'],args.threshold)
        result={'schema_version':1,'track':str(args.track),'reference':str(args.reference),'video_sha256':track['video_sha256'],'comparison':comparison,
                'interpretation':'Accuracy on explicitly annotated frames only; not a physical-quality score.'}
        args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in comparison.items() if k!='per_frame'},indent=2))

if __name__=='__main__': main()
