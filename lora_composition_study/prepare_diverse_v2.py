"""Prepare a separated, real-time 49f/12fps PhyCo multi-scenario dataset.

This program never modifies source archives or existing benchmark manifests.
The scenario-derived event labels are candidates, not manually verified events.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path('/home/vault/v123be/v123be36/phyco_kubric')
STUDY = Path('/home/hpc/v123be/v123be36/video_physical/lora_composition_study')
OUTPUT = STUDY / 'data/composition_v2_diverse'
CLIPS = Path('/home/vault/v123be/v123be36/video_physical/composition_v2_diverse/clips_12fps')
SCENARIOS = ('pool_table_force', 'friction_slide_flat_v2', 'friction_slide_flat_force_v3',
             'ball_drop_v2', 'ball_drop_v3', 'ball_wall_collision')
REQUIRED = {'metadata.json', 'rgba.mp4'}
SEED = 'composition_v2_diverse_20261129'

def digest_file(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): sha.update(block)
    return sha.hexdigest()

def read_jsonl(path):
    with Path(path).open() as f: return [json.loads(x) for x in f if x.strip()]

def finite(value):
    try:
        n=float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError): return None

def object_value(meta, type_name, key):
    obj=meta.get('object_data', {}); types=obj.get('type', []); values=obj.get(key, [])
    if not isinstance(types,list) or not isinstance(values,list): return None
    try: return finite(values[types.index(type_name)])
    except (ValueError,IndexError): return None

def direction_image(meta):
    values=meta.get('applied_forces_image') or []
    if not values or not values[0].get('visible'): return None
    start=values[0].get('image_coordinates'); end=values[0].get('force_end_image_coordinates')
    if not isinstance(start,list) or not isinstance(end,list) or len(start)<2 or len(end)<2: return None
    try: dx,dy=float(end[0])-float(start[0]),float(end[1])-float(start[1])
    except (TypeError,ValueError): return None
    if not math.isfinite(dx) or not math.isfinite(dy) or math.hypot(dx,dy)<1e-8: return None
    return ('right' if dx>0 else 'left') if abs(dx)>=abs(dy) else ('down' if dy>0 else 'up')

def summarize_meta(scenario, meta):
    forces=meta.get('applied_forces_simulator') or []
    force=finite(forces[0].get('force_magnitude')) if forces and isinstance(forces[0],dict) else None
    if scenario=='pool_table_force': friction=finite(meta.get('pool_table_friction')); restitution=finite(meta.get('pool_table_restitution'))
    elif scenario=='friction_slide_flat_v2': friction=object_value(meta,'sliding_object','friction'); restitution=None
    elif scenario=='friction_slide_flat_force_v3': friction=object_value(meta,'brick','friction'); restitution=None
    elif scenario=='ball_drop_v2': friction=None; restitution=finite(meta.get('ball_restitution'))
    elif scenario=='ball_wall_collision': friction=None; restitution=finite(meta.get('ball_restitution'))
    else: friction=None; restitution=None
    experts=[]
    if scenario in ('pool_table_force','friction_slide_flat_force_v3') and force is not None: experts.append('force')
    if scenario in ('pool_table_force','friction_slide_flat_v2') and friction is not None: experts.append('friction')
    if scenario in ('pool_table_force','ball_drop_v2','ball_wall_collision') and restitution is not None: experts.append('restitution')
    if scenario in ('ball_drop_v2','ball_drop_v3'): experts.append('gravity')
    camera=meta.get('camera_diversity'); camera=camera if isinstance(camera,dict) else {}
    return {'force':force,'friction':friction,'restitution':restitution,'direction_image':direction_image(meta),
            'gravity_acceleration':None,'expert_candidates':experts,'event_verified':False,
            'composition_style':meta.get('composition_style',camera.get('composition_style')),
            'hdri_id':meta.get('hdri_id'),'object_types':meta.get('object_data',{}).get('type',[])}

def inventory(output):
    index_dir=output/'inventory'; index_dir.mkdir(parents=True,exist_ok=True)
    for scenario in SCENARIOS:
        for archive in sorted((ROOT/scenario).glob('2025*.tar.gz')):
            if archive.name.endswith('_test.tar.gz'): continue
            dest=index_dir/f'{scenario}__{archive.name[:-7]}.jsonl'
            meta_path=dest.with_suffix('.meta.json')
            stat=archive.stat()
            if dest.exists() and meta_path.exists():
                info=json.loads(meta_path.read_text())
                if info['size_bytes']!=stat.st_size or info['mtime_ns']!=stat.st_mtime_ns or info['index_sha256']!=digest_file(dest):
                    raise RuntimeError(f'Inventory or source changed: {archive}')
                print(f'skip existing inventory {archive}',flush=True); continue
            if dest.exists() or meta_path.exists(): raise RuntimeError(f'Incomplete inventory: {dest}')
            print(f'index start {archive}',flush=True)
            archive_hash=digest_file(archive); samples=defaultdict(lambda:{'files':set()})
            with tarfile.open(archive,'r|gz') as tar:
                for member in tar:
                    if not member.isfile(): continue
                    parts=PurePosixPath(member.name).parts
                    if len(parts)!=3: continue
                    date,uid,filename=parts
                    if filename not in REQUIRED and filename not in ('segmentation.mp4','depth.mp4','animation_data.pkl'): continue
                    info=samples[(date,uid)]; info['files'].add(filename)
                    if filename=='metadata.json':
                        try: info['metadata']=summarize_meta(scenario,json.load(tar.extractfile(member)))
                        except (ValueError,TypeError,KeyError) as exc: info['metadata_error']=str(exc)
            temp=dest.with_name(dest.name+'.tmp')
            with temp.open('x') as f:
                for (date,uid),sample in sorted(samples.items()):
                    files=sample['files']; row={'sample_id':f'{scenario}:{date}:{uid}', 'scenario':scenario,
                        'date':date,'uuid':uid,'archive':str(archive),'archive_sha256':archive_hash,
                        'files':sorted(files),'metadata_valid': 'metadata' in sample,
                        'index_usable':REQUIRED.issubset(files) and 'metadata' in sample}
                    row.update(sample.get('metadata',{})); f.write(json.dumps(row,sort_keys=True)+'\n')
            os.replace(temp,dest)
            meta_path.write_text(json.dumps({'archive':str(archive),'size_bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,
                'archive_sha256':archive_hash,'index_sha256':digest_file(dest),'samples':len(samples)},indent=2)+'\n')
            print(f'index done {archive} samples={len(samples)}',flush=True)

def exclusions():
    home=STUDY.parent
    paths=[STUDY/'data/composition_v1/manifests/validation.jsonl', STUDY/'data/composition_v1/manifests/test.jsonl',
           home/'data/phyco_benchmark/manifests/benchmark_selection.jsonl']
    ids=set()
    for p in paths:
        if not p.is_file(): raise FileNotFoundError(f'Missing frozen exclusion manifest: {p}')
        ids.update(r['sample_id'] for r in read_jsonl(p))
    pilot=home/'data/phyco_pilot/manifests/split_selection.json'
    if not pilot.is_file(): raise FileNotFoundError(pilot)
    data=json.loads(pilot.read_text())
    ids.update(r['sample_id'] for r in data.get('evaluator_test',[]))
    curated=[]
    for name in ('training_manifest.jsonl','curated_samples.jsonl','curated_normalized_samples.jsonl'):
        path=home/'data/phyco_pilot/manifests'/name
        if path.is_file():
            ids.update(r['sample_id'] for r in read_jsonl(path) if r.get('split')=='evaluator_test')
            curated.append(path)
    return ids,paths+[pilot]+curated

def select_records(rows, excluded, counts=(800,100,100)):
    selected=[]; seen=set()
    for scenario in SCENARIOS:
        candidates=[r for r in rows if r.get('scenario')==scenario and r.get('index_usable') and r['sample_id'] not in excluded and r.get('expert_candidates')]
        candidates.sort(key=lambda r:hashlib.sha256((SEED+':'+r['sample_id']).encode()).hexdigest())
        if len(candidates)<sum(counts): raise ValueError(f'{scenario}: only {len(candidates)} usable; need {sum(counts)}')
        ntrain,nval,ntest=counts
        for i,row in enumerate(candidates[:sum(counts)]):
            if row['sample_id'] in seen: raise ValueError(f'duplicate ID {row["sample_id"]}')
            seen.add(row['sample_id']); split='train' if i<ntrain else 'validation' if i<ntrain+nval else 'test'
            selected.append(dict(row,split=split))
    return selected

def train_thresholds(rows):
    result={}
    for scenario in SCENARIOS:
        result[scenario]={}
        for key in ('force','friction','restitution'):
            values=sorted(r[key] for r in rows if r['split']=='train' and r['scenario']==scenario and r.get(key) is not None)
            if values: result[scenario][key]={'q25':values[len(values)//4],'q75':values[(3*len(values))//4],'train_n':len(values)}
    return result

def select(output, counts):
    index_files=sorted((output/'inventory').glob('*.jsonl'))
    if not index_files: raise RuntimeError('No scenario inventory')
    expected=sum(len([p for p in (ROOT/s).glob('2025*.tar.gz') if not p.name.endswith('_test.tar.gz')]) for s in SCENARIOS)
    if len(index_files)!=expected: raise RuntimeError(f'Incomplete inventory {len(index_files)}/{expected}')
    excluded,exclusion_files=exclusions(); rows=[]
    for p in index_files: rows.extend(read_jsonl(p))
    picked=select_records(rows,excluded,counts); thresholds=train_thresholds(picked)
    out=output/'manifests'; out.mkdir(parents=True,exist_ok=False)
    for row in picked:
        bands={}
        for key in ('force','friction','restitution'):
            value=row.get(key); limits=thresholds[row['scenario']].get(key)
            bands[key]=None if value is None or limits is None else ('low' if value<=limits['q25'] else 'high' if value>=limits['q75'] else 'mid')
        row['bands']=bands
    for split in ('train','validation','test'):
        with (out/f'{split}_source.jsonl').open('x') as f:
            for row in picked:
                if row['split']==split: f.write(json.dumps(row,sort_keys=True)+'\n')
    (out/'control_thresholds_train_only.json').write_text(json.dumps(thresholds,indent=2,sort_keys=True)+'\n')
    (out/'selection_summary.json').write_text(json.dumps({'counts':dict(Counter(r['split'] for r in picked)),
        'by_scenario':dict(Counter(r['scenario'] for r in picked)), 'excluded_prior_heldout_ids':len(excluded),
        'exclusion_manifest_sha256':{str(p):digest_file(p) for p in exclusion_files},'seed':SEED,
        'grouping':'sample ID only; near-duplicate and scene-family grouping not yet validated',
        'event_labels':'scenario-derived candidates; not verified via segmentation or trajectories',
        'gravity':'falling behavior; variable gravity not established'},indent=2,sort_keys=True)+'\n')
    print((out/'selection_summary.json').read_text(),flush=True)

SCENE_TEXT={'pool_table_force':'A pool ball moves on a pool table.',
 'friction_slide_flat_v2':'A brick slides on a flat surface.',
 'friction_slide_flat_force_v3':'A force pushes a brick on a flat surface.',
 'ball_drop_v2':'A ball falls onto a platform.', 'ball_drop_v3':'Multiple balls fall onto a platform.',
 'ball_wall_collision':'A ball moves toward a wall.'}

def make_caption(row, expert):
    text=SCENE_TEXT[row['scenario']]; band=row['bands'].get(expert)
    if expert=='gravity': return text+' Gravity-driven falling motion.'
    if expert=='force':
        if band in ('low','high'): text+=f' The applied force magnitude is {band}.'
        if row.get('direction_image'): text+=f' The force points {row["direction_image"]} on screen.'
    elif band in ('low','high'): text+=f' The {expert} is {band}.'
    return text

def convert_video(source,dest):
    import cv2
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(source)); fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if abs(fps-24)>0.1 or count<97:
        cap.release(); raise ValueError(f'Expected >=97 source frames at 24fps; got {count} at {fps}')
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),12,(448,256))
    if not writer.isOpened(): cap.release(); raise RuntimeError('Cannot open video writer')
    kept=0
    try:
        for i in range(97):
            ok,frame=cap.read()
            if not ok: raise ValueError(f'Failed to decode frame {i}')
            if i%2==0: writer.write(cv2.resize(frame,(448,256))); kept+=1
    finally: cap.release(); writer.release()
    if kept!=49: raise ValueError(f'Expected 49 frames, wrote {kept}')
    verify=cv2.VideoCapture(str(dest)); decoded=0
    try:
        while True:
            ok,_=verify.read()
            if not ok: break
            decoded+=1
        out_fps=verify.get(cv2.CAP_PROP_FPS)
    finally: verify.release()
    if decoded!=49 or abs(out_fps-12)>0.01: raise ValueError(f'Converted decode check failed: {decoded} frames at {out_fps}')
    return {'source_frame_count':count,'source_fps':fps,'source_frame_indices':list(range(0,97,2)),
            'frame_count':49,'fps':12,'width':448,'height':256}

def convert(output, clips, limit_per_scenario=None):
    manifest_dir=output/'manifests'; rows=[]
    for split in ('train','validation','test'): rows.extend(read_jsonl(manifest_dir/f'{split}_source.jsonl'))
    selected=rows
    if limit_per_scenario is not None:
        counts=Counter(); selected=[]
        for row in rows:
            if counts[row['scenario']]<limit_per_scenario:
                selected.append(row); counts[row['scenario']]+=1
    by_archive=defaultdict(dict)
    for row in selected: by_archive[row['archive']][(row['date'],row['uuid'])]=row
    clips.mkdir(parents=True,exist_ok=True); results=output/'conversion_results.jsonl'
    existing=read_jsonl(results) if results.exists() else []
    done={r['sample_id']:r for r in existing if r['status']=='ok'}
    expected={r['sample_id'] for r in rows}
    if len(done)!=sum(r['status']=='ok' for r in existing) or not set(done)<=expected: raise ValueError('Existing conversion journal has duplicate/unexpected IDs')
    for record in done.values():
        p=Path(record['video'])
        if not p.is_file() or p.stat().st_size!=record['video_size_bytes'] or digest_file(p)!=record['video_sha256']:
            raise RuntimeError(f'Previously converted clip missing or changed: {p}')
    failures=0
    with results.open('a',buffering=1) as journal, tempfile.TemporaryDirectory(prefix='phyco_v2_') as work:
        for archive,wanted in sorted(by_archive.items()):
            pending={key:r for key,r in wanted.items() if r['sample_id'] not in done}
            if not pending: continue
            print(f'convert archive {archive} pending={len(pending)}',flush=True)
            found=set()
            with tarfile.open(archive,'r|gz') as tar:
                for member in tar:
                    if not member.isfile(): continue
                    parts=PurePosixPath(member.name).parts
                    if len(parts)!=3 or parts[2]!='rgba.mp4' or (parts[0],parts[1]) not in pending: continue
                    row=pending[(parts[0],parts[1])]; found.add((parts[0],parts[1]))
                    target=clips/row['split']/f'{row["sample_id"].replace(":","__")}.mp4'; target.parent.mkdir(parents=True,exist_ok=True)
                    record={'sample_id':row['sample_id'],'split':row['split'],'status':'error'}
                    try:
                        if target.exists(): raise FileExistsError(f'Unjournaled clip already exists: {target}')
                        if member.size>100*1024*1024: raise ValueError('Source clip exceeds safety size limit')
                        source=Path(work)/'source.mp4'; tmp=Path(work)/'converted.mp4'
                        with tar.extractfile(member) as src, source.open('wb') as dst:
                            while chunk:=src.read(1024*1024): dst.write(chunk)
                        timing=convert_video(source,tmp)
                        # Publish only complete files; an interrupted copy cannot masquerade as a clip.
                        staged = None
                        try:
                            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.v2_convert_', delete=False) as dst:
                                staged = Path(dst.name)
                                with tmp.open('rb') as src:
                                    while chunk:=src.read(1024*1024): dst.write(chunk)
                            os.link(staged, target)
                        finally:
                            if staged is not None: staged.unlink(missing_ok=True)
                        record.update({'status':'ok','video':str(target),'video_size_bytes':target.stat().st_size,
                                       'video_sha256':digest_file(target),'timing':timing})
                    except Exception as exc:
                        failures+=1; record['error']=f'{type(exc).__name__}: {exc}'
                    journal.write(json.dumps(record,sort_keys=True)+'\n'); journal.flush()
                    if len(found)%50==0: print(f'archive progress {len(found)}/{len(pending)} failures={failures}',flush=True)
                    if len(found)==len(pending): break
            missing=set(pending)-found
            if missing: failures+=len(missing); print(f'missing clips in {archive}: {len(missing)}',flush=True)
    if failures: raise RuntimeError(f'{failures} conversion failures; inspect journal before finalization')
    print('conversion stage completed',flush=True)

def finalize(output):
    man=output/'manifests'; source=[]
    for split in ('train','validation','test'): source.extend(read_jsonl(man/f'{split}_source.jsonl'))
    records=read_jsonl(output/'conversion_results.jsonl'); good={r['sample_id']:r for r in records if r['status']=='ok'}
    if len(good)!=len(source) or len({r['sample_id'] for r in source})!=len(source): raise RuntimeError(f'Incomplete conversion {len(good)}/{len(source)}')
    hashes=defaultdict(set)
    for row in source: hashes[good[row['sample_id']]['video_sha256']].add(row['split'])
    across=[v for v in hashes.values() if len(v)>1]
    if across: raise RuntimeError(f'{len(across)} exact converted video hashes cross splits')
    for split in ('train','validation','test'):
        target=man/f'{split}_clips.jsonl'
        if target.exists(): raise FileExistsError(target)
        with target.open('x') as f:
            for row in source:
                if row['split']!=split: continue
                clip=good[row['sample_id']]; f.write(json.dumps(row|{'video':clip['video'],'video_sha256':clip['video_sha256'],'timing':clip['timing']},sort_keys=True)+'\n')
    for expert in ('gravity','force','friction','restitution'):
        target=man/f'expert_{expert}_candidate.jsonl'
        with target.open('x') as f:
            for row in source:
                if row['split']=='train' and expert in row['expert_candidates']:
                    clip=good[row['sample_id']]; f.write(json.dumps(row|{'video':clip['video'],'video_sha256':clip['video_sha256'],
                        'expert':expert,'caption':make_caption(row,expert),'event_verified':False},sort_keys=True)+'\n')
    summary={'source_splits':dict(Counter(r['split'] for r in source)), 'scenario_counts':dict(Counter(r['scenario'] for r in source)),
      'expert_training_candidates':{e:sum(r['split']=='train' and e in r['expert_candidates'] for r in source) for e in ('gravity','force','friction','restitution')},
      'timing':'49 frames at 12 fps, even-indexed from 24 fps source, preserves ~4s',
      'readiness':'candidate data only; gravity/contact visibility and scene-family/near-duplicate split independence not validated',
      'license':'Local README declares CC BY-ND 4.0; verify terms before distribution'}
    (output/'dataset_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=('inventory','select','convert','finalize'))
    p.add_argument('--output',type=Path,default=OUTPUT); p.add_argument('--clips',type=Path,default=CLIPS)
    p.add_argument('--per-scenario',nargs=3,type=int,default=(800,100,100),metavar=('TRAIN','VAL','TEST'))
    p.add_argument('--limit-per-scenario',type=int,default=None,help='convert only this many selected samples per scenario for a smoke test')
    args=p.parse_args()
    if args.stage=='inventory': inventory(args.output)
    elif args.stage=='select': select(args.output,tuple(args.per_scenario))
    elif args.stage=='convert':
        if args.limit_per_scenario is not None and args.limit_per_scenario<1: p.error('--limit-per-scenario must be positive')
        convert(args.output,args.clips,args.limit_per_scenario)
    else: finalize(args.output)

if __name__=='__main__': main()
