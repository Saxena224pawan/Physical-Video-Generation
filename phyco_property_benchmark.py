"""Freeze metadata-stratified PhyCo benchmark selections before LoRA training."""
from __future__ import annotations

import argparse, hashlib, json, math, tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/vault/v123be/v123be36/phyco_kubric')
SPECS = {
    'restitution': ('ball_drop_v2', 'ball', 'restitution'),
    'friction': ('friction_slide_flat_v2', 'sliding_object', 'friction'),
    'deformation': ('ball_drop_soft_v4', 'ball', 'neo_hookean_mu'),
}

def rank(row): return hashlib.sha256(('phyco-benchmark-v1:'+row['sample_id']).encode()).hexdigest()
def object_value(meta, kind, field):
    data=meta['object_data']; types=data['type']; idx=types.index(kind)
    return float(data[field][idx])
def direction(vec):
    angle=(math.degrees(math.atan2(float(vec[1]),float(vec[0])))+360)%360
    return ('right' if angle<45 or angle>=315 else 'up' if angle<135 else 'left' if angle<225 else 'down')
def scan_scenario(name):
    rows=[]
    for archive in sorted((ROOT/name).glob('*.tar.gz')):
        if archive.name=='data_stats_json.tar.gz': continue
        with tarfile.open(archive,'r:gz') as handle:
            for member in handle:
                if not member.isfile() or not member.name.endswith('/metadata.json'): continue
                meta=json.load(handle.extractfile(member)); parts=member.name.split('/'); uid=parts[-2]
                row={'scenario':name,'archive':str(archive),'date':parts[0],'uuid':uid,'sample_id':f'{name}:{parts[0]}:{uid}'}
                try:
                    if name=='friction_slide_flat_force_v3':
                        force=meta['applied_forces_simulator'][0]; row['value']=float(force['force_magnitude']); row['direction']=direction(force['force_vector_world'])
                    else:
                        kind,field=SPECS[[key for key,val in SPECS.items() if val[0]==name][0]][1:]; row['value']=object_value(meta,kind,field)
                except (KeyError, ValueError, IndexError, TypeError): continue
                rows.append(row)
    return rows
def band(rows, low_n, high_n, extra=None):
    ordered=sorted(rows,key=lambda r:r['value']); quart=max(1,len(ordered)//4)
    low=sorted(ordered[:quart],key=rank)[:low_n]; high=sorted(ordered[-quart:],key=rank)[:high_n]
    for r in low: r['condition']='low'
    for r in high: r['condition']='high'
    return low+high
def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('video_physical/data/phyco_benchmark/manifests/benchmark_selection.jsonl')); p.add_argument('--per-band',type=int,default=40); p.add_argument('--force-per-cell',type=int,default=20); a=p.parse_args()
    selected=[]
    for category,(scenario,_,_) in SPECS.items():
        rows=scan_scenario(scenario); chosen=band(rows,a.per_band,a.per_band)
        for r in chosen: r['category']=category
        selected+=chosen; print(category,len(rows),len(chosen),flush=True)
    force=scan_scenario('friction_slide_flat_force_v3')
    for direct in ('right','up','left','down'):
        chosen=band([r for r in force if r['direction']==direct],a.force_per_cell,a.force_per_cell)
        for r in chosen: r['category']='force'
        selected+=chosen
    if len({r['sample_id'] for r in selected})!=len(selected): raise RuntimeError('Benchmark samples are not unique')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in selected))
    summary=defaultdict(lambda: defaultdict(int))
    for r in selected: summary[r['category']][r['condition']]+=1
    (a.output.parent/'benchmark_summary.json').write_text(json.dumps({'selection_version':'phyco-benchmark-v1','samples':len(selected),'by_category_condition':summary},default=lambda x:dict(x),indent=2)+'\n')
    print(json.dumps({'samples':len(selected),'summary':summary},default=lambda x:dict(x),indent=2))
if __name__=='__main__': main()
