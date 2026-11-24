"""Build immutable, balanced real pool-table composition manifests."""
from __future__ import annotations
import argparse, hashlib, json, math, tarfile
from collections import defaultdict
from pathlib import Path
from video_physical.phyco_dataset import SampleRef, extract_selection
from .conversion import convert_97

ROOT=Path('/home/vault/v123be/v123be36/phyco_kubric/pool_table_force')
OUT=Path('video_physical/lora_composition_study/data/composition_v1')
COUNTS={'train':800,'validation':192,'test':384}
PER_CELL={'validation':6,'test':12}

def direction(v):
    a=(math.degrees(math.atan2(float(v[1]),float(v[0])))+360)%360
    return 'right' if a<45 or a>=315 else 'up' if a<135 else 'left' if a<225 else 'down'
def object_field(meta, field):
    data=meta.get('object_data',{}); values=data.get(field,[])
    return float(values[0]) if isinstance(values,list) and values else float(meta.get(field))
def row(meta, archive, date, uid):
    force=meta.get('applied_forces_simulator', meta.get('forces',[]))[0]
    return {'scenario':'pool_table_force','archive':str(archive),'date':date,'uuid':uid,
            'sample_id':f'pool_table_force:{date}:{uid}','force':float(force.get('force_magnitude',force.get('magnitude'))),
            'direction':direction(force.get('force_vector_world',force.get('direction'))),
            'friction':float(meta['pool_table_friction']),'restitution':float(meta['pool_table_restitution'])}
def rank(x): return hashlib.sha256(('composition_v1:'+x['sample_id']).encode()).hexdigest()
def bands(rows, field):
    vals=sorted(r[field] for r in rows); lo,hi=vals[len(vals)//4],vals[(3*len(vals))//4]
    for r in rows: r[field+'_band']='low' if r[field]<=lo else 'high' if r[field]>=hi else None
def caption(r, expert=None):
    full=f"A pool ball is pushed {r['force_band']} force toward the {r['direction']} on a {r['friction_band']} friction table with {r['restitution_band']} restitution."
    if expert is None: return full
    return {'force':f"A pool ball is pushed with {r['force_band']} force toward the {r['direction']}.",
            'friction':f"A pool ball moves on a table with {r['friction_band']} friction.",
            'restitution':f"A pool ball collides with {r['restitution_band']} restitution."}[expert]
def scan():
    rows=[]
    for archive in sorted(ROOT.glob('20*.tar.gz')):
        with tarfile.open(archive,'r:gz') as h:
            for m in h:
                if not m.isfile() or not m.name.endswith('/metadata.json'): continue
                try: rows.append(row(json.load(h.extractfile(m)),archive,m.name.split('/')[0],m.name.split('/')[-2]))
                except (KeyError,IndexError,TypeError,ValueError): pass
    for key in ('force','friction','restitution'): bands(rows,key)
    return [r for r in rows if all(r[k+'_band'] for k in ('force','friction','restitution'))]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=OUT); p.add_argument('--extract',action='store_true'); a=p.parse_args()
    rows=scan(); cells=defaultdict(list)
    for r in rows: cells[(r['force_band'],r['friction_band'],r['restitution_band'],r['direction'])].append(r)
    # Validation/test are exactly balanced across all 32 control cells.  Training
    # preserves every cell, then fills its remaining budget from cells with capacity.
    selected={k:[] for k in COUNTS}; remaining={}
    for cell, items in sorted(cells.items()):
        ordered=sorted(items,key=rank); held=sum(PER_CELL.values())
        if len(ordered)<held: raise RuntimeError(f'Cell {cell} has {len(ordered)}, needs {held}')
        for split, count in PER_CELL.items():
            for r in ordered[:count]: r['split']=split; r['caption']=caption(r); selected[split].append(r)
            ordered=ordered[count:]
        remaining[cell]=ordered
    if len(selected['validation']) != COUNTS['validation'] or len(selected['test']) != COUNTS['test']:
        raise AssertionError('Unexpected control-cell count')
    # A first balanced allocation keeps 25 examples/cell where availability permits.
    for cell in sorted(remaining):
        take=min(COUNTS['train']//len(remaining),len(remaining[cell]))
        for r in remaining[cell][:take]: r['split']='train'; r['caption']=caption(r); selected['train'].append(r)
        remaining[cell]=remaining[cell][take:]
    # Deterministically consume surplus until the exact global training target is met.
    while len(selected['train']) < COUNTS['train']:
        progressed=False
        for cell in sorted(remaining, key=lambda c: (-len(remaining[c]), c)):
            if remaining[cell] and len(selected['train']) < COUNTS['train']:
                r=remaining[cell].pop(0); r['split']='train'; r['caption']=caption(r); selected['train'].append(r); progressed=True
        if not progressed: raise RuntimeError('Not enough disjoint training examples')
    a.output.mkdir(parents=True,exist_ok=True); man=a.output/'manifests'; man.mkdir(exist_ok=True)
    for split,rs in selected.items(): (man/f'{split}.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rs))
    (man/'summary.json').write_text(json.dumps({'version':'composition_v1','counts':{k:len(v) for k,v in selected.items()},'cells':len(cells),'frames':97,'fps':12},indent=2)+'\n')
    if not a.extract: print(json.dumps({'manifests':str(man),'counts':{k:len(v) for k,v in selected.items()}})); return
    refs={s:[SampleRef('pool_table_force',r['archive'],r['date'],r['uuid']) for r in rs] for s,rs in selected.items()}
    extracted=extract_selection(refs,a.output); lookup={r['sample_id']:r for rs in selected.values() for r in rs}
    converted=[]
    for record in extracted:
        source=lookup[record['sample_id']]; record['caption']=source['caption']; record['source_files']=record['files']
        converted.append(convert_97(record,a.output/'clips_12fps'))
    for expert in ('force','friction','restitution'):
        rows=[]
        for r in converted:
            src=lookup[r['sample_id']]; rows.append(r | {'split':expert,'expert':expert,'caption':caption(src,expert),'prompt':caption(src,expert),'conditions':{k:src.get(k+'_band','na') for k in ('force','friction','restitution')} | {'direction':src['direction'],'deformation':'na'}})
        (man/f'expert_{expert}.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows if lookup[r['sample_id']]['split']=='train'))
    (man/'composition_clips.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in converted))
    print(json.dumps({'converted':len(converted),'manifest':str(man/'composition_clips.jsonl')}))
if __name__=='__main__': main()
