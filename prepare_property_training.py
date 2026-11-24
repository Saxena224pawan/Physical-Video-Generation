"""Prepare disjoint 200-clip, property-conditioned PhyCo training sets."""
import json
from pathlib import Path
from video_physical.phyco_property_benchmark import scan_scenario, band
from video_physical.phyco_dataset import SampleRef, extract_selection
from video_physical.phyco_normalize import normalize_sample
from video_physical.phyco_convert import convert_record

OUT=Path('video_physical/data/phyco_properties')
BENCH=Path('video_physical/data/phyco_benchmark/manifests/benchmark_selection.jsonl')
def main():
    held={json.loads(x)['sample_id'] for x in BENCH.read_text().splitlines() if x}
    groups=[]
    for category,scenario,n in [('restitution','ball_drop_v2',100),('friction','friction_slide_flat_v2',100),('deformation','ball_drop_soft_v4',100)]:
        rows=[r for r in scan_scenario(scenario) if r['sample_id'] not in held]
        for r in band(rows,n,n): r['category']=category
        groups += rows[:0] # keeps intent explicit
        groups += band(rows,n,n)
        for r in groups[-2*n:]: r['category']=category
    force=[r for r in scan_scenario('friction_slide_flat_force_v3') if r['sample_id'] not in held]
    for d in ('right','up','left','down'):
        chosen=band([r for r in force if r['direction']==d],25,25)
        for r in chosen: r['category']='force'
        groups+=chosen
    if len(groups)!=800 or len({r['sample_id'] for r in groups})!=800: raise RuntimeError(f'Invalid training selection: {len(groups)}')
    selection={}
    labels={}
    for r in groups:
        split=r['category']; selection.setdefault(split,[]).append(SampleRef(r['scenario'],r['archive'],r['date'],r['uuid']))
        labels[r['sample_id']]=r
    raw=extract_selection(selection,OUT)
    normalized=[]
    for r in raw:
        item=normalize_sample(r); item['sample_json']=str(Path(r['sample_dir'])/'sample.json'); Path(item['sample_json']).write_text(json.dumps(item,indent=2)+'\n')
        lab=labels[item['sample_id']]; c=lab['category']; cond=lab['condition']
        if c=='restitution': item['caption']=f'A rigid ball falls onto a platform and has {cond} restitution.'
        elif c=='friction': item['caption']=f'A rectangular brick slides on a flat surface with {cond} friction.'
        elif c=='deformation': item['caption']=f'A deformable elastic ball falls onto a surface with {cond} stiffness.'
        else: item['caption']=f'A brick is pushed with {cond} force toward the {lab["direction"]}.'
        item['split']=c; normalized.append(item)
    mp=OUT/'manifests'/'training_normalized.jsonl'; mp.parent.mkdir(parents=True,exist_ok=True); mp.write_text(''.join(json.dumps(x)+'\n' for x in normalized))
    converted=[convert_record(x,OUT/'training_12fps') for x in normalized]
    op=OUT/'manifests'/'training_manifest.jsonl'; op.write_text(''.join(json.dumps(x)+'\n' for x in converted))
    print(json.dumps({'training_samples':len(converted),'manifest':str(op)}))
if __name__=='__main__': main()
