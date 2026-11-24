"""Generate a matched, qualitative 1.3B held-out visual suite."""
from __future__ import annotations
import argparse, json
from pathlib import Path

METHODS = {
    "base": {},
    "force_only": {"force": 1.0},
    "friction_only": {"friction": 1.0},
    "restitution_only": {"restitution": 1.0},
    "task_arithmetic": {"force": 1.0, "friction": 1.0, "restitution": 1.0},
}


def l2(weights: dict[str, float]) -> dict[str, float]:
    norm=sum(x*x for x in weights.values()) ** .5
    return {k:v/norm for k,v in weights.items()}


def chosen_cases(manifest: Path, count: int) -> list[dict]:
    rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    # One deterministic representative per control cell before reusing a cell.
    seen=set(); selected=[]
    for row in rows:
        key=(row['force_band'],row['friction_band'],row['restitution_band'],row['direction'])
        if key not in seen:
            selected.append(row); seen.add(key)
        if len(selected)==count: return selected
    return selected[:count]


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument('--base-id',default='wan22_1_3b')
    p.add_argument('--manifest',type=Path,default=Path('video_physical/lora_composition_study/data/composition_v1/manifests/test.jsonl'))
    p.add_argument('--output',type=Path,default=Path('video_physical/lora_composition_study/runs/wan22_1_3b/visualization_v1'))
    p.add_argument('--cases',type=int,default=8)
    p.add_argument('--seed',type=int,default=731000)
    args=p.parse_args()
    if args.base_id != 'wan22_1_3b': raise ValueError('This qualitative suite is intentionally restricted to completed 1.3B adapters')
    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    base=Path('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers')
    adapters=Path('video_physical/lora_composition_study/adapters')/args.base_id
    for name in ('force','friction','restitution'):
        run=json.loads((adapters/name/'run.json').read_text())
        if run.get('base_id') != args.base_id: raise RuntimeError(f'{name} is bound to {run.get("base_id")}, not {args.base_id}')
    cases=chosen_cases(args.manifest,args.cases)
    args.output.mkdir(parents=True,exist_ok=True)
    pipe=WanPipeline.from_pretrained(str(base),torch_dtype=torch.bfloat16).to('cuda')
    for name in ('force','friction','restitution'):
        pipe.load_lora_weights(str(adapters/name),adapter_name=name)
    for index,row in enumerate(cases):
        case_id=f'{index:02d}_{row["force_band"]}F_{row["friction_band"]}Mu_{row["restitution_band"]}E_{row["direction"]}'
        case_dir=args.output/case_id; case_dir.mkdir(exist_ok=True)
        for method,raw in METHODS.items():
            target=case_dir/f'{method}.mp4'
            weights=l2(raw) if raw else {}
            if target.exists(): continue
            if weights:
                names=tuple(weights)
                pipe.set_adapters(names,adapter_weights=[weights[name] for name in names])
            else:
                pipe.disable_lora()
            generator=torch.Generator('cuda').manual_seed(args.seed+index)
            frames=pipe(prompt=row['caption'],height=256,width=448,num_frames=97,num_inference_steps=20,guidance_scale=5.0,generator=generator).frames[0]
            export_to_video(frames,str(target),fps=12)
            (case_dir/f'{method}.json').write_text(json.dumps({'method':method,'base_id':args.base_id,'sample_id':row['sample_id'],'prompt':row['caption'],'conditions':{k:row[k] for k in ('force_band','friction_band','restitution_band','direction')},'seed':args.seed+index,'raw_weights':raw,'normalized_weights':weights,'frames':97,'fps':12,'height':256,'width':448,'steps':20,'guidance':5.0},indent=2)+'\n')
    (args.output/'suite_manifest.json').write_text(json.dumps({'base_id':args.base_id,'case_count':len(cases),'methods':list(METHODS),'seed_start':args.seed,'purpose':'qualitative matched visualization; not a final five-method score benchmark'},indent=2)+'\n')

if __name__=='__main__': main()
