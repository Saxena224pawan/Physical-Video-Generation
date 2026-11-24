"""Held-out denoising-loss diagnostic for frozen selected composition methods."""
from __future__ import annotations
import json
from pathlib import Path
from .run_composition_method import ROOT, records, setup, cache_validation, loss_for
from .methods.router import route

def selected(path):
 x=json.loads(path.read_text()); return x.get('selected_weights') or x.get('selected',{}).get('normalized_weights') or {}
def main():
 runs=ROOT/'runs/wan22_1_3b/a100_replica'; pipe,prov=setup(ROOT/'adapters/wan22_1_3b','wan22_1_3b'); cached=cache_validation(pipe,records(ROOT/'data/composition_v1/manifests/test.jsonl',32))
 for name,path in {'ties':runs/'ties/fused_adapter','dare_ties':runs/'dare_ties/fused_adapter','ziplora':runs/'ziplora/fused_pair_force_friction'}.items(): pipe.load_lora_weights(str(path),adapter_name=name)
 zr_raw=selected(runs/'ziplora_plus_restitution/method_summary.json'); zr={'ziplora':zr_raw.get('ziplora_force_friction',0.0),'restitution':zr_raw.get('restitution',0.0)}
 specs={'task_arithmetic':{'force':1/3**.5,'friction':1/3**.5,'restitution':1/3**.5},'lorahub':selected(runs/'lorahub/selected_weights.json'),'ties':{'ties':1.},'dare_ties':{'dare_ties':1.},'ziplora_force_friction':{'ziplora':1.},'ziplora_plus_restitution':zr}
 results={}
 # Base uses disabled adapters; score directly through loss_for's adapter path is unsuitable.
 for name,w in specs.items(): results[name]=loss_for(pipe,cached,tuple(k for k,v in w.items() if v>0),{k:v for k,v in w.items() if v>0})
 vals=[]
 for row,noisy,target,prompt,t in cached:
  names,_,w=route({'force':row['force_band'],'friction':row['friction_band'],'restitution':row['restitution_band']},.5); vals.append(loss_for(pipe,[(row,noisy,target,prompt,t)],names,w))
 results['router']=sum(vals)/len(vals)
 out=runs/'evaluation'; out.mkdir(exist_ok=True); (out/'heldout_denoising_diagnostic.json').write_text(json.dumps({'base_id':'wan22_1_3b','split':'held_out_test','case_count':len(cached),'metric':'mean flow-matching denoising MSE; diagnostic only','scores':results,'provenance':prov},indent=2)+'\n')
if __name__=='__main__': main()
