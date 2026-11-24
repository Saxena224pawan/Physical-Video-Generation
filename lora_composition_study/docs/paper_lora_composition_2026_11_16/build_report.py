"""Build data-derived tables/figures for the paper; never modify experiments.

Run from the repository root with the sceneweaver_runtime Python interpreter.
No model inference, training, or Slurm submissions are performed.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
STUDY = REPO / 'video_physical/lora_composition_study'
RUNS = STUDY / 'runs/wan22_t2v_a14b'
SOURCE = RUNS / 'evaluation_v4_new_methods/generated_physics_unified'
ORDER = ['base', 'force_expert', 'friction_expert', 'restitution_expert',
         'task_arithmetic', 'lorahub', 'ties', 'dare_ties',
         'ziplora_force_friction', 'ziplora_plus_restitution', 'router',
         'cat_soup', 'knots_ties', 'knots_dare_ties', 'osrm_knots_ties']
LABEL = dict(zip(ORDER, ['Base Wan', 'Force expert', 'Friction expert', 'Restitution expert',
    'Task arithmetic', 'LoRAHub-style', 'TIES', 'DARE+TIES', 'Zip-style F+Mu',
    'Zip-style F+Mu+E', 'Physics router', 'CAT soup', 'KnOTS-style TIES',
    'KnOTS-style DARE+TIES', 'OSRM-labelled KnOTS*']))
PROPS = ['direction', 'force', 'friction', 'restitution']


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tex(value):
    return str(value).replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('#', r'\#')


def save_table(name, header, body, align=None, long=False):
    align = align or ('l' + 'r' * (len(header)-1))
    env = 'longtable' if long else 'tabular'
    lines = [r'\begin{' + env + '}{' + align + '}', r'\toprule',
             ' & '.join(header) + r' \\', r'\midrule']
    if long:
        lines += [r'\endhead']
    lines += [' & '.join(map(str, row)) + r' \\' for row in body]
    lines += [r'\bottomrule', r'\end{' + env + '}']
    (HERE/'tables'/f'{name}.tex').write_text('\n'.join(lines)+'\n')


def savefig(fig, name):
    fig.savefig(HERE/'figures'/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(HERE/'figures'/f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def observations(records, prop):
    if prop == 'direction':
        return {(r.get('seed_index', 0), *(r['conditions'][k] for k in
                 ('force_band','friction_band','restitution_band','direction'))):
                (r['features']['direction_cosine']+1)/2 for r in records
                if r['features'].get('scorable') and r['features'].get('direction_cosine') is not None}
    keys = ['force_band','friction_band','restitution_band','direction']
    keys.remove(prop+'_band')
    grouped = collections.defaultdict(dict)
    for r in records:
        if r['features'].get('scorable'):
            key=(r.get('seed_index',0), *(r['conditions'][k] for k in keys))
            grouped[key][r['conditions'][prop+'_band']]=r['features']
    result={}
    for k,pair in grouped.items():
        if not {'low','high'} <= pair.keys(): continue
        low,high=pair['low'],pair['high']
        a,b=(high.get('displacement_norm'),low.get('displacement_norm')) if prop=='force' else (
            (low.get('speed_retention'),high.get('speed_retention')) if prop=='friction' else
            (high.get('rebound_ratio'),low.get('rebound_ratio')))
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
            result[k]=a/(a+b+1e-8)
    return result


def main():
    for name in ['figures','tables','data']:
        (HERE/name).mkdir(exist_ok=True)
    report=read(SOURCE/'report.json')
    rec=rows(SOURCE/'per_video.jsonl')
    by={m:[r for r in rec if r['method']==m] for m in ORDER}
    assert len(rec)==3840 and all(len(v)==256 for v in by.values())
    assert all(r['decoded_frames']==97 and r['fps']==12 for r in rec)
    assert all(Path(REPO/r['video']).is_file() for r in rec)
    manifests={s:rows(STUDY/f'data/composition_v1/manifests/{s}.jsonl') for s in ['train','validation','test']}
    ids={s:{r['sample_id'] for r in rr} for s,rr in manifests.items()}
    assert not (ids['train'] & ids['validation'] or ids['train'] & ids['test'] or ids['validation'] & ids['test'])
    # Snapshots are copied into the source bundle for an independent numerical audit.
    (HERE/'data/unified_report.json').write_text(json.dumps(report,indent=2)+'\n')
    compact=[{k:r[k] for k in ['method','sample_id','seed_index','conditions','features','decoded_frames','fps','video']} for r in rec]
    (HERE/'data/metric_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in compact))
    metrics=[]
    for m in ORDER:
        s=report['methods'][m]
        metrics.append([LABEL[m],str(s['scorable_videos']),f"{s['tracking_coverage_mean']:.3f}",
                        f"{s['direction_compliance']['rate']:.3f}",
                        *[f"{s[p+'_contrast']['soft_adherence']['soft_adherence']:.3f}" for p in PROPS[1:]]])
    save_table('main_results',['Method','Scorable','Coverage','Direction','Force','Friction','Restitution'],metrics)
    with (HERE/'data/results.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['method','scorable','coverage','direction_hard','force_soft','friction_soft','restitution_soft']);writer.writerows(metrics)
    rates=[]
    for m in ORDER:
        s=report['methods'][m];row=[LABEL[m]]
        for p in PROPS[1:]:
            d=s[p+'_contrast'];row.append(f"{d['expected_effect_rate']:.3f} ({d['comparable_pairs']})")
        rates.append(row)
    save_table('hard_rates',['Method','Force rate ($n$)','Friction rate ($n$)','Restitution rate ($n$)'],rates)
    paired=[]; cluster={}; csvrows=[]
    for m in ORDER[1:]:
        row=[LABEL[m]]; cluster[m]={}
        for p in PROPS:
            item=report['paired_vs_base'][m][p];d=item['mean_soft_adherence_delta']
            v=d['mean_soft_adherence_delta'];lo,hi=d['mean_soft_adherence_delta_ci95']
            a,b=observations(by[m],p),observations(by['base'],p)
            common=sorted(a.keys() & b.keys());delta=np.array([a[k]-b[k] for k in common])
            assert len(common)==item['matched_units'] and abs(delta.mean()-v)<1e-10
            sums=np.array([sum(a[k]-b[k] for k in common if k[0]==s) for s in range(8)])
            counts=np.array([sum(k[0]==s for k in common) for s in range(8)])
            draw=np.random.default_rng(20261116).integers(0,8,size=(10000,8))
            vals=sums[draw].sum(1)/counts[draw].sum(1)
            cl,ch=np.quantile(vals,[.025,.975])
            cluster[m][p]={'matched_units':len(common),'mean':float(v),'lower':float(cl),'upper':float(ch),'bootstrap_replicates':10000,'cluster':'shared seed'}
            row.append(f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            csvrows.append([m,p,len(common),v,lo,hi,cl,ch])
        paired.append(row)
    save_table('paired_results',['Method','Direction $\\Delta$','Force $\\Delta$','Friction $\\Delta$','Restitution $\\Delta$'],paired)
    (HERE/'data/seed_cluster_sensitivity.json').write_text(json.dumps(cluster,indent=2)+'\n')
    with (HERE/'data/paired_results.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','property','matched_units','delta','saved_lower','saved_upper','seed_cluster_lower','seed_cluster_upper']);w.writerows(csvrows)
    print('Positive saved paired intervals:',sum(r[4]>0 for r in csvrows),'of',len(csvrows),flush=True)
    print('Positive seed-cluster sensitivity intervals:',sum(r[6]>0 for r in csvrows),'of',len(csvrows),flush=True)
    # Training evidence: separate checkpoint families; 100-step means from raw logs.
    train=[];train_data={};configs={}
    for root,base,label in [('adapters','wan22_1_3b','Wan 2.1 1.3B'),('adapters','wan22_t2v_a14b','A14B independent'),('adapters_osrm','wan22_t2v_a14b','A14B OSRM-labelled')]:
        for e in ['force','friction','restitution']:
            path=STUDY/root/base/e;d=read(path/'run.json');rr=rows(path/'metrics.jsonl');configs[f'{root}/{base}/{e}']=d
            loss=np.array([r.get('denoising_loss',r['loss']) for r in rr]);first,last=loss[:100].mean(),loss[-100:].mean()
            orth=[r.get('orthogonality_loss',0.) for r in rr]
            train.append([label,e,str(len(rr)),f'{first:.4f}',f'{last:.4f}',f'{100*(1-last/first):.1f}\\%'])
            train_data[(label,e)]=loss
            if root=='adapters_osrm': assert max(orth)==0
    save_table('training',['Family','Expert','Steps','First 100','Last 100','Decrease'],train)
    (HERE/'data/training_configs.json').write_text(json.dumps(configs,indent=2)+'\n')
    # Selected hyperparameters, explicitly omitting large per-layer audit arrays.
    selections={};selrows=[]
    for m in ['lorahub','ties','dare_ties','ziplora','ziplora_plus_restitution','router','cat_soup','knots_ties','knots_dare_ties','osrm_knots_ties']:
        d=read(RUNS/m/'method_summary.json');sel=d.get('selected',d.get('selected_weights'))
        selections[m]={k:v for k,v in sel.items() if k!='audit'}
        if m in ['lorahub','cat_soup']:
            d2=read(RUNS/m/'selected_weights.json');selections[m]['objective_details']=d2['selected']
    (HERE/'data/selected_hyperparameters.json').write_text(json.dumps(selections,indent=2)+'\n')
    for m,setting in [('lorahub','$(w_F,w_\\mu,w_e)=(1,0,0)$'),('ties','$\\rho=0.50$'),('dare_ties','$\\rho=0.50, p=0.20$'),('ziplora','$a=0.75, b=0.25$'),('ziplora_plus_restitution','$(w_{F\\mu},w_e)=(0.8944,0.4472)$'),('router','$T=0.50$'),('cat_soup','$(w_F,w_\\mu,w_e)=(1,0,0)$'),('knots_ties','$k=16, \\rho=0.25$'),('knots_dare_ties','$k=32, \\rho=0.50, p=0.20$'),('osrm_knots_ties','$k=16, \\rho=0.25$')]:
        d=selections[m];loss=d.get('validation_loss',d.get('objective_details',{}).get('validation_loss'))
        selrows.append([tex(m),setting,f'{loss:.6f}' if loss is not None else '--'])
    save_table('selected',['Artifact method','Selected setting','Validation MSE'],selrows,'lll')
    early=[]
    d13=read(STUDY/'runs/wan22_1_3b/a100_replica/evaluation_v2/heldout_comparison.json')
    d14=read(RUNS/'evaluation_v2/heldout_comparison.json')
    for m in ORDER[:11]: early.append([LABEL[m],f"{d13['scores'][m]:.4f}",f"{d14['scores'][m]:.4f}"])
    save_table('early_mse',['Method','Wan 2.1 1.3B','Wan 2.2 A14B'],early)
    old=rows(REPO/'video_physical/results/composition_addition_autoeval_a40.jsonl')
    oldtable=[]
    keys=['semantic_fidelity','object_permanence','precontact_trajectory','contact_causality','postcontact_response','temporal_coherence']
    for m in ['base','simple_add','normalized_add','parameterized_add']:
        rr=[r for r in old if r.get('record_type')=='individual' and r.get('method')==m]
        oldtable.append([tex(m),str(len(rr)),*[f'{np.mean([r[k] for r in rr]):.2f}' for k in keys]])
    save_table('historical_vlm',['Method','$n$','Semantic','Permanence','Trajectory','Contact','Response','Temporal'],oldtable)
    # Reusable paper figures.
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(12,3.2),sharey=True)
    for ax,label in zip(axs,['Wan 2.1 1.3B','A14B independent','A14B OSRM-labelled']):
        for e,color in zip(['force','friction','restitution'],['#2563eb','#d97706','#059669']):
            vals=train_data[(label,e)];sm=np.convolve(vals,np.ones(50)/50,mode='valid')
            ax.plot(np.arange(50,len(vals)+1),sm,label=e,color=color,lw=1.3)
        ax.set(title=label,xlabel='Training step',ylim=(0,3.2));ax.grid(alpha=.2)
    axs[0].set_ylabel('Denoising loss (50-step mean)');axs[2].legend(frameon=False);fig.tight_layout();savefig(fig,'training')
    mat=np.array([[report['methods'][m]['direction_soft_adherence']['soft_adherence'],*[report['methods'][m][p+'_contrast']['soft_adherence']['soft_adherence'] for p in PROPS[1:]]] for m in ORDER])
    fig,ax=plt.subplots(figsize=(8,6.7));im=ax.imshow(mat,cmap='RdBu',vmin=.40,vmax=.60,aspect='auto')
    ax.set_xticks(range(4),['Direction (soft)','Force','Friction','Restitution']);ax.set_yticks(range(15),[LABEL[m] for m in ORDER])
    for i in range(15):
        for j in range(4):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Soft adherence; 0.50 = neutral response');fig.tight_layout();savefig(fig,'metric_heatmap')
    fig,axs=plt.subplots(1,4,figsize=(13,6.3),sharey=True)
    for j,(ax,p) in enumerate(zip(axs,PROPS)):
        for i,m in enumerate(ORDER[1:]):
            d=report['paired_vs_base'][m][p]['mean_soft_adherence_delta'];v=d['mean_soft_adherence_delta'];lo,hi=d['mean_soft_adherence_delta_ci95']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#2563eb' if m not in ORDER[11:] else '#d97706',markersize=3,capsize=2)
        ax.axvline(0,color='black',ls='--',lw=.8);ax.set_title(p.capitalize());ax.set_xlabel('Paired soft-score difference');ax.grid(axis='x',alpha=.2)
    axs[0].set_yticks(range(14),[LABEL[m] for m in ORDER[1:]]);axs[0].invert_yaxis();fig.tight_layout();savefig(fig,'paired_ci')
    fig,ax=plt.subplots(figsize=(10,3.5));x=np.arange(15)
    ax.bar(x,[report['methods'][m]['tracking_coverage_mean'] for m in ORDER],color=['#d97706' if m in ORDER[11:] else '#2563eb' for m in ORDER])
    ax.axhline(report['methods']['base']['tracking_coverage_mean'],color='black',ls='--',lw=1,label='Base coverage')
    ax.set_xticks(x,[LABEL[m] for m in ORDER],rotation=50,ha='right',fontsize=8);ax.set_ylabel('Mean interpolated track coverage');ax.set_ylim(0,1.05);ax.legend(frameon=False);fig.tight_layout();savefig(fig,'coverage')
    fig,axs=plt.subplots(1,3,figsize=(10,3.3),sharey=True)
    for ax,m in zip(axs,['knots_ties','knots_dare_ties','osrm_knots_ties']):
        grid=np.zeros((3,3))
        for i,k in enumerate([16,32,48]):
            for j,dens in enumerate([.25,.5,.75]):
                d=read(RUNS/f'{m}_grid/basis_{k}_density_{dens}/method_summary.json');grid[i,j]=d['selected']['validation_loss']
        im=ax.imshow(grid,cmap='viridis_r',aspect='auto')
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{grid[i,j]:.3f}',ha='center',va='center',color='white' if grid[i,j]>np.median(grid) else 'black')
        ax.set_xticks(range(3),['0.25','0.50','0.75']);ax.set_yticks(range(3),['16','32','48']);ax.set_xlabel('TIES density');ax.set_title(LABEL[m],fontsize=9);fig.colorbar(im,ax=ax,shrink=.65)
    axs[0].set_ylabel('Shared basis rank');fig.tight_layout();savefig(fig,'grid')
    # Deterministic qualitative case: first control cell, seed 00; no score-based selection.
    import cv2
    example=sorted(by['base'],key=lambda r:(r['seed_index'],r['case']))[0]
    qmethods=['base','ties','knots_dare_ties','osrm_knots_ties']
    indices=[0,24,48,72,96];fig,axs=plt.subplots(4,5,figsize=(13,6.8))
    for i,m in enumerate(qmethods):
        rr=next(r for r in by[m] if r['sample_id']==example['sample_id'] and r['seed_index']==0)
        cap=cv2.VideoCapture(str(REPO/rr['video']))
        for j,index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,fr=cap.read();assert ok
            axs[i,j].imshow(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB));axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
            if i==0:axs[i,j].set_title(f'Frame {index} / {index/12:.1f} s')
            if j==0:axs[i,j].set_ylabel(LABEL[m],fontsize=8)
        cap.release()
    fig.tight_layout(pad=.4);savefig(fig,'filmstrip')
    (HERE/'data/qualitative_case.json').write_text(json.dumps(example,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(12,2.8));ax.set_xlim(0,12);ax.set_ylim(0,3);ax.axis('off')
    boxes=[(.1,1.0,2.0,1.1,'PhyCo pool table\n14,999 simulations'),(2.65,1.0,2.0,1.1,'Frozen split\n800 / 192 / 384'),(5.2,1.0,2.0,1.1,'Train 3 experts\nselect on 24 dev cells'),(7.75,1.0,1.9,1.1,'15 methods\n32 cells × 8 seeds'),(10.1,1.0,1.8,1.1,'3,840 MP4s\ntracker + paired CI')]
    for x,y,w,h,t in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',fc='#e8f0fc',ec='#2563eb'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
    for one,two in zip(boxes,boxes[1:]):ax.add_patch(FancyArrowPatch((one[0]+one[2]+.1,1.55),(two[0]-.1,1.55),arrowstyle='->',mutation_scale=12,color='#334155'))
    ax.text(6,.35,'V-JEPA real-video calibration failed → no generated-video reranking claim',ha='center',fontsize=10,color='#b45309');savefig(fig,'workflow')
    # Provenance: hash every source needed to reconstruct numerical tables and critical methods.
    sources=[SOURCE/'report.json',SOURCE/'per_video.jsonl',Path(__file__),HERE/'main.tex',HERE/'references.bib',HERE/'reproduce_osrm_lookup.py',*STUDY.glob('methods/*.py'),STUDY/'run_composition_method.py',STUDY/'evaluate_generated_physics.py',STUDY/'render_comparison_v3_multiseed.py',STUDY/'render_new_method_v4.py',REPO/'video_physical/wan_lora_train.py']
    sources += list((STUDY/'data/composition_v1/manifests').glob('*.jsonl'))
    for root in ['adapters','adapters_osrm']:
        for base in ['wan22_1_3b','wan22_t2v_a14b']:
            for e in ['force','friction','restitution']:
                for f in ['run.json','metrics.jsonl','pytorch_lora_weights.safetensors']:
                    p=STUDY/root/base/e/f
                    if p.exists():sources.append(p)
    for m in selections:
        sources.append(RUNS/m/'method_summary.json')
        p=RUNS/m/'fused_adapter/pytorch_lora_weights.safetensors'
        if p.exists():sources.append(p)
    sources += [STUDY/'vjepa_physics_v1/scores/real_calibration_report.json',REPO/'video_physical/results/composition_addition_autoeval_a40.jsonl']
    prov={'as_of':'2026-11-16','report_source':str(SOURCE),'record_count':len(rec),'videos_per_method':256,'all_records_97frames_12fps':True,'split_disjoint':True,
          'qualitative_rule':'first frozen control cell in seed 00; frames 0,24,48,72,96',
          'osrm_penalty_max':0.,'source_hashes':{str(p.relative_to(REPO)):sha(p) for p in sorted(set(sources))},
          'versions_at_report_build':{x:importlib.metadata.version(x) for x in ['torch','diffusers','transformers','peft','safetensors','numpy','opencv-python','matplotlib']},
          'historical_version_caveat':'Versions reflect current environment, not a recovered per-job environment lock.',
          'bootstrap_sensitivity':'10,000 draws of eight shared-seed clusters, preserving all matched units within a seed; exploratory and only 8 clusters.'}
    jobids=['4992729','5010268','5010269','5000246','5000247','5000265']
    proc=subprocess.run(['sacct','-j',','.join(jobids),'--format=JobID,JobName%40,State,ExitCode,Elapsed,Start,End','-P','-n'],capture_output=True,text=True)
    (HERE/'data/slurm_accounting.txt').write_text(proc.stdout)
    (HERE/'data/provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    print('Report artifacts written to',HERE,flush=True)


if __name__=='__main__':main()
