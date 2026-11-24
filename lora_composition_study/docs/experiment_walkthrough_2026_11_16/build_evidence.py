"""Verify local experiment records and generate the plain-language guide data."""
from pathlib import Path
import collections
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[3]
PROJECT = HOME / 'video_physical'
STUDY = PROJECT / 'lora_composition_study'
RUNS = STUDY / 'runs/wan22_t2v_a14b'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    data = HERE/'evidence'
    data.mkdir(exist_ok=True)
    report = RUNS/'evaluation_v4_new_methods/generated_physics_unified/report.json'
    result = read(report)
    assert len(result['methods']) == 15
    assert all(d['videos']==256 for d in result['methods'].values())
    inventory = {}
    for ev in ['evaluation_v3_multiseed','evaluation_v4_new_methods']:
        inventory[ev] = dict(collections.Counter(p.stem for p in (RUNS/ev/'renders').rglob('*.mp4') if p.stat().st_size))
    assert sum(inventory['evaluation_v3_multiseed'].values())==2816
    assert sum(inventory['evaluation_v4_new_methods'].values())==1024
    summary = read(STUDY/'data/composition_v1/manifests/summary.json')
    assert summary['counts'] == {'train':800,'validation':192,'test':384}
    ids = {s:{r['sample_id'] for r in rows(STUDY/f'data/composition_v1/manifests/{s}.jsonl')} for s in summary['counts']}
    assert not(ids['train']&ids['validation'] or ids['train']&ids['test'] or ids['validation']&ids['test'])
    pilot = rows(PROJECT/'data/phyco_pilot/manifests/training_manifest.jsonl')
    assert len(pilot)==50
    assert dict(collections.Counter(r['split'] for r in pilot))=={'gravity':20,'bounce':20,'evaluator_test':10}
    training = {}
    sources = [report, STUDY/'data/composition_v1/manifests/summary.json', PROJECT/'data/phyco_pilot/manifests/training_manifest.jsonl']
    for group,root,names in [
        ('pilot',PROJECT/'adapters',['gravity','bounce']),
        ('properties',PROJECT/'adapters_properties',['force','friction','restitution','deformation']),
        ('small_model',STUDY/'adapters/wan22_1_3b',['force','friction','restitution']),
        ('large_model',STUDY/'adapters/wan22_t2v_a14b',['force','friction','restitution']),
        ('osrm_labelled',STUDY/'adapters_osrm/wan22_t2v_a14b',['force','friction','restitution'])]:
        training[group]={}
        for name in names:
            p=root/name/'run.json';training[group][name]=read(p);sources.append(p)
    assert all(d['samples']==16 and d['steps']==100 for d in training['pilot'].values())
    assert all(d['samples']==200 and d['steps']==1000 for d in training['properties'].values())
    assert all(d['samples']==800 and d['steps']==1500 for group in ['small_model','large_model'] for d in training[group].values())
    orth={}
    for e in ['friction','restitution']:
        p=STUDY/f'adapters_osrm/wan22_t2v_a14b/{e}/metrics.jsonl';rr=rows(p)
        assert len(rr)==1500 and all('orthogonality_loss' in r for r in rr)
        orth[e]={'steps':len(rr),'maximum_recorded_penalty':max(r['orthogonality_loss'] for r in rr)}
        assert orth[e]['maximum_recorded_penalty']==0
        sources.append(p)
    vj=STUDY/'vjepa_physics_v1/scores/real_calibration_report.json'
    vd=read(vj);assert vd['count']==384 and not vd['gate']['passed'];sources.append(vj)
    wm=STUDY/'vjepa_physics_v1/manifests/worldmodel_v1_summary.json'
    world=read(wm);assert sum(r['usable_metadata_rows'] for r in world['source_archives'])==14999
    assert world['counts']=={'train':14423,'development':192,'test':384}
    cfg=STUDY/'vjepa_physics_v1/checkpoints/action_predictor/train_config.json'
    chosen=STUDY/'vjepa_physics_v1/checkpoints/action_predictor/selected_checkpoint.json'
    assert read(cfg)['stopped_at']==18000 and read(chosen)['step']==13000
    audit=STUDY/'docs/paper_lora_composition_2026_11_16/data/osrm_lookup_reproduction.json'
    assert read(audit)['observed_original_penalty']==0 and read(audit)['penalty_after_reference_prefix_correction']==1
    sources.extend([wm,cfg,chosen,audit])
    selected={}
    for m in ['lorahub','cat_soup','knots_ties','knots_dare_ties','osrm_knots_ties']:
        p=RUNS/m/'method_summary.json';d=read(p);selected[m]=d.get('selected',d.get('selected_weights'));sources.append(p)
    positive=0
    for methods in result['paired_vs_base'].values():
        for obs in methods.values():
            positive += obs['mean_soft_adherence_delta']['mean_soft_adherence_delta_ci95'][0]>0
    assert positive==0
    old=read(RUNS/'evaluation_v1/heldout_comparison.json');assert len(set(old['scores'].values()))==1
    sources.append(RUNS/'evaluation_v1/heldout_comparison.json')
    sources += [PROJECT/'results/fine_grained_autoeval_report.md',PROJECT/'results/composition_addition_autoeval_a40.jsonl',STUDY/'prepare_pool_table.py',STUDY/'run_composition_method.py',STUDY/'evaluate_generated_physics.py']
    # Filesystem references are verified, and printed as absolute paths in the PDF.
    refs=[
        ('R01','First pilot: prepared data and manifest',PROJECT/'data/phyco_pilot/manifests','training_manifest.jsonl lists 50 prepared clips; this is not the final number used per adapter.'),
        ('R02','First pilot: final trained add-ons',PROJECT/'adapters','gravity/run.json and bounce/run.json each record 16 clips and 100 training steps.'),
        ('R03','First pilot: generated video pairs',PROJECT/'results/heldout_base_vs_lora','gravity/ and bounce/ contain comparison.json and the Base/LoRA videos.'),
        ('R04','First pilot: automated ratings',PROJECT/'results/fine_grained_autoeval_report.md','The small Qwen pilot reports five Base wins and three LoRA wins across eight pairs.'),
        ('R05','Four-property pilot: data',PROJECT/'data/phyco_properties/manifests/training_manifest.jsonl','Lists 200 clips each for force, friction, restitution and deformation.'),
        ('R06','Four-property pilot: trained add-ons',PROJECT/'adapters_properties','Each property directory contains run.json, metrics.jsonl and adapter weights.'),
        ('R07','Four-property pilot: generated videos',PROJECT/'results/composition_addition_benchmark_a40','Prompt folders contain base.mp4, simple_add.mp4, normalized_add.mp4 and parameterized_add.mp4.'),
        ('R08','Four-property pilot: automatic scores',PROJECT/'results/composition_addition_autoeval_a40.jsonl','Unvalidated Qwen ratings, preserved as historical diagnostics.'),
        ('R09','Common pool-table data: frozen splits',STUDY/'data/composition_v1/manifests','train.jsonl, validation.jsonl, test.jsonl, and expert_force/friction/restitution.jsonl.'),
        ('R10','Common pool-table data: converted clips',STUDY/'data/composition_v1/clips_12fps','train/, validation/ and test/ contain the 97-frame, 12-fps clips.'),
        ('R11','Earlier small-model study',STUDY/'runs/wan22_1_3b/a100_replica/evaluation_v2','heldout_comparison.json records the historical 32-prompt comparison. The project alias says wan22, but the saved base is Wan 2.1.'),
        ('R12','Common-data independent LoRAs',STUDY/'adapters','wan22_1_3b/ and wan22_t2v_a14b/ each contain force/, friction/ and restitution/; inspect run.json and metrics.jsonl.'),
        ('R13','A14B: selected combinations and settings',RUNS,'Method directories contain method_summary.json; fused_adapter/ holds materialized combinations where applicable.'),
        ('R14','Original 11-condition video benchmark',RUNS/'evaluation_v3_multiseed/renders','seed_00/ to seed_07/ contain 32 control-cell folders each; 2,816 MP4s total.'),
        ('R15','Recent four-condition video benchmark',RUNS/'evaluation_v4_new_methods/renders','Same seed/cell layout; CAT, KnOTS, KnOTS+DARE and OSRM-labelled MP4s; 1,024 videos total.'),
        ('R16','Final combined evaluation',RUNS/'evaluation_v4_new_methods/generated_physics_unified','report.json contains summaries; per_video.jsonl contains the 3,840 video records and tracks.'),
        ('R17','OSRM-labelled expert-training branch',STUDY/'adapters_osrm/wan22_t2v_a14b','friction/metrics.jsonl and restitution/metrics.jsonl record zero orthogonality penalty throughout training.'),
        ('R18','V-JEPA: configuration and selected model',STUDY/'vjepa_physics_v1/checkpoints/action_predictor','train_config.json, selected_checkpoint.json and best.pt describe the trained predictor.'),
        ('R19','V-JEPA: failed held-out calibration',vj,'The saved gate is passed=false on 384 source simulation clips.'),
        ('R20','Evidence for the OSRM lookup defect',STUDY/'docs/paper_lora_composition_2026_11_16/data/osrm_lookup_reproduction.json','Small CPU reproduction: original penalty 0, expected aligned penalty 1; correcting the reference prefix gives 1.'),
        ('R21','Human evaluation: planned protocol',PROJECT/'fine_grained_evaluation.md','This is a protocol document, not completed human ratings. It needs pool-table-specific questions for the present study.'),
        ('R22','Source archives: first date',Path('/home/vault/v123be/v123be36/phyco_kubric/pool_table_force/2025-09-26.tar.gz'),'Immutable simulator dataset archive.'),
        ('R23','Source archives: second date',Path('/home/vault/v123be/v123be36/phyco_kubric/pool_table_force/2025-09-27.tar.gz'),'Immutable simulator dataset archive.'),
        ('R24','Long technical report and evidence',STUDY/'docs/paper_lora_composition_2026_11_16','Contains the longer paper, exact configurations, feature records, source hashes and Slurm accounting.'),
    ]
    for _,_,p,_ in refs:assert p.exists(),p
    reftex=[]
    # Six references per page keep the paths legible at normal body size.
    for start in range(0,len(refs),6):
        if start:reftex.append(r'\newpage')
        reftex.append(r'\pagetitle{Where the experiments are stored}{References '+str(start+1)+'--'+str(min(start+6,len(refs)))+r'. All paths were checked on 16 November 2026.}')
        for rid,title,p,note in refs[start:start+6]:
            reftex.extend([r'\phantomsection\label{ref:'+rid+'}',r'\textbf{['+rid+'] '+title+r'}\par',r'{\small\path{'+str(p)+r'}}\par',r'{\small '+note.replace('_',r'\_')+r'}\par\medskip'])
    (HERE/'references_paths.tex').write_text('\n'.join(reftex)+'\n')
    facts={'snapshot_date':'2026-11-16','pilot_prepared_clips':len(pilot),'training':training,'main_dataset':summary,'video_inventory':inventory,'main_videos':3840,'main_methods':15,'orthogonality_audit':orth,'vjepa_calibration':vd,'selected':selected,'positive_saved_paired_intervals':positive,
           'interpretation':'No general physical improvement established. A seed-cluster sensitivity in the longer report gives five nominal positives; human validation is not complete.',
           'references':[{'id':rid,'title':title,'path':str(p),'verified_exists':True} for rid,title,p,_ in refs],
           'source_sha256':{str(p):digest(p) for p in sources}}
    (data/'verified_facts.json').write_text(json.dumps(facts,indent=2)+'\n')
    shutil.copyfile(report,data/'unified_report.json')
    # Narrow table: the reader only needs to understand the scale of the work.
    methodrows=[('Original unchanged model',1,256),('Individual property add-ons',3,768),('Earlier combination conditions',7,1792),('Recent combination conditions',4,1024)]
    tab=[r'\begin{tabular}{lrr}\toprule What we compared & Conditions & Videos \\\midrule']
    tab += [f'{label} & {count} & {videos:,} '+r'\\' for label,count,videos in methodrows]
    tab += [r'\midrule Total & 15 & 3,840 \\\bottomrule\end{tabular}']
    (HERE/'inventory_table.tex').write_text('\n'.join(tab)+'\n')
    print(json.dumps({'verified_references':len(refs),'methods':15,'existing_videos':3840,'all_reference_paths_exist':True,'output':str(HERE)},indent=2))


if __name__=='__main__':main()
