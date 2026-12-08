"""Minimal, reproducible Wan T2V LoRA trainer for one PhyCo split."""
import argparse, json, os, random, shutil
from pathlib import Path
import cv2, numpy as np

def validate_preflight(records, report_path, frames):
    """Reject training when the exact input files lack a successful decode gate."""
    if report_path is None:
        raise ValueError('A successful --preflight-report is required before training')
    if not report_path.is_file():
        raise ValueError(f'Preflight report does not exist: {report_path}')
    report=json.loads(report_path.read_text())
    if not report.get('passed'):
        raise ValueError(f'Preflight report has failures: {report_path}')
    if report.get('expected_frames') != frames:
        raise ValueError(f'Preflight frame convention mismatch: {report.get("expected_frames")} != {frames}')
    checked={str(Path(x['video']).resolve()): x for x in report.get('clips',[]) if x.get('ok')}
    missing=[]; stale=[]
    for row in records:
        path=Path(row['video']).resolve(); key=str(path); item=checked.get(key)
        if item is None:
            missing.append(key); continue
        stat=path.stat()
        if item.get('size_bytes') != stat.st_size or item.get('mtime_ns') != stat.st_mtime_ns:
            stale.append(key)
    if missing or stale:
        raise ValueError(f'Preflight report does not cover current inputs: missing={len(missing)} stale={len(stale)}; rerun preflight')

def save_validated_lora(pipe, output_dir):
    """Atomically publish only an adapter that Safetensors can reopen."""
    from peft import get_peft_model_state_dict
    from safetensors import safe_open
    staging=output_dir/f'.staging_lora_{os.getpid()}'
    shutil.rmtree(staging,ignore_errors=True); staging.mkdir(parents=True)
    try:
        pipe.save_lora_weights(str(staging),transformer_lora_layers=get_peft_model_state_dict(pipe.transformer))
        candidate=staging/'pytorch_lora_weights.safetensors'
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise RuntimeError(f'LoRA save did not produce a non-empty adapter: {candidate}')
        with safe_open(str(candidate),framework='pt',device='cpu') as handle:
            keys=list(handle.keys())
        if not keys:
            raise RuntimeError(f'LoRA save produced no tensors: {candidate}')
        os.replace(candidate,output_dir/'pytorch_lora_weights.safetensors')
    finally:
        shutil.rmtree(staging,ignore_errors=True)

def read_video(path, height, width, frames, retries=3):
    """Decode with bounded reopens so a transient filesystem/FFmpeg stall is not fatal."""
    counts=[]
    for _attempt in range(retries):
        cap=cv2.VideoCapture(str(path)); out=[]
        try:
            while len(out)<frames:
                ok, frame=cap.read()
                if not ok: break
                out.append(cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(width,height)))
        finally:
            cap.release()
        if len(out)==frames:
            break
        counts.append(len(out))
    if len(out)!=frames: raise ValueError(f'{path}: expected {frames} frames, got attempts={counts + [len(out)]}')
    import torch
    return torch.from_numpy(np.stack(out)).permute(3,0,1,2).float().div(127.5).sub(1).unsqueeze(0)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',required=True); p.add_argument('--base-id',default='unspecified'); p.add_argument('--memory-reduced',action='store_true',help='keep frozen VAE/text encoder on CPU outside encoding'); p.add_argument('--max-samples',type=int,default=None); p.add_argument('--steps',type=int,default=500); p.add_argument('--rank',type=int,default=16); p.add_argument('--height',type=int,default=256); p.add_argument('--width',type=int,default=448); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--seed',type=int,default=42); p.add_argument('--manifest',type=Path,default=Path('video_physical/data/phyco_pilot/manifests/training_manifest.jsonl')); p.add_argument('--preflight-report',type=Path,required=True); p.add_argument('--output-root',type=Path,default=Path('video_physical/adapters')); p.add_argument('--model-dir',type=Path,default=Path('/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers')); p.add_argument('--orthogonal-reference',type=Path,action='append',default=[],help='frozen LoRA adapter to discourage overlap with; repeatable'); p.add_argument('--orthogonality-weight',type=float,default=0.0); p.add_argument('--strict-orthogonality',action='store_true',help='use strict low-rank reference matching and overlap penalty')
    p.add_argument('--frames',type=int,default=97,help='number of video frames (default preserves legacy runs)')
    p.add_argument('--manifest-expert',default=None,help='filter candidate manifest by expert field')
    p.add_argument('--output-name',default=None,help='output adapter directory name; defaults to split')
    a=p.parse_args()
    if a.frames < 1 or (a.frames - 1) % 4:
        p.error('--frames must be positive and of the form 4k+1')
    import torch
    from diffusers import WanPipeline
    from peft import LoraConfig
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    records=[json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]; records=[x for x in records if x['split']==a.split]
    if a.manifest_expert is not None: records=[x for x in records if x.get('expert')==a.manifest_expert]
    if a.max_samples is not None: records=records[:a.max_samples]
    if not records: raise ValueError(f'No {a.split} records')
    validate_preflight(records,a.preflight_report,a.frames)
    out=a.output_root/(a.output_name or a.split); out.mkdir(parents=True,exist_ok=True); metrics=out/'metrics.jsonl'
    pipe=WanPipeline.from_pretrained(str(a.model_dir),torch_dtype=torch.bfloat16)
    if a.memory_reduced:
        # A14B fits on a 48-GB card only when frozen auxiliary modules stay off GPU.
        pipe.transformer.to('cuda'); pipe.vae.to('cpu'); pipe.text_encoder.to('cpu')
    else:
        pipe.to('cuda')
    pipe.vae.requires_grad_(False); pipe.text_encoder.requires_grad_(False); pipe.transformer.requires_grad_(False)
    if a.orthogonality_weight < 0:
        raise ValueError('--orthogonality-weight must be non-negative')
    if a.orthogonal_reference and not a.orthogonality_weight:
        raise ValueError('--orthogonal-reference requires a positive --orthogonality-weight')
    pipe.transformer.enable_gradient_checkpointing(); pipe.transformer.add_adapter(LoraConfig(r=a.rank,lora_alpha=a.rank,target_modules=['to_q','to_k','to_v','to_out.0'],bias='none'))
    references={}; strict_bound=[]
    if a.orthogonal_reference:
        from video_physical.lora_composition_study.methods.osrm import load_reference_deltas
        for path in a.orthogonal_reference:
            if not (path/'pytorch_lora_weights.safetensors').is_file():
                raise FileNotFoundError(f'Incomplete orthogonality reference: {path}')
        if a.strict_orthogonality:
            from video_physical.lora_composition_study.methods.osrm_strict import load_references, bind_references
            import hashlib
            fingerprint=hashlib.sha256((a.model_dir/'model_index.json').read_bytes()).hexdigest()
            for path in a.orthogonal_reference:
                meta=json.loads((path/'run.json').read_text())
                if meta.get('base_fingerprint') != fingerprint or meta.get('rank') != a.rank:
                    raise ValueError(f'Incompatible reference base or rank: {path}')
            references=load_references(a.orthogonal_reference)
            strict_bound=bind_references(pipe.transformer,references,len(a.orthogonal_reference))
            print(json.dumps({'event':'strict_orthogonality_bound','matched_layers':len(strict_bound),'reference_count':len(a.orthogonal_reference)}),flush=True)
        else:
            references=load_reference_deltas(a.orthogonal_reference)
    opt=torch.optim.AdamW([x for x in pipe.transformer.parameters() if x.requires_grad],lr=a.lr)
    with metrics.open('w') as log:
        for step in range(1,a.steps+1):
            item=records[(step-1)%len(records)]; video=read_video(item['video'],a.height,a.width,a.frames).to('cuda',dtype=torch.bfloat16)
            with torch.no_grad():
                pipe.vae.to('cuda'); pipe.text_encoder.to('cuda'); lat=pipe.vae.encode(video).latent_dist.sample(); mean=torch.tensor(pipe.vae.config.latents_mean,device="cuda",dtype=lat.dtype).view(1,-1,1,1,1); std=torch.tensor(pipe.vae.config.latents_std,device="cuda",dtype=lat.dtype).view(1,-1,1,1,1); lat=(lat-mean)/std
                prompt,_=pipe.encode_prompt(item['caption'],do_classifier_free_guidance=False,device='cuda',dtype=torch.bfloat16); pipe.vae.to('cpu'); pipe.text_encoder.to('cpu'); torch.cuda.empty_cache()
            noise=torch.randn_like(lat); t=torch.randint(0,pipe.scheduler.config.num_train_timesteps,(1,),device='cuda').long(); noisy=pipe.scheduler.add_noise(lat,noise,t); target=noise-lat
            pred=pipe.transformer(hidden_states=noisy,timestep=t,encoder_hidden_states=prompt,return_dict=False)[0]; denoising_loss=torch.nn.functional.mse_loss(pred.float(),target.float())
            if references:
                if a.strict_orthogonality:
                    from video_physical.lora_composition_study.methods.osrm_strict import penalty
                    overlap_loss=penalty(strict_bound)
                    if not torch.isfinite(overlap_loss) or (step >= 5 and float(overlap_loss.detach()) <= 0.0):
                        raise RuntimeError(f'Strict overlap penalty is invalid/inactive at step {step}: {overlap_loss.item()}')
                else:
                    from video_physical.lora_composition_study.methods.osrm import orthogonality_penalty
                    overlap_loss=orthogonality_penalty(pipe.transformer,references)
            else:
                overlap_loss=denoising_loss.new_zeros(())
            loss=denoising_loss+a.orthogonality_weight*overlap_loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            row={'step':step,'loss':float(loss.detach()),'denoising_loss':float(denoising_loss.detach()),'orthogonality_loss':float(overlap_loss.detach()),'orthogonality_weight':a.orthogonality_weight}; log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row),flush=True)
    save_validated_lora(pipe,out)
    (out/'run.json').write_text(json.dumps({'split':a.split,'expert':a.manifest_expert,'base_id':a.base_id,'base_model':str(a.model_dir.resolve()),'base_fingerprint':__import__('hashlib').sha256((a.model_dir/'model_index.json').read_bytes()).hexdigest(),'steps':a.steps,'rank':a.rank,'lr':a.lr,'samples':len(records),'max_samples':a.max_samples,'frames':a.frames,'fps':12,'height':a.height,'width':a.width,'memory_reduced':a.memory_reduced,'training_method':'osrm_style_strict' if strict_bound else ('osrm_style' if references else 'independent'),'orthogonality_weight':a.orthogonality_weight,'orthogonal_references':[str(x.resolve()) for x in a.orthogonal_reference], 'orthogonality_matched_layers':len(strict_bound)},indent=2)+'\n')

if __name__=='__main__': main()
