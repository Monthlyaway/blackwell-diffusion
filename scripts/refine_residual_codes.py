#!/usr/bin/env python3
"""Probe/export I2 legal-code optimization from frozen real-model SVD states.

Uses the same mixed training and two validation views as refine_ridge_mixed.py.
Validation chooses a ridge with baseline fallback; it is not unbiased testing.
Unselected modules can be copied unchanged to create a complete runtime state.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import torch
from blackwell_quant.artifacts import load_state,compact_state
from blackwell_quant.discrete_residual import optimize_residual_codes
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import _metrics


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def signature(path):
    p=Path(path);st=p.stat()
    return {'path':str(p.resolve()),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}


def mixed_views(base,record,heldout,device):
    """Reuse the exact frozen split, then reproduce refine_ridge_mixed sampling."""
    source='spatial_x' if base['split']['spatial'] else 'x'
    if list(record[source].shape)!=base['split']['source_shape'] or list(heldout[source].shape)!=base['split']['heldout_source_shape']:
        raise ValueError('Captured source shapes differ from original baseline')
    source_tensor=record[source].reshape(-1,record['weight'].shape[1])
    original_indices=base['calibration_indices']
    x_frame=source_tensor[original_indices].float()
    x_all=record['x'].reshape(-1,record['weight'].shape[1]).float()
    generator=torch.Generator().manual_seed(103)
    def sample(x):
        return torch.arange(len(x)) if len(x)<=2048 else torch.randperm(len(x),generator=generator)[:2048]
    frame_indices=sample(x_frame);allcall_indices=sample(x_all)
    heldout_all=heldout['x'].reshape(-1,x_all.shape[1]).float()
    allcall_heldout_indices=sample(heldout_all)
    smooth=base['smooth'].to(device)
    train=torch.cat((x_frame[frame_indices],x_all[allcall_indices])).to(device)/smooth
    validation1=heldout[source].reshape(-1,x_all.shape[1])[base['heldout_indices']].to(device=device,dtype=torch.float32)/smooth
    validation2=heldout_all[allcall_heldout_indices].to(device)/smooth
    source_count=len(source_tensor)
    info={'source_key':source,'mixed_generator_seed':103,'train_tokens':len(train),
          'source_shape':[source_count+len(x_all),x_all.shape[1]],
          'calibration_indices':torch.cat((original_indices[frame_indices],source_count+allcall_indices)),
          'allcall_heldout_indices':allcall_heldout_indices,
          'validation_tokens':[len(validation1),len(validation2)],
          'validation_views_share_prompts':True}
    return [train,validation1,validation2],info


@torch.no_grad()
def brute_force_oracle(R,Q,X,Xq,scales,outer,ridge):
    """Independent direct full-objective oracle on bounded real-layer slices."""
    R,Q=R[:3,:32].contiguous(),Q[:3,:32].contiguous()
    X,Xq=X[:64,:32].contiguous(),Xq[:64,:32].contiguous()
    scales=scales[:3,:2].contiguous()
    fast=optimize_residual_codes(R,Q,X,Xq,scales,outer,ridge=ridge,output_chunk=2)
    levels=R.new_tensor([-6.,-4.,-3.,-2.,-1.5,-1.,-.5,0.,.5,1.,1.5,2.,3.,4.,6.])
    lam=ridge*Xq.square().mean();slow=Q.clone();target=X@R.T
    def objective(candidate,o):
        return (Xq@candidate-target[:,o]).square().sum()/len(X)+(lam*(candidate-R[o]).square().sum())
    for o in range(3):
        for j in range(32):
            best=objective(slow[o],o);value=slow[o,j].clone()
            for code in levels:
                candidate=slow[o].clone();candidate[j]=code*scales[o,j//16]*outer
                score=objective(candidate,o)
                if score<best:best=score;value=candidate[j]
            slow[o,j]=value
    fast_error=(Xq@fast.weight.T-target).square().mean()
    slow_error=(Xq@slow.T-target).square().mean()
    # Tie-equivalent paths may differ; direct objectives must still agree tightly.
    direct_fast=(Xq@fast.weight.T-target).square().sum()/len(X)+lam*(fast.weight-R).square().sum()
    direct_slow=(Xq@slow.T-target).square().sum()/len(X)+lam*(slow-R).square().sum()
    torch.testing.assert_close(direct_fast,direct_slow,rtol=2e-5,atol=1e-8)
    return {'source':'real layer first 3 outputs, 32 inputs, 64 mixed training rows',
            'direct_objective_matches':True,'same_codes':bool(torch.equal(fast.weight,slow)),
            'fast_direct_objective':float(direct_fast),'oracle_direct_objective':float(direct_slow),
            'fast_mse':float(fast_error),'oracle_mse':float(slow_error),
            'not_a_full_model_quality_result':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--activations',type=Path,required=True)
    p.add_argument('--heldout-activations',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--layers',nargs='*')
    p.add_argument('--layer-regex')
    p.add_argument('--copy-unselected',action='store_true')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--ridges',nargs='+',type=float,default=[0.,.01,.1,1.,10.])
    p.add_argument('--sweeps',type=int,default=1)
    p.add_argument('--output-chunk',type=int,default=256)
    p.add_argument('--minimum-improvement',type=float,default=0.)
    p.add_argument('--check-oracle',action='store_true')
    args=p.parse_args()
    if not 1<=args.threads<=4:raise ValueError('This research task permits at most 4 CPU threads')
    if not 0<=args.minimum_improvement<1:raise ValueError('minimum-improvement must lie in [0,1)')
    if args.output.resolve()==args.baseline.resolve():raise ValueError('Use a new output directory')
    torch.set_num_threads(args.threads);device=torch.device(args.device)
    files=sorted(args.baseline.glob('*.pt'))
    if not files:raise FileNotFoundError('No baseline state files')
    selected=[f for f in files if (not args.layers or f.stem in args.layers) and
              (not args.layer_regex or re.search(args.layer_regex,f.stem))]
    if not selected:raise ValueError('No selected layers')
    if args.layers and set(args.layers)-{f.stem for f in selected}:raise ValueError('Requested layer absent')
    args.output.mkdir(parents=True,exist_ok=True)
    module_path=Path(__file__).parents[1]/'src/blackwell_quant/discrete_residual.py'
    request={'baseline':str(args.baseline.resolve()),'activations':str(args.activations.resolve()),
             'heldout':str(args.heldout_activations.resolve()),'ridges':args.ridges,'sweeps':args.sweeps,
             'minimum_improvement':args.minimum_improvement,'output_chunk':args.output_chunk,
             'selected_layers':[f.stem for f in selected],'copy_unselected':args.copy_unselected,
             'device':str(device),'script_sha256':sha(__file__),'optimizer_sha256':sha(module_path),
             'baseline_stat_fingerprint':hashlib.sha256(json.dumps([signature(f) for f in files],sort_keys=True).encode()).hexdigest(),
             'selection':'Minimize worst of two independent-from-training validation-view MSE ratios; baseline fallback; views share prompts.'}
    rp=args.output/'refinement_request.json'
    if rp.exists() and json.loads(rp.read_text())!=request:raise ValueError('Existing output request differs')
    rp.write_text(json.dumps(request,indent=2))
    selected_names={f.name for f in selected};records=[]
    for f in files:
        destination=args.output/f.name
        record_path=args.output/(f.stem+'.refinement.json')
        if f.name not in selected_names:
            if args.copy_unselected:
                if not destination.exists():
                    try:os.link(f,destination)
                    except OSError:shutil.copy2(f,destination)
                elif sha(destination)!=sha(f):raise ValueError('Copied baseline has changed')
            continue
        if destination.exists():
            if not record_path.exists():raise ValueError('State exists without atomic refinement report')
            prior=json.loads(record_path.read_text())
            if prior['export_sha256']!=sha(destination):raise ValueError('Existing exported state has changed')
            for old in prior['source_signatures']:
                if signature(old['path'])!=old:raise ValueError('Input records changed after prior export')
            records.append(prior);print('SKIP',f.stem,flush=True);continue
        started=time.perf_counter();base=load_state(f)
        if base.get('permutation') is not None or base['config']['activation_outer']!='unit' or base['config'].get('spatial'):
            raise ValueError('Requires static unit-outer, nonspatial, unpermuted baseline')
        if base['config'].get('activation_round_scale_first',False):raise ValueError('Requires deployment activation convention')
        sources=[args.activations/f.name,args.heldout_activations/f.name]
        source_signatures=[signature(path) for path in sources]
        original={entry['path']:entry for entry in base.get('source_signature',[])}
        if any(original.get(s['path'])!=s for s in source_signatures):raise ValueError('Source differs from baseline provenance')
        record=torch.load(sources[0],map_location='cpu',weights_only=True)
        heldout=torch.load(sources[1],map_location='cpu',weights_only=True)
        xs,split=mixed_views(base,record,heldout,device)
        xqs=[nvfp4(x,outer='unit',round_scale_first=False) for x in xs]
        smooth=base['smooth'].to(device);down=base['down'].to(device);up=base['up'].to(device)
        W=record['weight'].to(device=device,dtype=torch.float32)*smooth;R=W-up@down
        initial=base['residual'].to(device)
        scales=base['scales'].to(device);outer=base['global_scale'].to(device)
        bias=record.get('bias');bias=None if bias is None else bias.to(device=device,dtype=torch.float32)
        def losses(q):return [_metrics(x,xq,W,q,down,up,bias) for x,xq in zip(xs,xqs)]
        baseline_losses=losses(initial);best_score=1.;best=None;history=[]
        oracle=brute_force_oracle(R,initial,xs[0],xqs[0],scales,outer,.1) if args.check_oracle else None
        for ridge in args.ridges:
            result=optimize_residual_codes(R,initial,xs[0],xqs[0],scales,outer,ridge=ridge,
                                          sweeps=args.sweeps,output_chunk=args.output_chunk)
            measured=losses(result.weight)
            ratios=[m['mse']/max(b['mse'],1e-30) for m,b in zip(measured,baseline_losses)]
            score=max(ratios[1:])
            history.append({'ridge':ridge,'ratios':ratios,'selection_score':score,'metrics':measured,
                            'optimizer':result.diagnostics})
            if score<min(best_score,1-args.minimum_improvement):
                best_score=score;best=(result.weight.cpu(),copy.deepcopy(measured),ridge)
        state=copy.deepcopy(base)
        selected_losses=baseline_losses if best is None else best[1]
        if best is not None:state['residual']=best[0]
        state['method']=args.output.name
        state['config']=dict(state['config'],method=args.output.name,discrete_code_refinement=True,
                             discrete_ridge_selected=None if best is None else best[2],discrete_sweeps=args.sweeps)
        state['metrics']['calibration']=selected_losses[0]
        state['metrics']['heldout']=selected_losses[1]
        state['metrics']['heldout_allcall_selection']=selected_losses[2]
        state['split']=dict(state['split'],type='mixed_frame_and_allcall_train_two_validation_views',
                            train_tokens=split['train_tokens'],source_shape=split['source_shape'],spatial=False,
                            allcall_heldout_tokens=split['validation_tokens'][1],validation_used_for_selection=True)
        state['calibration_indices']=split['calibration_indices'];state['allcall_heldout_indices']=split['allcall_heldout_indices']
        state['requested_config']=dict(state['requested_config'],discrete_refinement_request=request)
        report={'layer':f.stem,'request':request,'baseline_artifact':str(f.resolve()),'baseline_sha256':sha(f),
                'source_signatures':source_signatures,'baseline_losses':baseline_losses,'candidates':history,
                'selected_score':best_score,'selected_ridge':None if best is None else best[2],
                'baseline_fallback':best is None,'seconds':time.perf_counter()-started,
                'train_tokens':len(xs[0]),'validation_tokens':[len(xs[1]),len(xs[2])],
                'validation_used_for_selection':True,'validation_views_share_prompts':True,
                'image_search_or_test_used':False,'oracle':oracle,'fixed_scales_unchanged':True}
        state['refinement']=report
        # Compact conversion independently enforces exact float32 roundtrip of legal codes.
        compact=compact_state(state)
        for key in ['down','up','smooth','global_scale']:
            if not torch.equal(state[key],base[key]):raise AssertionError('Frozen branch changed')
        if not torch.equal(state['scales'],base['scales']):raise AssertionError('Frozen block scales changed')
        temporary=destination.with_suffix('.pt.tmp');torch.save(compact,temporary)
        report['export_sha256']=sha(temporary)
        report['compact_roundtrip_verified']=True
        report_tmp=record_path.with_suffix('.json.tmp');report_tmp.write_text(json.dumps(report,indent=2))
        report_tmp.replace(record_path);temporary.replace(destination)
        records.append(report)
        print(json.dumps({k:report[k] for k in ['layer','selected_score','selected_ridge','baseline_fallback','seconds']}),flush=True)
        summary={'request':request,'layer_count':len(records),'changed_layers':sum(not r['baseline_fallback'] for r in records),
                 'runtime_complete':args.copy_unselected and len(list(args.output.glob('*.pt')))==len(files),
                 'records':records}
        (args.output/'refinement_summary.json').write_text(json.dumps(summary,indent=2))
    summary={'request':request,'layer_count':len(records),'changed_layers':sum(not r['baseline_fallback'] for r in records),
             'runtime_complete':len(list(args.output.glob('*.pt')))==len(files),'records':records}
    (args.output/'refinement_summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()
