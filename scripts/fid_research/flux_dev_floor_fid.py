"""Fit one physical FLUX.1-dev text FF smoothing floor on ordinary 50-step PNG FID."""
import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from scipy.stats import t
import torch

import flux_dev_text_ff_smooth_floor as diagnosis
import flux_dev_v_row_fid as common
from blackwell_quant.research import flux_dev
from compare_flux_supervisors import label, read, read_feature, row_hash
from direct_fid_query_cost import measured
from flux_direction_stability import feature_bank
from paired_fid_sensitivity import paired_difference
from search_fid_features import ROOT, digest, fid_terms

OUT=ROOT/'results/flux_dev/text_ff_floor_fid_v1'
SOURCE=common.SOURCE
LAYER='transformer_blocks.1.ff_context.net.2'
TARGET=LAYER+'.smooth_factor'
ARMS=['unit','p13','p7']
FLOORS=dict(unit=None,p13=2.**-13,p7=2.**-7)
require,immutable,objhash=common.require,common.immutable,common.objhash
VROOT=common.OUT


def stratify(rows):
    """Rotate the eight group assignments between categories to balance both margins."""
    labels=np.empty(len(rows),dtype=int)
    cursor=0
    for cat in sorted({r['category'] for r in rows}):
        inds=[i for i,r in enumerate(rows) if r['category']==cat]
        inds.sort(key=lambda i:hashlib.sha256(('flux-dev-text-ff-floor/holdout/'+rows[i]['id']).encode()).digest())
        for j,i in enumerate(inds):
            labels[i]=(cursor+j)%8
        cursor=(cursor+len(inds))%8
        counts=np.bincount(labels[inds],minlength=8)
        require(counts.max()-counts.min()<=1,'Unequal category margins')
    require(len(rows)%8==0 and Counter(labels.tolist())=={j:len(rows)//8 for j in range(8)},'Unbalanced uncertainty groups')
    return labels


def register(strict=False):
    shared,cohorts=common.register(verify=True)
    local=read(diagnosis.OUT/'results.json')
    require(local['protocol_sha256']==digest(diagnosis.OUT/'protocol.json')
            and local['source_sha256']==digest(Path(diagnosis.__file__)) and local['native_checkpoint_sha256']==shared['checkpoint_sha256']
            and local['results'][LAYER]['selected_on_fit']=='p7' and len(local['results'][LAYER]['physical']['logical_channel_indices'])==492,
            'Different prior local evidence or physical layer')
    spec={k:shared[k] for k in ('model','steps','guidance','text_length','batch_size','resolution','precision','rank','fused_groups',
                                 'cohorts','reference_archive_sha256','encoder_sha256','source_design_sha256','checkpoint_sha256',
                                 'group_map_sha256','generation_tf32','scorer','timing')}
    historic={}
    for split,rows in cohorts.items():
        root=SOURCE/'official'/split/label((1.,1.))
        files=[folder for folder in (root/'config.json',root/'manifest.json',root/'fid.json',root/'features.npz',root/'samples.jsonl',
                                     SOURCE/split/'real.npz')]
        historic[split]={str(p.relative_to(ROOT)):digest(p) for p in files}
    target=local['results'][LAYER]['physical']
    spec.update(target=TARGET,ordered_arms=ARMS,floors=FLOORS,original_only_below=1e-4,changed_columns=492,
                active_packed_sha256={a:target['variants'][a]['active_packed_sha256'] for a in ARMS},
                orig_sha256=target['fixed']['smooth_factor_orig'],fixed_layer_tensor_sha256=target['fixed'],
                local_evidence_sha256=digest(diagnosis.OUT/'results.json'),local_protocol_sha256=local['protocol_sha256'],
                v_protocol_sha256=digest(VROOT/'protocol.json'),historical=historic,
                history='The original official FID128/256 and local four-prompt SSE diagnostics were known. New floor candidates were not evaluated on these image FIDs at registration.',
                physical='Install only the single active packed BF16 smooth_factor before ordinary generation. Fixed full 50-step schedule; restore unit between candidate updates. No inference hooks, parameter transforms or added operators.',
                reuse='Freeze route before floor images. Prefer authenticated completed V-row FID128 selection whenever its selection.json exists on first routing. A corrupt available V donor aborts. Otherwise use authenticated original official FID128, and keep that choice on resume. Both alternatives use identical inputs, checkpoint and scorer; controls and new fit candidates come from different generation sessions.',
                fit='Lowest measured FID on 128 paired search rows. Ties retain unit, then 2^-13, then 2^-7. Fit uses 256 new floor images and inherits 128 unit images. Unit closes without confirmation or timing.',
                confirm='For a frozen nonunit winner, generate all 256 unit and 256 candidate images fresh in matched category-interleaved order. Measure 3 warmups plus 10 synchronized full generations per arm on the first 13 search prompts, and compare the fresh unit to historical unit on the same 256. Advance only when winner FID is strictly below fresh unit and median time <=1.05 times fresh unit. No selection on validation or terminal images.',
                uncertainty=dict(groups=8,size=32,indices=stratify(cohorts['confirm']).tolist(),method='Hash-stratified by category, rotating category offset across groups. Delete the same 32 candidate, unit and real records. Approximate paired t(7) interval centered at full FID difference.'),
                cost=dict(local_study_new_native_images=0,fit_new_images=256,fit_inherited_unit_images=128,
                          conditional_fresh_validation_images=512,conditional_fresh_timing_calls=26))
    path=OUT/'protocol.json'
    require(path.is_file() or not any((OUT/k).exists() for k in ('implementation.json','fit_source.json','fit128','confirm256','selection.json','completion.json')),
            'Register before rendering the floor experiments')
    immutable(path,spec,strict)
    return spec,cohorts


def packed_states(spec):
    with safe_open(str(flux_dev.NATIVE_FILE),framework='pt',device='cpu') as ckpt:
        index=diagnosis.packed.convert_flux_state_dict({k:k for k in ckpt.keys()})
        original=ckpt.get_tensor(index[TARGET])
        logical=diagnosis.packed.packed_vector(original)
        changed=logical.float()<spec['original_only_below']
        mask=diagnosis.packed.PACK.pack_scale(changed.bfloat16()[:,None],-1).reshape_as(original).bool()
        require(int(changed.sum())==int(mask.sum())==spec['changed_columns'] and bool((logical>0).all())
                and all(diagnosis.sha(ckpt.get_tensor(index[LAYER+'.'+k]).reshape(-1))==h
                        for k,h in spec['fixed_layer_tensor_sha256'].items()),'Different released checkpoint or packed layout')
        banks={'unit':original.clone()}
        for arm in ARMS[1:]:
            v=logical.clone()
            v[changed]=v[changed].clamp_min(FLOORS[arm])
            raw=diagnosis.packed.PACK.pack_scale(v[:,None],-1).reshape_as(original)
            require(torch.equal(raw!=original,mask) and torch.equal(diagnosis.packed.packed_vector(raw),v),'Unexpected change outside the floor')
            banks[arm]=raw
    require({a:diagnosis.sha(v) for a,v in banks.items()}==spec['active_packed_sha256'] and
            len(set(spec['active_packed_sha256'].values()))==3,'Floor packed bytes differ from diagnostic definition')
    return banks


def historical(split,rows,spec):
    expected=spec['historical'][split]
    require(all(digest(ROOT/p)==h for p,h in expected.items()),'Frozen original dev unit source changed')
    design=read(SOURCE/'design.json')
    path=SOURCE/split/'real.npz'
    refsha=expected[str(path.relative_to(ROOT))]
    real=feature_bank(path,refsha,[r['id'] for r in rows],dict(spec['scorer'],source='real MJHQ',
                                                              image_hashes=[digest(Path(r['reference_image'])) for r in rows]))
    folder=SOURCE/'official'/split/label((1.,1.))
    score=read(folder/'fid.json')
    bank,_,seconds,proof=measured('dev',SOURCE,design,split,rows,score,real,refsha)
    return bank,real,dict(source='historical',stage=split,receipt=proof,fid=score['fid'],quality_seconds=seconds,
                          feature_sha256=score['features_sha256'],reference_sha256=refsha,rows_sha256=row_hash(rows))


def bind(spec,strict=False):
    states=packed_states(spec)
    local=Path(__file__).resolve()
    files=[local,Path(common.__file__),Path(diagnosis.__file__),Path(diagnosis.packed.__file__),
           *(local.with_name(k+'.py') for k in ('direct_fid_query_cost','flux_direction_stability','flux_terminal_panel',
               'pixart_fid_kid_panel400','pixart_last_step_paired2000','pixart_scope_baselines400','pixart_reround_fid','compare_flux_supervisors','promote_pixart')),
           ROOT/'scripts/paired_fid_sensitivity.py',ROOT/'scripts/benchmark_frozen_runs.py']
    impl=dict(protocol_sha256=digest(OUT/'protocol.json'),physical=spec['active_packed_sha256'],checkpoint_sha256=spec['checkpoint_sha256'],
              sources={str(p.relative_to(ROOT)):digest(p) for p in files})
    v_impl=read(VROOT/'implementation.json')
    require(v_impl['source_sha256'][str(Path(common.__file__).resolve().relative_to(ROOT))]==digest(Path(common.__file__))
            and v_impl['protocol_sha256']==spec['v_protocol_sha256'],'Reused ordinary measurement helpers differ from the registered V-row implementation')
    impl['v_implementation_sha256']=digest(VROOT/'implementation.json')
    path=OUT/'implementation.json'
    require(path.exists() or not any((OUT/p).exists() for p in ('fit_source.json','fit128','confirm256','selection.json')),'Bind before generating')
    immutable(path,impl,strict)
    return states


def inherited(rows,spec,replay):
    path=OUT/'fit_source.json'
    frozen=read(path) if path.exists() else None
    require(not replay or frozen is not None,'Missing original fit routing')
    route=frozen['source'] if frozen else ('v_row_fit' if (VROOT/'selection.json').is_file() else 'historical')
    require(route in ('historical','v_row_fit'),'Unknown fit control')
    bank,real,original=historical('search',rows,spec)
    source=original
    if route=='v_row_fit':
        require((VROOT/'selection.json').is_file() and (VROOT/'implementation.json').is_file(),'Missing selected donor')
        shared,cohorts=common.register(verify=True)
        _,physical=common.bind(shared,verify=True)
        require(rows==cohorts['search'] and all(shared[k]==spec[k] for k in ('checkpoint_sha256','scorer','steps','resolution','guidance','cohorts','generation_tf32')),
                'Different V-row control conditions or seeds')
        verified=common.phase('fit128',shared,cohorts,physical,None,True)
        folder=VROOT/'fit128'
        require(verified==read(VROOT/'selection.json') and verified['run']==digest(folder/'execution.json')
                and verified['physical']==physical and verified['n']==len(rows)==128,'Invalid V-row FID128 source')
        def array(a):
            file=folder/'features'/(a+'.npz')
            h=verified['feature_sha256'][a]
            mat,_=read_feature(file,rows,h,dict(spec['scorer'],run=verified['run'],arm=a,
                                                ordered_image_receipts_sha256=verified['ordered_receipts_sha256']))
            require(mat.dtype==np.float32 and mat.shape==real.shape,'Wrong V-row feature precision or shape')
            return mat
        require(np.array_equal(array('reference'),real),'Different real FID128 reference features')
        donor=array('unit')
        recorded=verified['scores']['unit']['fid']
        require(abs(recorded-fid_terms(donor,real)['fid'])<1e-7,'Stale V-row unit FID')
        source=dict(source='v_row_fit',fid=recorded,rows_sha256=row_hash(rows),donor_selection_sha256=digest(VROOT/'selection.json'),
                    donor_run=verified['run'],implementation_sha256=verified['implementation_sha256'],unit_physical=physical['unit'],
                    feature_sha256=verified['feature_sha256']['unit'],reference_sha256=verified['feature_sha256']['reference'],
                    ordered_receipts_sha256=verified['ordered_receipts_sha256'],historical=original)
        bank=donor
    immutable(path,source,replay)
    return bank,real,source


def tensor_digest(tensor):
    raw=tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    h=hashlib.sha256()
    for off in range(0,raw.numel(),8*1024*1024):
        h.update(memoryview(raw[off:off+8*1024*1024].cpu().numpy()))
    return h.hexdigest()


class FloorStates:
    def __init__(self,target,banks,hashes):
        require(target.dtype==torch.bfloat16 and target.ndim==1 and set(banks)==set(ARMS)
                and tensor_digest(target)==hashes['unit'] and
                all(v.dtype==target.dtype and v.shape==target.shape and tensor_digest(v)==hashes[a] for a,v in banks.items()),
                'Unmatched native active unit or candidate bytes')
        self.target=target
        self.banks={a:v.to(target.device).clone() for a,v in banks.items()}
        self.current='unit'

    @torch.no_grad()
    def activate(self,arm):
        require(arm in self.banks,'Unknown floor')
        if self.current!=arm:
            if self.current!='unit':
                self.target.copy_(self.banks['unit'])
            if arm!='unit':
                self.target.copy_(self.banks[arm])
            self.current=arm


class Deployment:
    def __init__(self,spec,banks):
        from nunchaku.models.linear import SVDQW4A4Linear
        common.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires RTX 5090 SM120')
        torch.backends.cuda.matmul.allow_tf32=spec['generation_tf32']['matmul']
        torch.backends.cudnn.allow_tf32=spec['generation_tf32']['cudnn']
        self.pipe=flux_dev.load_pipeline('native')
        self.transformer=self.pipe.transformer
        self.groups={k:m for k,m in self.transformer.named_modules() if isinstance(m,SVDQW4A4Linear)}
        require(set(self.groups)==set(read(SOURCE/'official/group_map.json')) and all(m.rank==32 and m.precision=='nvfp4' for m in self.groups.values()),
                'Unexpected deployed layer map')
        layer=self.groups[LAYER]
        self.hashes=spec['active_packed_sha256']
        self.states=FloorStates(layer.smooth_factor,banks,self.hashes)
        fixed=spec['fixed_layer_tensor_sha256']
        require(all(tensor_digest(getattr(layer,k))==v for k,v in fixed.items() if k!='wtscale')
                and bool(torch.all(layer.wcscales==1)),'Different immutable weights or archived smooth vector')
        with safe_open(str(flux_dev.NATIVE_FILE),framework='pt',device='cpu') as ckpt:
            index=diagnosis.packed.convert_flux_state_dict({k:k for k in ckpt.keys()})
            require(float(layer.wtscale)==float(ckpt.get_tensor(index[LAYER+'.wtscale'])),'Wrong official outer weight scale')
        self.fixed=self.fixed_fingerprint()
        for arm in ARMS[1:]+['unit']:
            self.activate(arm)
            require(tensor_digest(self.states.target)==self.hashes[arm],'Installed floor readback differs')
        self.restore_and_check()
        self.evaluator=common.ImageEvaluator(device='cuda',batch_size=8)

    def fixed_fingerprint(self):
        # Includes every other registered transformer tensor and outer scalars kept as Python attributes by Nunchaku.
        return objhash(dict(tensors={k:[str(v.dtype),list(v.shape),tensor_digest(v)] for k,v in self.transformer.state_dict().items() if k!=TARGET},
                            outer={k:float(m.wtscale) for k,m in self.groups.items()}))

    def activate(self,arm):
        self.states.activate(arm)

    def image(self,arm,row):
        require(arm==self.states.current,'Incorrect active floor')
        return flux_dev.generate_one(self.pipe,row,steps=50,resolution=1024)

    def restore_and_check(self):
        self.activate('unit')
        require(tensor_digest(self.states.target)==self.hashes['unit'] and self.fixed_fingerprint()==self.fixed,
                'Ordinary deployment failed restoration or changed a non-target byte')


def choose(scores):
    require(set(scores)==set(ARMS) and all(np.isfinite(s['fid']) for s in scores.values()),'Invalid three-arm FID128')
    return min(ARMS,key=lambda a:scores[a]['fid'])


def advance(winner,scores,seconds):
    require(winner in ARMS[1:] and set(seconds)==set(scores)=={'unit',winner}
            and all(np.isfinite(x['fid']) for x in scores.values()) and all(np.isfinite(x) and x>0 for x in seconds.values()),
            'Invalid two-arm FID256 or latency')
    return bool(scores[winner]['fid']<scores['unit']['fid'] and seconds[winner]<=1.05*seconds['unit'])


def contrast(candidate,unit,real,labels):
    require(candidate.shape==unit.shape==real.shape and len(labels)==len(real)
            and Counter(labels.tolist())=={i:len(real)//8 for i in range(8)},'Unpaired delete-group comparison')
    full=paired_difference(candidate,unit,real)
    d=[]
    for i in range(8):
        keep=labels!=i
        d.append(paired_difference(candidate[keep],unit[keep],real[keep])['difference'])
    ds=np.array(d)
    se=float(np.sqrt((7/8)*np.square(ds-ds.mean()).sum()))
    h=se*float(t.ppf(.975,7))
    return dict(full=full,leave_group_out_delta=d,delete_group_se=se,approximate_t95=[full['difference']-h,full['difference']+h],
                group_indices_sha256=objhash(labels.tolist()))


def stage_result(split,spec,rows,timed,deploy,replay,winner=None):
    is_fit=split=='search'
    arms=ARMS[1:] if is_fit else ['unit',winner]
    folder=OUT/('fit128' if is_fit else 'confirm256')
    file=folder/'execution.json'
    old,real,entered=inherited(rows,spec,replay) if is_fit else historical(split,rows,spec)
    # Match the retained control's generator settings; the historical Campaign uses four CPU threads and the V-row driver uses two.
    cpu_threads=2 if read(OUT/'fit_source.json')['source']=='v_row_fit' else 4
    torch.set_num_threads(cpu_threads)
    live=None if replay else deploy()
    if live is None:
        require(file.exists(),'Missing archived generation identity')
        fixed=read(file)['fixed_transformer_sha256']
        gpu=read(file)['gpu']
    else:
        gpu=torch.cuda.get_device_name()
        fixed=live.fixed
    require('5090' in gpu and len(fixed)==64 and all(c in '0123456789abcdef' for c in fixed),'Invalid hardware or fixed transformer fingerprint')
    if not is_fit:
        require(fixed==read(OUT/'fit128/execution.json')['fixed_transformer_sha256'],'Fit/confirmation used different immutable tensors')
    ex=dict(model=spec['model'],source_design_sha256=spec['source_design_sha256'],stage=split,ordinary=True,steps=50,
            protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
            arms=arms,physical={a:spec['active_packed_sha256'][a] for a in arms},fixed_transformer_sha256=fixed,
            checkpoint_sha256=spec['checkpoint_sha256'],gpu=gpu,capability=[12,0],generation_cpu_threads=cpu_threads,cohort=spec['cohorts'][split],
            generation_tf32=spec['generation_tf32'],clock_rows_sha256=row_hash(timed),fit_source_sha256=digest(OUT/'fit_source.json'),
            selection_sha256=None if is_fit else digest(OUT/'selection.json'))
    immutable(file,ex,replay)
    run=digest(file)
    start=folder/'wall_start.json'
    if not start.exists():
        immutable(start,dict(run=run,unix_seconds=time.time()),replay)
    require(read(start)['run']==run,'Stale phase start')
    try:
        banks,receipt=common.features(folder,rows,arms,run,spec['scorer'],live)
        require(np.array_equal(real,banks['reference']),'Fresh and original MJHQ features differ')
        scores=receipt['scores'].copy()
        result=dict(n=len(rows),run=run,physical=spec['active_packed_sha256'],cohort_sha256=row_hash(rows),fresh_roles=arms,
                    checkpoint_sha256=spec['checkpoint_sha256'],fixed_transformer_sha256=fixed,protocol_sha256=ex['protocol_sha256'],
                    implementation_sha256=ex['implementation_sha256'],source_route_sha256=ex['fit_source_sha256'],
                    ordered_receipts_sha256=receipt['ordered_receipts_sha256'],order_sha256=receipt['order_sha256'],
                    feature_sha256=dict(receipt['feature_sha256']))
        if is_fit:
            scores['unit']=fid_terms(old,real)
            require(abs(scores['unit']['fid']-entered['fid'])<1e-7,'Inherited FID128 unit differs')
            result['feature_sha256']['unit']=entered['feature_sha256']
            result.update(winner=choose(scores),inherited_roles=['unit'],same_generation_session_as_unit=False,unit_source=entered,
                          expected_new_quality_images=2*len(rows),delta_from_unit={a:scores[a]['fid']-scores['unit']['fid'] for a in ARMS})
        else:
            clock=common.clock_session(folder,timed,arms,run,live)
            seconds=clock['median_seconds']
            labels=stratify(rows)
            require(labels.tolist()==spec['uncertainty']['indices'],'Different predeclared validation groups')
            repeat=contrast(banks['unit'],old,real,labels)
            diff=contrast(banks[winner],banks['unit'],real,labels)
            require(abs(diff['full']['difference']-(scores[winner]['fid']-scores['unit']['fid']))<1e-7,'Inconsistent held-out FID')
            delta=banks['unit'].astype(np.float64)-old
            result.update(selected=winner,selection_sha256=ex['selection_sha256'],inherited_roles=[],same_generation_session_as_unit=True,
                          selected_minus_unit=diff,historical_unit=entered,repeat_fresh_minus_historical=repeat,
                          repeat_feature_rms=float(np.sqrt(np.square(delta).mean())),median_seconds=seconds,
                          latency_ratio=seconds[winner]/seconds['unit'],latency_sha256=digest(folder/'latency.json'),
                          advance=advance(winner,scores,seconds),expected_new_quality_images=2*len(rows))
    finally:
        if live is not None:
            live.restore_and_check()
    end=folder/'wall_end.json'
    if not end.exists():
        immutable(end,dict(run=run,unix_seconds=time.time()),replay)
    result.update(scores=scores,cost=common.cost(folder,run,len(rows),arms,not is_fit))
    destination=OUT/('selection.json' if is_fit else 'confirmation.json')
    immutable(destination,result,replay,numeric=True)
    return read(destination)


def execute(stage):
    strict=stage=='verify'
    spec,cohorts=register(strict)
    states=bind(spec,strict)
    if stage=='prepare':
        # Authenticate the legal immutable fallback and original validation repeat now, independent of V-row progress.
        for split,rows in cohorts.items():
            historical(split,rows,spec)
        return
    require({k:os.environ.get(k) for k in spec['scorer']['blas_thread_environment']}==spec['scorer']['blas_thread_environment'],
            'Match the registered BLAS/OMP environment')
    if strict:
        require((OUT/'completion.json').is_file(),'Missing complete floor FID outcome')
    @lru_cache(maxsize=1)
    def deploy():
        return Deployment(spec,states)
    selected=OUT/'selection.json'
    if strict or stage=='confirm':
        require(selected.is_file(),'Awaiting complete floor FID128 selection')
    timed=cohorts['search'][:13]
    fit=stage_result('search',spec,cohorts['search'],timed,deploy,strict or selected.is_file())
    winner=fit['winner']
    require(winner==choose(fit['scores']),'Invalid selected floor')
    base=dict(selected=winner,selection_sha256=digest(selected),implementation_sha256=digest(OUT/'implementation.json'),
              protocol_sha256=digest(OUT/'protocol.json'),fit_new_quality_images=fit['cost']['committed_quality_images'],
              fit_reused_quality_images=len(cohorts['search']),fit_source_sha256=digest(OUT/'fit_source.json'))
    if winner=='unit':
        require(not any((OUT/k).exists() for k in ('confirm256','confirmation.json')),'Confirmation work conflicts with unit selection')
        done=dict(**base,status='closed_unit',n=0,advance=False,new_quality_images=0,new_timing_calls=0)
    elif stage=='fit':
        return fit
    else:
        val=stage_result('confirm',spec,cohorts['confirm'],timed,deploy,strict or (OUT/'confirmation.json').is_file(),winner)
        done=dict(**base,status='measured',n=len(cohorts['confirm']),advance=val['advance'],confirmation_sha256=digest(OUT/'confirmation.json'),
                  latency_sha256=val['latency_sha256'],new_quality_images=val['cost']['committed_quality_images'],
                  new_timing_calls=val['cost']['committed_timing_calls'])
    immutable(OUT/'completion.json',done,strict)
    print(done['status'],winner,done['n'],flush=True)
    return done


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit','confirm','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
