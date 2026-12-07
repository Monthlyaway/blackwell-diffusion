"""Independently measure the gated PixArt terminal fixed- and joint-code policies on 400 ordinary trajectories each."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import pixart_reround_fid as fit
import pixart_kv_fid_search as ordinary
from blackwell_quant.runtime import encode_manifest, encoder_cache_key, embedding_provenance, generate_one
from pixart_joint_ordinary400 import device_layout
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_terminal_gradient import ANCHOR, BANK, CONFIG, read_bank
from promote_pixart import complete_references
from run_experiments import state_fingerprint

ROOT, OUT = fit.ROOT,fit.OUT.parent/'reround_ordinary400_v1'
read,require,record,digest = fit.read,fit.require,fit.record,fit.digest
DESIGN=fit.OUT/'ordinary400_design.json'
ARMS=('baseline','fixed_1pct','joint_1pct')
MAP=dict(zip(ARMS,fit.ORDER,strict=True))


def disjoint(panels):
    for key,normalize in [('id',str),('filename',str),('prompt',fit.lexical)]:
        seen=set()
        for cohort in panels:
            these={normalize(r[key]) for r in cohort}
            require(len(these)==len(cohort) and not seen.intersection(these), 'Duplicate or overlapping '+key+' in registered cohorts')
            seen.update(these)


def prepare():
    plan=read(DESIGN)
    old=read(fit.OUT/'protocol.json')
    files=[ROOT/plan['experiments']['confirm400'],fit.prior.OUT/'fit_manifest.json',fit.prior.PREFIXES/'rerank_manifest.json',ROOT/'results/fid_protocol/final5000.json']
    require(plan['protocol']==digest(fit.OUT/'protocol.json') and plan['arms']==list(ARMS) and plan['model']=='PixArt-Sigma'
            and (plan['steps'],plan['resolution'])==(20,1024) and plan['reference_and_prompt_disjoint'] is True
            and [digest(f) for f in files]==plan['cohorts_sha256'],'Changed ordinary registration')
    panels=[read(p) for p in files]
    rows,train,dev,final=panels
    require(tuple(map(len,panels))==(400,100,160,5000),'Unexpected registered cohort lengths')
    disjoint(panels)
    labels=groups(rows)
    require(all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==j).values())==[4]*10 for j in range(10)),
            'Unbalanced category omissions')
    depth=read(files[0].parent/'confirmation_protocol.json')
    refs=objhash([digest(Path(r['reference_image'])) for r in rows])
    require(objhash(labels.tolist())==depth['groups_sha256'] and refs==depth['references_sha256'] and
            digest(files[0])==depth['manifest_sha256'] and complete_references(rows)==read(files[0].parent/'design.json')['reference_archive'],
            'Different independent 400-row reference archive or paired omission groups')
    cfg=read(CONFIG)
    require((cfg['model'],cfg['backend'],cfg['execution_kind'],cfg['resolution'],cfg['denoising_steps'],cfg['batch_size'])==('pixart','native','native',1024,20,1)
            and cfg['encoder_provenance']==embedding_provenance('pixart') and state_fingerprint(ROOT/cfg['state_dir'])==cfg['state_fingerprint']
            and all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in cfg['runtime_sha256'].items())
            and all(digest(ROOT/'artifacts/models/pixart'/k)==v for k,v in old['native_model'].items())
            and all(digest(ROOT/k)==v for k,v in old['source_sha256'].items())
            and all(version(k)==v for k,v in old['packages'].items()), 'Different native model, package versions or replay implementation')
    metadata=read(CONFIG.with_name('layer_metadata.json'))
    require(len(metadata)==280 and all((v['rank'],v['physical_rank'],v['execution_kind'])==(32,32,'native_nvfp4') for v in metadata.values()),
            'Expected 280 native rank32 projections')
    physical,hashes,_=fit.candidates()
    require(hashes==old['physical'] and len({(v['qweight'],v['wscales']) for v in hashes.values()})==3 and
            old['ordered_rows']==dict(fit100=objhash(train),development160=objhash(dev)), 'Wrong parent candidate bytes or panel')
    deps=[Path(__file__),Path(fit.__file__),Path(ordinary.__file__),Path(__file__).with_name('pixart_joint_ordinary400.py'),
          Path(__file__).with_name('pixart_last_step_paired2000.py'),Path(__file__).with_name('pixart_scope_baselines400.py'),
          Path(__file__).with_name('pixart_fid_kid_panel400.py'),Path(__file__).with_name('confirm_pixart_terminal.py'),
          Path(__file__).with_name('promote_pixart.py'),ROOT/'scripts/search_fid_features.py',ROOT/'scripts/benchmark_frozen_runs.py']
    spec=dict(registration_sha256=digest(DESIGN),parent_protocol_sha256=plan['protocol'],manifest_sha256=plan['cohorts_sha256'][0],
              ordered_rows_sha256=objhash(rows),groups_sha256=objhash(labels.tolist()),references_sha256=refs,model=plan['model'],
              deployment=old['deployment'],source_config_sha256=digest(CONFIG),layer_metadata_sha256=digest(CONFIG.with_name('layer_metadata.json')),
              state_fingerprint=cfg['state_fingerprint'],physical={a:hashes[MAP[a]] for a in ARMS},packages=old['packages'],scorer=ordinary.policy(),
              promotion=plan['gate'],larger_final=plan['final_gate'],primary=plan['primary'],
              source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in deps})
    file=OUT/'implementation.json'
    if not file.exists():
        require(not any((OUT/p).exists() for p in ('selection.json','ordinary','confirmation.json','completion.json')),
                'Bind the independent implementation before opening the confirmation')
    record(file,spec,immutable=True)
    return rows,labels,spec,physical


def gate(selected,fit_scores,development):
    require(fit.choose(fit_scores)==selected and set(development)==set(fit.ORDER) and
            all(np.isfinite(x['fid']) for x in development.values()), 'Invalid fit winner or development FIDs')
    return bool(selected=='joint' and development['joint']['fid']<min(development['baseline']['fid'],development['fixed']['fid']))


def parent_decision():
    # Re-read authenticated source, rendered PNGs and feature receipts without writing to the development experiment.
    source=read(fit.OUT/'prefixes.json')
    spec=read(fit.OUT/'protocol.json')
    rows=read(ANCHOR)
    reference=BANK/'anchor/real.npz'
    original=read(fit.prior.PREFIXES/'design.json')['design']
    require(digest(reference)==original['original_real_bank_sha256'] and digest(ANCHOR)==original['anchor_manifest_sha256'],'Different MJHQ feature archive')
    real=read_bank(reference,rows,[Path(r['reference_image']) for r in rows],'MJHQ')
    lookup={r['id']:i for i,r in enumerate(rows)}
    train=None
    for name,manifest,report in [('fit100',fit.prior.OUT/'fit_manifest.json','fit.json'),
                                 ('development160',fit.prior.PREFIXES/'rerank_manifest.json','development160.json')]:
        cohort=read(manifest)
        ref=real[[lookup[r['id']] for r in cohort]]
        ex_path=fit.OUT/name/'execution.json'
        ex=read(ex_path)
        parent_sha=digest(fit.OUT/'fit.json') if name=='development160' else None
        require(all(rows[lookup[r['id']]]==r for r in cohort) and objhash(cohort)==spec['ordered_rows'][name]
                and fit.sha(torch.from_numpy(ref))==spec['ordered_real_features'][name]
                and fit.sources(cohort,spec['physical'],name=='fit100')==source[name]
                and objhash(source[name])==spec['archive_stage_sha256'][name] and '5090' in ex['gpu']
                and ex==dict(stage=name,protocol_sha256=digest(fit.OUT/'protocol.json'),source_sha256=spec['archive_stage_sha256'][name],
                        prefixes_sha256=digest(fit.OUT/'prefixes.json'),n=len(cohort),selection_sha256=parent_sha,physical=spec['physical'],
                        gpu=ex['gpu'],matmul_tf32=False,cudnn_tf32=True,stable_down=False),'Changed FID100/160 execution or source rows')
        run=digest(ex_path)
        receipts=[]; banks={a:[] for a in fit.ORDER}
        for r in cohort:
            features,receipt=fit.row_features(name,r,source[name][r['id']],spec,run,None)
            receipts.append(receipt)
            for a,v in features.items():
                banks[a].append(v)
        banks={k:np.stack(v) for k,v in banks.items()}
        rebuilt=dict(stage=name,n=len(cohort),run=run,ordered_rows_sha256=spec['ordered_rows'][name],
                     real_features_sha256=spec['ordered_real_features'][name],row_receipts_sha256=objhash(receipts),
                     feature_bank_sha256={a:fit.sha(torch.from_numpy(v)) for a,v in banks.items()})
        if name=='fit100':
            scores={a:fit.fid_terms(v,ref) for a,v in banks.items()}
            rebuilt.update(scores=scores,selected=fit.choose(scores),selection_metric='matched_FID100')
            train=read(fit.OUT/report)
        else:
            rebuilt.update(selected=train['selected'],fit_sha256=parent_sha,group_count=8,
                           **fit.development(banks,ref,fit.balanced_groups(cohort,8),train['selected']))
        fit.verify_values(read(fit.OUT/report),rebuilt)
    end=read(fit.OUT/'completion.json')
    require(end==dict(status='measured_development',n_fit=100,n_development=160,selected=train['selected'],
                      fit_sha256=digest(fit.OUT/'fit.json'),development_sha256=digest(fit.OUT/'development160.json'),
                      protocol_sha256=digest(fit.OUT/'protocol.json')), 'Inconsistent parent completion')
    dev=read(fit.OUT/'development160.json')
    promote=gate(train['selected'],train['scores'],dev['scores'])
    return dict(eligible=promote,selected=train['selected'],fit100_fid={a:v['fid'] for a,v in train['scores'].items()},
                development160_fid={a:v['fid'] for a,v in dev['scores'].items()},parent_receipts=end,
                parent_completion_sha256=digest(fit.OUT/'completion.json'),implementation_sha256=digest(OUT/'implementation.json'))


class LastFF:
    """The public image call includes hook registration, both parameter switches and restoration."""
    def __init__(self,physical,expected):
        self.pipe=fit.prior.load_pipeline('pixart')
        layout=fit.prior.replace_layers(self.pipe.transformer,fit.diagnostic.STATE,'native')
        require(layout==expected,'Loaded metadata differ from the frozen 280 projections')
        names,raw=device_layout(self.pipe.transformer,list(expected))
        require(names==sorted(expected) and len(names)==280 and not raw,'Incomplete native coverage')
        self.pipe.transformer.eval().requires_grad_(False)
        self.pipe.vae.eval().requires_grad_(False)
        self.ff=fit.layer_for(self.pipe)
        self.q,self.s=self.ff.native.qweight,self.ff.native.wscales
        self.original=(self.q.detach().clone(),self.s.detach().clone())
        self.banks={a:(q.to(self.q),fit.scale.pack_scales(s).to(self.s)) for a,(q,s) in physical.items()}
        self.current=None
        self.assert_original()
        require(torch.equal(self.original[0],self.banks['baseline'][0]) and
                torch.equal(self.original[1].view(torch.uint8),self.banks['baseline'][1].view(torch.uint8)),'Live terminal original differs')
        self.baseline_checked=False

    def assert_original(self):
        require(torch.equal(self.q,self.original[0]) and torch.equal(self.s.view(torch.uint8),self.original[1].view(torch.uint8)),
                'Original terminal parameters were not restored')

    def activate(self,arm):
        require(arm in MAP,'Unknown ordinary intervention')
        self.current=arm

    @torch.no_grad()
    def image(self,arm,row):
        require(self.current==arm and arm in MAP,'Undeclared arm switch')
        if arm=='baseline' and self.baseline_checked:
            return generate_one(self.pipe,'pixart',row,1024,20)
        calls=0
        dirty=False
        def switch(_layer,_args):
            nonlocal calls,dirty
            calls+=1
            require(calls<=20,'More than twenty terminal FF calls')
            if calls==20 and arm!='baseline':
                q,s=self.banks[MAP[arm]]
                dirty=True
                if arm=='joint_1pct':
                    self.q.copy_(q)
                self.s.copy_(s)
        try:
            with self.ff.register_forward_pre_hook(switch):
                image=generate_one(self.pipe,'pixart',row,1024,20)
            require(calls==20,'Missing original or intervened final terminal FF call')
        finally:
            if dirty:
                if arm=='joint_1pct':
                    self.q.copy_(self.original[0])
                self.s.copy_(self.original[1])
        if arm=='baseline':
            self.baseline_checked=True
        return image


def final_gate(scores,seconds):
    require(set(scores)==set(seconds)==set(ARMS) and all(np.isfinite(v['fid']) for v in scores.values())
            and all(np.isfinite(v) and v>0 for v in seconds.values()),'Invalid ordinary FID or latency')
    return bool(scores['joint_1pct']['fid']<min(scores['fixed_1pct']['fid'],scores['baseline']['fid'])
                and seconds['joint_1pct']<=1.05*seconds['baseline'])


def measure(rows,labels,spec,physical,replay):
    folder=OUT/'ordinary'
    deployment=None
    if replay:
        require(all((folder/name).is_file() for name in ('execution.json','latency.json')) and (OUT/'confirmation.json').is_file(),
                'Incomplete ordinary evidence')
        gpu=read(folder/'execution.json')['gpu']
        cache=ROOT/'artifacts/embeddings/pixart'
    else:
        require(torch.cuda.get_device_capability()==(12,0),'Expected SM120')
        ordinary.exclusive()
        gpu=torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        cache=encode_manifest('pixart',rows)
        deployment=LastFF(physical,read(CONFIG.with_name('layer_metadata.json')))
    require('5090' in gpu,'Expected the RTX 5090')
    ex=dict(stage='ordinary',n=len(rows),source_sha256=digest(OUT/'implementation.json'),selection_sha256=digest(OUT/'selection.json'),
            manifest_sha256=spec['manifest_sha256'],physical=spec['physical'],ordered_rows_sha256=spec['ordered_rows_sha256'],
            embeddings_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows]),references_sha256=spec['references_sha256'],
            scorer=spec['scorer'],gpu=gpu,native_layer_count=280,terminal_only_at_call=20,matmul_tf32=False,cudnn_tf32=True)
    record(folder/'execution.json',ex,immutable=True)
    run=digest(folder/'execution.json')
    banks,summary=ordinary.measure(folder,rows,list(ARMS),run,spec['scorer'],deployment)
    require(all(x.dtype==np.float32 and x.shape==(400,2048) and np.isfinite(x).all() for x in banks.values()),'Invalid FID400 features')
    if deployment is not None:
        deployment.assert_original()
    seconds=ordinary.benchmark(folder,deployment,rows,list(ARMS),run)
    if deployment is not None:
        deployment.assert_original()
    ref=banks.pop('reference')
    pairs={'joint_minus_fixed':('joint_1pct','fixed_1pct'),'joint_minus_baseline':('joint_1pct','baseline'),
           'fixed_minus_baseline':('fixed_1pct','baseline')}
    contrasts={k:paired_estimates(banks[a],banks[b],ref,labels) for k,(a,b) in pairs.items()}
    for name,(a,b) in pairs.items():
        require(abs(contrasts[name]['full']['delta']['fid']-(summary['scores'][a]['fid']-summary['scores'][b]['fid']))<1e-7,
                'Paired FID disagrees with realized image bank')
    advance=final_gate(summary['scores'],seconds)
    result=dict(**summary,roles=list(ARMS),physical=ex['physical'],groups_sha256=spec['groups_sha256'],contrasts=contrasts,
                median_seconds=seconds,latency_sha256=digest(folder/'latency.json'),latency_ratio=seconds['joint_1pct']/seconds['baseline'],
                selection_sha256=ex['selection_sha256'],advance=advance)
    if replay:
        fit.verify_values(read(OUT/'confirmation.json'),result)
    else:
        record(OUT/'confirmation.json',result,immutable=True)
    return advance


def run(stage):
    rows,labels,spec,physical=prepare()
    if stage=='prepare':
        return
    if stage=='verify':
        require((OUT/'completion.json').is_file() and (OUT/'selection.json').is_file(),'Missing final decision')
    decision=parent_decision()
    record(OUT/'selection.json',decision,immutable=True)
    end=dict(status='not_advanced',n=0,advance=False,selection_sha256=digest(OUT/'selection.json'),implementation_sha256=digest(OUT/'implementation.json'))
    if decision['eligible']:
        advance=measure(rows,labels,spec,physical,stage=='verify' or (OUT/'confirmation.json').is_file())
        end.update(status='measured',n=400,advance=advance,run=digest(OUT/'ordinary/execution.json'),
                   confirmation_sha256=digest(OUT/'confirmation.json'),latency_sha256=digest(OUT/'ordinary/latency.json'))
    else:
        require(not any((OUT/k).exists() for k in ('ordinary','confirmation.json')), 'Ordinary outputs conflict with closed gate')
    record(OUT/'completion.json',end,immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','run','verify'))
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
