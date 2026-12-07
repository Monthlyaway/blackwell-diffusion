"""Compare static marginal-Fréchet and paired-LS SANA output heads using repeated generated-image FID."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

import sana_public_velocity_fd as fd
import sana_public_velocity_fid as donor

ROOT, stock, study = donor.ROOT, donor.stock, donor.study
read, digest, freeze, require, objhash = donor.read, donor.digest, donor.freeze, donor.require, donor.objhash
OUT = donor.OUT.parent/'public_velocity_fd_fid_v1'
ARMS = ['stock','static','moment']
PASSES = donor.PASSES
FIT_RESULT = '27136ae6f9745d90107dc7ec7c1962a1669f87d16d8065cda7cfb8e5d4486181'
DONOR_PROTOCOL = 'a31b91a6044605e92a465a269fad52d8fe562f2018a6c99ad5730d2d3fddd8c5'


def register():
    if not (OUT/'protocol.json').exists():
        require(not any((root/p/'completion.json').exists() for root in [OUT,donor.OUT] for p in PASSES)
                and not any((root/'selection.json').exists() for root in [OUT,donor.OUT]),
                'Register before the first generated-image search result')
    require(digest(donor.OUT/'protocol.json')==DONOR_PROTOCOL and digest(fd.OUT/'result.json')==FIT_RESULT,
            'Different original-wheel image protocol or fitted Fréchet head')
    search,confirm,old,base=donor.register()
    result=read(fd.OUT/'result.json')
    weights=read(fd.OUT/'weights.json')
    affine=load_file(fd.OUT/'moment_affine.safetensors')
    heads=dict(stock=old['stock'],static=old['diagonal'],moment=load_file(fd.OUT/'moment_head.safetensors'))
    words={k:donor.word_ids(v) for k,v in heads.items()}
    require(result['status']=='measured_cpu' and result['fit_sha256']==digest(fd.OUT/'weights.json')
            and result['ls_result_sha256']==base['source_fit'] and result['driver_sha256']==digest(Path(fd.__file__))
            and weights['ls']['head']==digest(fd.ls.OUT/'diagonal_head.safetensors')
            and weights['physical_head_sha256']==digest(fd.OUT/'moment_head.safetensors')
            and weights['affine_sha256']==digest(fd.OUT/'moment_affine.safetensors')
            and weights['fit_rows']==read(fd.ls.OUT/'binding.json')['fit']
            and torch.equal(affine['A'],affine['A'].diag().diag())
            and donor.word_ids(fd.ls.fold_head(heads['stock'],affine['A'],affine['b']))==words['moment'],
            'Different diagonal physical head or velocity fitting population')
    physical={a:objhash(dict(release=base['release'],heads=[words[a]]*20)) for a in ARMS}
    require(all(physical[a]==base['physical'][a] for a in ARMS[:2]) and len(set(physical.values()))==3,
            'Static supervision comparison requires three distinct physical deployments')
    spec=dict(source_fit=FIT_RESULT,source_weights=result['fit_sha256'],source_head=weights['physical_head_sha256'],
              donor_protocol=DONOR_PROTOCOL,release=base['release'],wheel=base['wheel'],words=words,physical=physical,
              arms=ARMS,settings=base['settings'],tf32=base['tf32'],scorer=base['scorer'],panels=base['panel_audit']['panels'],
              native_logical_projections=160,static_head='One ordinary BF16 Linear, constant through all 20 denoiser calls. Both fits use 32 scales and 32 intercepts.',
              source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(fd.__file__),Path(donor.__file__)]},
              motivation='Post hoc to held-out velocity proxy findings; registered before image FID. Test the all-step static proxy ranking with one newly rendered head.',
              objective='Minimize the arithmetic mean of two ordinary CleanFID400 realizations per arm. Exact ties prefer stock, then static paired LS, then moment. Each session has the same 400 IDs, seeds, real JPEGs and scorer. No pooling of repeated prompts.',
              search='Reuse authenticated stock/static session A and B banks from the donor. Generate moment A and B in separate fresh processes, independently of the two donor processes. Arm and process are confounded during search. Report each session contrast and the mean.',
              holdout='Freeze both study selections first. Re-render stock, static and moment together on 400 disjoint prompts in one new process. Primary contrast moment minus static. Secondary both versus stock and FID-selected winner versus stock. Ten paired category-balanced delete groups, approximate t(9).',
              timing='Release wheel, resident physical BF16 heads, original 20-step solver. Interleaved three warmups and ten synchronized ordinary invocations per arm. Hashes, hooks and image receipts are outside timed calls.')
    freeze(OUT/'protocol.json',spec)
    return search,confirm,heads,spec


class StaticHeads:
    def __init__(self,heads,pipe=None):
        self.pipe=stock.load_public() if pipe is None else pipe
        base=self.pipe.transformer.proj_out
        self.words={a:donor.word_ids(h) for a,h in heads.items()}
        require(type(base) is torch.nn.Linear and donor.word_ids(base.state_dict())==self.words['stock']
                and base.bias.dtype==base.weight.dtype==torch.bfloat16
                and (pipe is not None or (base.weight.shape==(32,2240) and base.weight.is_cuda and base.bias.is_cuda)),
                'Different actual stock BF16 output head')
        self.layers={'stock':base}
        for a in ARMS[1:]:
            layer=deepcopy(base)
            layer.load_state_dict(heads[a],strict=True)
            self.layers[a]=layer
        self.pointers={a:(v.weight.data_ptr(),v.bias.data_ptr()) for a,v in self.layers.items()}
        self.validate()

    def validate(self):
        require(all(donor.word_ids(v.state_dict())==self.words[a] and self.pointers[a]==(v.weight.data_ptr(),v.bias.data_ptr())
                    for a,v in self.layers.items()) and len(set(self.pointers.values()))==len(ARMS),
                'Resident static SANA head, storage address or dtype changed')

    def activate(self,arm):
        self.pipe.transformer.proj_out=self.layers[arm]

    def image(self,arm,row):
        return study.generate_one(self.pipe,'sana',row,1024,20)


@contextmanager
def quality_trace(deploy,folder,run):
    seen=[]
    def observer(role):
        def record(_layer,_inputs,_output):
            seen.append(role)
        return record
    handles=[op.register_forward_hook(observer(role)) for role,op in deploy.layers.items()]
    class Trace:
        activate=deploy.activate
        def image(self,arm,row):
            seen.clear()
            image=deploy.image(arm,row)
            require(seen==[arm]*20,'Wrong physical output-head sequence')
            freeze(folder/'observed'/arm/(row['filename']+'.json'),dict(run=run,id=row['id'],seed=row['seed'],arm=arm,
                   heads=list(seen),rgb_sha256=sha256(image.tobytes()).hexdigest()))
            return image
    try:
        yield Trace()
    finally:
        for h in handles:
            h.remove()


def call_evidence(folder,rows,arms,run):
    hashes=[]
    for a in arms:
        for row in rows:
            name=row['filename']
            receipt=folder/'observed'/a/(name+'.json')
            obs=read(receipt)
            with Image.open(folder/'images'/a/(name+'.png')) as im:
                require(im.mode=='RGB' and im.size==(1024,1024) and obs==dict(run=run,id=row['id'],seed=row['seed'],arm=a,
                        heads=[a]*20,rgb_sha256=sha256(im.tobytes()).hexdigest()), 'Unmatched observed output-head call or PNG')
            hashes.append(digest(receipt))
    return dict(count=len(hashes),ordered_sha256=objhash(hashes))


def measure(stage,rows,heads,spec,*,replay,gate=None):
    root=OUT/stage
    complete=root/'completion.json'
    arms=ARMS if stage=='confirm' else ['moment']
    cohort=spec['panels']['confirm' if stage=='confirm' else 'search']
    require(objhash(rows)==cohort['ordered_rows_sha256'] and len(rows)==cohort['n']==400,'Wrong static SANA population')
    if replay:
        require(complete.is_file(),'Missing published static-head session')
        attempt=read(complete)['attempt']
        require(len(attempt)==32 and all(c in '0123456789abcdef' for c in attempt),'Invalid attempt identifier')
    else:
        require(not complete.exists(),'Already completed session')
        donor.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Require SM120 RTX 5090')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        attempt=uuid4().hex
    folder=root/'attempts'/attempt/stage
    ex=folder/'execution.json'
    process=read(ex)['process'] if replay else donor.process_id()
    embeddings=donor.panels.embeddings(rows,encode=not replay)
    if stage in PASSES:
        for p in PASSES:
            require((donor.OUT/p/'completion.json').is_file() and read(donor.OUT/p/'execution.json')['embeddings_sha256']==embeddings,
                    'Wait for both matched donor search sessions')
    order=donor.orders(rows,arms,'masked-kv/'+stage)
    execution=dict(stage=stage,process=process,protocol=digest(OUT/'protocol.json'),cohort=cohort,
                   embeddings=embeddings,arms=arms,physical={a:spec['physical'][a] for a in arms},scorer=spec['scorer'],
                   order_sha256=objhash(order),gate=gate)
    freeze(ex,execution)
    run=digest(ex)
    deploy=None if replay else StaticHeads(heads)
    try:
        if replay:
            banks,ordinary=study.measure(folder,rows,arms,run,spec['scorer'])
        else:
            with quality_trace(deploy,folder,run) as traced:
                banks,ordinary=study.measure(folder,rows,arms,run,spec['scorer'],traced)
            deploy.validate()
        require(ordinary['order_sha256']==execution['order_sha256'],'Different registered interleaving')
        observed=call_evidence(folder,rows,arms,run)
        timing=None
        if stage=='confirm':
            require(not replay or (folder/'latency.json').is_file(),'Missing original interleaved timing')
            seconds=study.benchmark(folder,deploy,rows,arms,run)
            timing=dict(seconds=seconds,clock=str((folder/'latency.json').relative_to(ROOT)),sha256=digest(folder/'latency.json'))
    finally:
        if deploy is not None:
            deploy.activate('stock')
            deploy.validate()
    report=dict(attempt=attempt,folder=str(folder.relative_to(ROOT)),run=run,process=process,observed=observed,
                ordinary=ordinary,timing=timing,embeddings=embeddings)
    donor.store_result(complete,report)
    return banks,read(complete)


def statistics(phases,labels):
    require(len(phases) in (1,2) and set(labels.tolist())==set(range(10)) and len(set(np.bincount(labels)))==1,
            'Wrong number of realizations or unbalanced deletes')
    ref=next(iter(phases.values()))['reference']
    require(all(set(b)=={'reference',*ARMS} and np.array_equal(b['reference'],ref) and
                all(x.shape==ref.shape for x in b.values()) for b in phases.values()),'Unmatched reference bank or physical arms')
    tables=[]
    for cut in [None,*range(10)]:
        keep=slice(None) if cut is None else labels!=cut
        single={p:{a:study.fid_terms(b[a][keep],ref[keep])['fid'] for a in ARMS} for p,b in phases.items()}
        tables.append(single|{'mean':{a:float(np.mean([v[a] for v in single.values()])) for a in ARMS}})
    require(all(np.isfinite(list(v.values())).all() for table in tables for v in table.values()),'Nonfinite FID')
    contrasts={}
    for p in tables[0]:
        for a,b in [('moment','static'),('moment','stock'),('static','stock')]:
            seq=[table[p][a]-table[p][b] for table in tables]
            contrasts[p+'/'+a+'_minus_'+b]=donor.confidence(seq[0],seq[1:])
    return dict(fids=tables[0],contrasts=contrasts,selected=min(ARMS,key=tables[0]['mean'].__getitem__))


def repeat_evidence(rows,phases,files):
    result={}
    for a in ARMS:
        p,q=PASSES
        hashes=[]
        for phase in PASSES:
            with np.load(files[phase][a],allow_pickle=False) as archive:
                require(archive['ids'].tolist()==[r['id'] for r in rows],'Changed same-seed repeat bank order')
                hashes.append(json.loads(str(archive['provenance']))['image_hashes'])
        delta=phases[p][a].astype(np.float64)-phases[q][a]
        result[a]=dict(identical_pngs=sum(x==y for x,y in zip(*hashes,strict=True)),n=len(rows),
                       paired_feature_mse=float(np.square(delta).mean()))
    return result


def sibling_decision():
    path=donor.OUT/'selection.json'
    require(path.is_file(),'Freeze the sibling schedule selection first')
    choice=read(path)
    idents={p:digest(donor.OUT/p/'completion.json') for p in PASSES}
    winner,means=donor.select({p:choice['fids'][p] for p in PASSES})
    require(choice['selected']==winner and choice['fids']['mean']==means and choice['protocol']==DONOR_PROTOCOL
            and choice['sessions']==list(idents.values()) and choice['selected_head_sha256']==digest(donor.OUT/'selected_head.safetensors')
            and choice['physical']==read(donor.OUT/'protocol.json')['physical'][winner],'Different frozen sibling decision')
    return choice


def choose(rows,heads,spec,*,verify):
    if not (OUT/'both_selections.json').exists():
        require(not (OUT/'confirm').exists() and not (donor.OUT/'confirm').exists(),
                'Both decisions must be frozen before either holdout starts')
    sibling=sibling_decision()
    phases,files,processes,proofs={},{},{},{}
    oldspec=read(donor.OUT/'protocol.json')
    for p in PASSES:
        old,source=donor.measure_stage(p,rows,list(donor.ARMS),{'stock':heads['stock'],'diagonal':heads['static']},oldspec,replay=True)
        fresh,new=measure(p,rows,heads,spec,replay=True)
        donor.verify_numbers(sibling['fids'][p],{a:source['ordinary']['scores'][a]['fid'] for a in donor.ARMS})
        require(np.array_equal(fresh['reference'],old['reference']) and
                read(donor.OUT/p/'execution.json')['embeddings_sha256']==new['embeddings'],'Unmatched donor population, references or embeddings')
        phases[p]=dict(stock=old['stock'],static=old['static'],moment=fresh['moment'],reference=old['reference'])
        files[p]={a:(ROOT/new['folder'] if a=='moment' else donor.OUT/p)/'features'/(a+'.npz') for a in ARMS}
        processes[p+'/donor']=source['calls']['processes']
        processes[p+'/moment']=[new['process']]
        proofs[p]=dict(donor_completion=digest(donor.OUT/p/'completion.json'),moment_completion=digest(OUT/p/'completion.json'),
                       donor_run=source['run'],moment_run=new['run'],embeddings=new['embeddings'],
                       feature_sha256={a:digest(path) for a,path in files[p].items()})
    sets=[set(map(tuple,v)) for v in processes.values()]
    require(all(sets) and sum(map(len,sets))==len(set.union(*sets)),'Search sessions share a generator process')
    stats=statistics(phases,study.groups(rows))
    for p in PASSES:
        donor.verify_numbers({a:stats['fids'][p][a] for a in ARMS[:2]},{a:sibling['fids'][p][a] for a in ARMS[:2]})
        donor.verify_numbers(stats['fids'][p]['moment'],read(OUT/p/'completion.json')['ordinary']['scores']['moment']['fid'])
    winner=stats['selected']
    path=OUT/'selection.json'
    selected=OUT/'selected_head.safetensors'
    require(not verify or (path.exists() and selected.exists()),'Missing frozen head or selection')
    sha=fd.ls.save_exact(selected,heads[winner])
    require(donor.word_ids(load_file(selected))==spec['words'][winner],'Selected head is different')
    result=dict(**stats,n=len(rows),protocol=digest(OUT/'protocol.json'),physical=spec['physical'][winner],
                selected_head_sha256=sha,processes=processes,sessions=proofs,
                matched_repeats=repeat_evidence(rows,phases,files),groups_sha256=objhash(study.groups(rows).tolist()))
    donor.store_result(path,result)
    return read(path)


def bind_selections(*,verify):
    path=OUT/'both_selections.json'
    sibling=sibling_decision()
    selection=read(OUT/'selection.json')
    if not path.exists():
        require(not verify and not (OUT/'confirm').exists() and not (donor.OUT/'confirm').exists(),
                'Both decisions must be frozen before either holdout starts')
    require(selection['protocol']==digest(OUT/'protocol.json') and selection['selected_head_sha256']==digest(OUT/'selected_head.safetensors')
            and selection['physical']==read(OUT/'protocol.json')['physical'][selection['selected']],'Different selected static head')
    freeze(path,dict(static_study=digest(OUT/'selection.json'),sibling=digest(donor.OUT/'selection.json'),
                     static_winner=selection['selected'],sibling_winner=sibling['selected']))
    return digest(path)


def execute(stage):
    search,confirm,heads,spec=register()
    if stage=='prepare':
        return
    if stage in PASSES:
        require(all((donor.OUT/p/'completion.json').is_file() for p in PASSES),'Wait for both donor prompt realizations')
        require(stage==PASSES[0] or (OUT/PASSES[0]/'completion.json').is_file(),'Complete moment search A first')
        measure(stage,search,heads,spec,replay=(OUT/stage/'completion.json').is_file())
        return
    if stage in ('select','verify'):
        choose(search,heads,spec,verify=stage=='verify')
    gate=bind_selections(verify=stage!='select')
    if stage=='select':
        return
    choice=read(OUT/'selection.json')
    require(donor.word_ids(load_file(OUT/'selected_head.safetensors'))==spec['words'][choice['selected']],'Different frozen head')
    replay=stage=='verify' or (OUT/'confirm/completion.json').is_file()
    if stage=='verify':
        require((OUT/'completion.json').is_file(),'Missing confirmed three-arm experiment')
    bank,report=measure('confirm',confirm,heads,spec,replay=replay,gate=gate)
    require(all(report['process'] not in v for v in choice['processes'].values()),'Held-out images reused a search process')
    stats=statistics({'confirm':bank},study.groups(confirm))
    scores=stats['fids']['confirm']
    donor.verify_numbers(scores,{a:report['ordinary']['scores'][a]['fid'] for a in ARMS})
    contrasts={k.split('/')[1]:v for k,v in stats['contrasts'].items() if k.startswith('confirm/')}
    selected=choice['selected']
    selected_delta=donor.confidence(0.,[0.]*10) if selected=='stock' else contrasts[selected+'_minus_stock']
    sec=report['timing']['seconds']
    result=dict(n=len(confirm),selected=selected,protocol=digest(OUT/'protocol.json'),both_selections_sha256=gate,
                primary='moment_minus_static',secondary='selected_minus_stock',fids=scores,contrasts=contrasts,
                selected_minus_stock=selected_delta,seconds=sec,selected_over_stock=sec[selected]/sec['stock'],
                moment_over_static=sec['moment']/sec['static'],groups_sha256=objhash(study.groups(confirm).tolist()),
                physical=spec['physical'],holdout_completion_sha256=digest(OUT/'confirm/completion.json'),
                latency=report['timing'],process=report['process'],features=report['ordinary']['feature_sha256'])
    donor.store_result(OUT/'confirmation.json',result)
    freeze(OUT/'completion.json',dict(status='measured',n=len(confirm),both_selections=gate,confirmation_sha256=digest(OUT/'confirmation.json'),
                                     new_search_images=2*len(search),reused_search_images=4*len(search),new_confirmation_images=len(ARMS)*len(confirm)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare',*PASSES,'select','confirm','verify'])
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(cli.parse_args().stage)
