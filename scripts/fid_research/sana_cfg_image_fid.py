"""Select SANA CFG schedules by replicated image FID and measure their quantization-specific interaction."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import inspect
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
import torch

from blackwell_quant.runtime import load_pipeline, model_path, pipeline_class
from compare_flux_supervisors import read_feature
import sana_cfg_distribution as velocity
import sana_cfg_image_panels as panels
import sana_public_velocity_fid as donor

ROOT,OUT,stock,study=donor.ROOT,panels.OUT,donor.stock,donor.study
read,digest,freeze,require,objhash=donor.read,donor.digest,donor.freeze,donor.require,donor.objhash
STOCK,MSE,FD='stock','mse_step','fd_step'
CANDIDATES=(STOCK,MSE,FD)
PASSES=donor.PASSES
CONFIRM=('native_stock','native_selected','bf16_stock','bf16_selected')
DONOR='a31b91a6044605e92a465a269fad52d8fe562f2018a6c99ad5730d2d3fddd8c5'
FIT='550b1abf3eb8fac168354f53a568924b300d23af3c41e18828cdc79a71b51810'


def register():
    if not (OUT/'protocol.json').exists():
        require(not any((OUT/k).exists() for k in [*PASSES,'selection.json','confirm'])
                and not any((donor.OUT/k/'completion.json').exists() for k in PASSES),
                'Register before any candidate or donor search result')
    src=read(donor.OUT/'protocol.json')
    fits=read(velocity.OUT/'fit.json')
    cohort,rows,panel=panels.prepare()
    search=src['panel_audit']['panels']['search']
    require(digest(donor.OUT/'protocol.json')==DONOR and digest(velocity.OUT/'fit.json')==FIT
            and fits['design']==velocity.DESIGN and fits['pipeline']==velocity.PIPELINE==digest(Path(inspect.getfile(pipeline_class('sana'))))
            and src['release']==stock.release_identity() and src['wheel']==donor.fit.cap.repeat.wheel()
            and all(digest(ROOT/p)==v for p,v in src['source_sha256'].items()) and src['scorer']==study.policy()
            and src['settings']==dict(steps=20,resolution=1024,guidance=4.5,batch_size=1)
            and src['tf32']==dict(matmul=False,cudnn=True) and search['ordered_rows_sha256']==objhash(cohort)
            and search['references_sha256']==objhash([digest(Path(r['reference_image'])) for r in cohort]),
            'Changed source fit, wheel, native checkpoint, split or scorer')
    schedules={a:fits['schedules'][a] for a in CANDIDATES}
    require(schedules[STOCK]==[4.5]*20 and all(len(v)==20 and all(2.25<=c<=6.75 for c in v) for v in schedules.values())
            and len({tuple(v) for v in schedules.values()})==3,'Unexpected or aliased physical guidance schedules')
    folder=model_path('sana')
    assets={str(p.relative_to(ROOT)):digest(p) for p in [folder/'transformer/config.json',
           folder/'transformer/diffusion_pytorch_model.bf16.safetensors',folder/'vae/config.json',
           folder/'vae/diffusion_pytorch_model.bf16.safetensors',folder/'scheduler/scheduler_config.json',folder/'model_index.json']}
    reference=read(stock.OUT/'weights.json')['local_reference']
    require(assets[str((folder/'transformer/diffusion_pytorch_model.bf16.safetensors').relative_to(ROOT))]==reference['weights_sha256']
            and assets[str((folder/'transformer/config.json').relative_to(ROOT))]==reference['config_sha256'],
            'Different full BF16 transformer')
    order={p:donor.orders(cohort,list(CANDIDATES[1:]),'masked-kv/'+p) for p in PASSES}
    changed=sum(order[PASSES[0]][k]!=v for k,v in order[PASSES[1]].items())
    require(changed>0,'Identical two-session generation order')
    settings=dict(schedules=schedules,fit_sha256=FIT,donor_protocol=DONOR,donor_stock_physical=src['physical']['stock'],
        stock_head_words=src['weights']['stock'],stock_transformer=src['release'],bf16_transformer=reference,
        bf16_and_shared_assets=assets,wheel=src['wheel'],scorer=src['scorer'],pipeline_sha256=velocity.PIPELINE,
        native_projections=160,total_projections=200,settings=src['settings'],tf32=src['tf32'],
        search=search,confirm=panel,order_hashes={p:objhash(v) for p,v in order.items()},changed_search_orders=changed,
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(panels.__file__),Path(velocity.__file__),
            Path(study.generate_one.__code__.co_filename),Path(read_feature.__code__.co_filename),
            Path(donor.orders.__code__.co_filename),Path(panels.training_sources.__code__.co_filename)]},
        selection='For each schedule take the mean of two separately scored ordinary CleanFID400 draws on the same prompts, seeds and images. Freeze the global minimum with ties stock, MSE, FD and the nonstock minimum with ties MSE, FD.',
        sources='Unmodified original-wheel stock is inherited from donor A/B. MSE and FD are generated together in each of two independent new processes. The historical stock had a passive head-call observer and constant Python 4.5; comparisons to historical stock also reflect session and observer differences. Compare MSE to FD within each fresh process.',
        confirmation='Generate four arms regardless of the winner: original-wheel native or full BF16, each at constant 4.5 and the one frozen nonstock schedule. Same new 400 prompts, seeds, conditioning, VAE, scheduler and scalar-multiplication dispatch within one ordinary balanced experiment.',
        primary='(FID(native selected) - FID(native stock)) - (FID(BF16 selected) - FID(BF16 stock)); negative values denote greater improvement on native. Report both within-model contrasts, native minus BF16 per schedule and all four absolute scores.',
        uncertainty='Omit one common category-balanced group from real and all generated banks. With 10 groups, SE=3*population-SD of omitted estimates and approximate t(9) intervals, centered on the full estimate. The two search realizations reuse prompts; do not pool them.',
        timing='Three interleaved warmups and ten synchronized ordinary calls per arm in a dedicated block with both backends resident. Include scalar dispatch, cached text, generator, denoising, VAE and PIL. Quality-only hooks and PNG/receipt output outside clock. No promotion or common final allocation.')
    freeze(OUT/'protocol.json',settings)
    return cohort,rows,settings


class GuidedScale:
    """The unmodified SanaPipeline multiplies its FP32 difference by this scalar once per iteration."""
    def __init__(self,values):
        require(len(values)==20 and all(np.isfinite(v) and v>1 for v in values),'Expected 20 CFG-enabled scales')
        self.values=values
        self.index=0

    def __gt__(self,threshold):
        require(threshold==1.,'Unexpected pipeline CFG predicate')
        return True

    def __mul__(self,difference):
        require(self.index<len(self.values) and difference.dtype==torch.float32 and difference.ndim==4 and difference.shape[0]==1,
                'Extra CFG multiply or different branch/precision')
        value=self.values[self.index]
        self.index+=1
        return value*difference


class Deployment:
    def __init__(self,spec,roles,pipes=None):
        backends={b for b,_ in roles.values()}
        self.pipes=pipes if pipes is not None else {b:(stock.load_public() if b=='native' else load_pipeline('sana')) for b in sorted(backends)}
        self.roles,self.schedules=roles,spec['schedules']
        require(set(self.pipes)==backends,'Wrong resident pipelines')
        if pipes is None:
            for b,pipe in self.pipes.items():
                require(type(pipe) is pipeline_class('sana') and type(pipe.scheduler).__name__=='DPMSolverMultistepScheduler'
                        and pipe.transformer.dtype==pipe.vae.dtype==torch.bfloat16
                        and pipe.transformer.config.num_layers==20 and pipe.transformer.config.in_channels==pipe.transformer.config.out_channels==32
                        and donor.word_ids(pipe.transformer.proj_out.state_dict())==spec['stock_head_words']
                        and (b!='bf16' or type(pipe.transformer).__name__=='SanaTransformer2DModel'),
                        'Different BF16 head, scheduler, transformer or branch configuration')
                pipe.transformer.eval().requires_grad_(False)
                pipe.vae.eval().requires_grad_(False)
        self.active=None
        self.scale=None

    def activate(self,key):
        backend,schedule=self.roles[key]
        self.pipe=self.pipes[backend]
        self.values=self.schedules[schedule]
        self.active=key

    def __call__(self,**kwargs):
        require(kwargs['guidance_scale']==4.5 and kwargs['num_inference_steps']==20 and kwargs['use_resolution_binning'] is False,
                'Unexpected original generation settings')
        self.scale=GuidedScale(self.values)
        return self.pipe(**(kwargs|dict(guidance_scale=self.scale)))

    def image(self,key,row):
        require(self.active==key,'Wrong active SANA schedule')
        im=study.generate_one(self,'sana',row,1024,20)
        require(self.scale.index==20,'Missing original solver CFG multiplies')
        return im


@contextmanager
def quality(deploy,folder,run):
    """Only the quality block observes denoiser calls and writes decoded pixel evidence."""
    observed=[]
    def before(backend):
        def count(_module,args):
            require(args[0].shape==(2,32,32,32) and args[0].dtype==torch.bfloat16,'Changed two-branch denoiser input')
            observed.append(backend)
        return count
    handles=[p.transformer.register_forward_pre_hook(before(b)) for b,p in deploy.pipes.items()]
    location=folder/'sessions'/uuid4().hex
    freeze(location/'session.json',dict(run=run,process=donor.process_id()))
    class Observer:
        activate=deploy.activate
        def image(self,arm,row):
            observed.clear()
            im=deploy.image(arm,row)
            backend,schedule=deploy.roles[arm]
            require(observed==[backend]*20,'Extra, missing or wrong denoiser calls')
            freeze(location/arm/(row['filename']+'.json'),dict(run=run,id=row['id'],seed=row['seed'],arm=arm,
                   backend=backend,calls=len(observed),schedule=schedule,applied=deploy.values[:deploy.scale.index],
                   rgb_sha256=sha256(im.tobytes()).hexdigest()))
            return im
    try:
        yield Observer()
    finally:
        for handle in handles:
            handle.remove()


def audit_calls(folder,rows,roles,run,schedules):
    observed=defaultdict(set)
    sessions={}
    hashes={}
    allowed={r['filename']:r for r in rows}
    for path in sorted((folder/'sessions').glob('*/session.json')):
        meta=read(path)
        require(meta['run']==run,'Wrong rendering session')
        sessions[path.parent.name]=meta['process']
        hashes[str(path.relative_to(folder))]=digest(path)
        for p in sorted(path.parent.glob('*/*.json')):
            a=p.parent.name
            r=allowed[p.stem]
            b,k=roles[a]
            item=read(p)
            require(item==dict(run=run,id=r['id'],seed=r['seed'],arm=a,backend=b,calls=20,schedule=k,
                               applied=schedules[k],rgb_sha256=item['rgb_sha256']),'Wrong schedule or prompt receipt')
            observed[(a,p.stem,item['rgb_sha256'])].add(path.parent.name)
            hashes[str(p.relative_to(folder))]=digest(p)
    for r in rows:
        common=set(sessions)
        for a in roles:
            with Image.open(folder/'images'/a/(r['filename']+'.png')) as im:
                require(im.size==(1024,1024) and im.mode=='RGB','Wrong SANA PNG')
                common &= observed[(a,r['filename'],sha256(im.tobytes()).hexdigest())]
        require(common,'Output arms for a prompt do not have matching live session receipts')
    return dict(processes=sorted(map(list,{tuple(v) for v in sessions.values()})),n=len(rows)*len(roles),
                sessions=len(sessions),observations_sha256=objhash(hashes))


def roles_for(stage,candidate=None):
    if stage in PASSES:
        return {a:('native',a) for a in CANDIDATES[1:]}
    require(stage=='confirm' and candidate in CANDIDATES[1:],'Missing frozen nonstock schedule')
    return {a:(a.split('_')[0],STOCK if a.endswith('_stock') else candidate) for a in CONFIRM}


def measure(stage,rows,spec,roles,*,replay,selection=None):
    folder=OUT/stage
    complete=folder/'completion.json'
    require(not replay or complete.is_file(),'Missing complete ordinary session')
    if not replay:
        donor.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Require one SM120 RTX 5090')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
    embedding=donor.panels.embeddings(rows,encode=not replay)
    cohort=spec['search' if stage in PASSES else 'confirm']
    arms=list(roles)
    require(cohort['ordered_rows_sha256']==objhash(rows) and cohort['groups_sha256']==objhash(study.groups(rows).tolist())
            and len(rows)==400,'Changed matched image population')
    if stage in PASSES:
        for p in PASSES:
            require((donor.OUT/p/'completion.json').exists() and read(donor.OUT/p/'execution.json')['embeddings_sha256']==embedding,
                    'Wait for both matched stock donors')
    ex=folder/'execution.json'
    order=objhash(donor.orders(rows,arms,'masked-kv/'+stage))
    require(stage not in PASSES or order==spec['order_hashes'][stage],'Different search order')
    require(not replay or ex.is_file(),'Missing static stage execution')
    freeze(ex,dict(protocol=digest(OUT/'protocol.json'),stage=stage,roles={k:list(v) for k,v in roles.items()},arms=arms,
                   embeddings=embedding,selection=selection,ordered_rows=cohort['ordered_rows_sha256'],
                   real_images=cohort['references_sha256'],order_sha256=order,scorer=spec['scorer']))
    run=digest(ex)
    deploy=None if replay else Deployment(spec,roles)
    if replay:
        banks,receipt=study.measure(folder,rows,arms,run,spec['scorer'])
    else:
        with quality(deploy,folder,run) as traced:
            banks,receipt=study.measure(folder,rows,arms,run,spec['scorer'],traced)
    require(receipt['order_sha256']==order,'Different ordinary balanced order')
    calls=audit_calls(folder,rows,roles,run,spec['schedules'])
    timing=None
    if stage=='confirm':
        require(not replay or (folder/'latency.json').is_file(),'Missing dedicated four-arm clock')
        seconds=study.benchmark(folder,deploy,rows,arms,run)
        timing=dict(median_seconds=seconds,latency_sha256=digest(folder/'latency.json'))
    donor.store_result(complete,dict(run=run,ordinary=receipt,calls=calls,timing=timing,embeddings=embedding))
    return banks,read(complete)


def stock_bank(phase,rows,spec):
    """Authenticate only the stock and reference banks; other donor-arm PNGs and features are unnecessary."""
    folder=donor.OUT/phase
    complete=folder/'completion.json'
    require(complete.is_file(),'Missing original-wheel stock search session')
    ex=read(folder/'execution.json')
    result=read(complete)
    old=read(donor.OUT/'protocol.json')
    arms=list(donor.ARMS)
    order=donor.orders(rows,arms,'masked-kv/'+phase)
    run=digest(folder/'execution.json')
    receipt=result['ordinary']
    require(digest(donor.OUT/'protocol.json')==spec['donor_protocol']==ex['protocol_sha256']
            and ex['stage']==phase and ex['selection'] is None and ex['arms']==arms and ex['physical']==old['physical']
            and ex['cohort']==spec['search'] and ex['scorer']==spec['scorer'] and ex['physical']['stock']==spec['donor_stock_physical']
            and ex['order_sha256']==receipt['order_sha256']==old['search_orders'][phase]==objhash(order)
            and result['run']==receipt['run']==run and receipt['n']==len(rows)==400
            and result['resident_after_restore']==old['weights'] and old['weights']['stock']==spec['stock_head_words']
            and result['calls']['observed_schedule']['stock']==['stock']*20 and result['timing'] is None,
            'Unmatched original stock pipeline, weights, search cohort or execution')
    sessions={}
    live=defaultdict(set)
    row_map={r['filename']:r for r in rows}
    for path in sorted((folder/'sessions').glob('*/session.json')):
        session=read(path)
        require(session['run']==run and session['resident']==old['weights'],'Different stock session')
        sessions[path.parent.name]=session['process']
        for p in (path.parent/'stock').glob('*.json'):
            r=row_map[p.stem]
            call=read(p)
            require(call==dict(run=run,arm='stock',id=r['id'],seed=r['seed'],heads=['stock']*20,rgb_sha256=call['rgb_sha256']),
                    'Unexpected donor stock schedule')
            live[p.stem].add(call['rgb_sha256'])
    processes=sorted(map(list,{tuple(p) for p in sessions.values()}))
    require(processes==result['calls']['processes'],'Mismatched original rendering processes')
    images,receipts=[],[]
    for row in rows:
        name=row['filename']
        path=folder/'rows'/(name+'.json')
        trace=read(path)
        png=folder/'images/stock'/(name+'.png')
        sha=digest(png)
        require(trace['run']==run and trace['id']==row['id'] and trace['seed']==row['seed'] and trace['order']==order[row['id']]
                and trace['images']['stock']==sha,'Wrong ordinary stock row, seed, order or image')
        with Image.open(png) as im:
            require(im.mode=='RGB' and im.size==(1024,1024) and sha256(im.tobytes()).hexdigest() in live[name],
                    'Donor PNG does not match actual stock-head call evidence')
        images.append(sha)
        receipts.append(digest(path))
    require(receipt['ordered_receipts_sha256']==objhash(receipts),'Changed original ordinary receipts')
    banks={}
    for key in ('stock','reference'):
        path=folder/'features'/(key+'.npz')
        mat,meta=read_feature(path,rows,receipt['feature_sha256'][key],dict(spec['scorer'],run=run,source=key,
                              ordered_receipts_sha256=receipt['ordered_receipts_sha256']))
        require(mat.dtype==np.float32 and (meta['image_hashes']==images if key=='stock' else
                objhash(meta['image_hashes'])==spec['search']['references_sha256']),'Different stock/reference pixels')
        banks[key]=mat
    value=study.fid_terms(banks['stock'],banks['reference'])['fid']
    donor.verify_numbers(value,receipt['scores']['stock']['fid'])
    return banks,dict(run=run,completion=digest(complete),embeddings=ex['embeddings_sha256'],fid=value,
                      processes=processes,feature_sha256={k:receipt['feature_sha256'][k] for k in banks})


def sample_scores(banks,labels,arms):
    require(set(banks)=={'reference',*arms} and set(labels.tolist())==set(range(10)) and len(set(np.bincount(labels)))==1
            and all(x.shape==banks['reference'].shape and len(x)==len(labels) for x in banks.values()),'Invalid matched delete groups')
    table=[]
    for cut in [None,*range(10)]:
        keep=slice(None) if cut is None else labels!=cut
        table.append({a:study.fid_terms(banks[a][keep],banks['reference'][keep])['fid'] for a in arms})
    require(all(np.isfinite(list(s.values())).all() for s in table),'Nonfinite FID')
    return table


def contrast(table,weights):
    values=[sum(s[a]*w for a,w in weights.items()) for s in table]
    return donor.confidence(values[0],values[1:])


def search_stats(phases,labels):
    require(set(phases)==set(PASSES) and np.array_equal(phases[PASSES[0]]['reference'],phases[PASSES[1]]['reference']),
            'Different real matrices or missing search realization')
    scores={p:sample_scores(phases[p],labels,CANDIDATES) for p in PASSES}
    average=[{a:(first[a]+second[a])/2 for a in CANDIDATES} for first,second in zip(*scores.values(),strict=True)]
    scores['mean']=average
    differences={p:{a+'_minus_'+b:contrast(table,{a:1,b:-1}) for a,b in [(MSE,STOCK),(FD,STOCK),(FD,MSE)]}
                 for p,table in scores.items()}
    return dict(winner=min(CANDIDATES,key=average[0].__getitem__),nonstock=min(CANDIDATES[1:],key=average[0].__getitem__),
                fids={p:t[0] for p,t in scores.items()},contrasts=differences)


def choose(rows,spec,*,verify):
    phases,proofs,sets={},{},[]
    for p in PASSES:
        stock_banks,old=stock_bank(p,rows,spec)
        fresh,new=measure(p,rows,spec,roles_for(p),replay=True)
        require(np.array_equal(fresh['reference'],stock_banks['reference']) and old['embeddings']==new['embeddings'],
                'Schedules and stock differ in conditioning or real features')
        phases[p]=dict(fresh,stock=stock_banks['stock'])
        sets.extend([set(map(tuple,old['processes'])),set(map(tuple,new['calls']['processes']))])
        proofs[p]=dict(donor=old,fresh=digest(OUT/p/'completion.json'),fresh_run=new['run'],fresh_processes=new['calls']['processes'],
                       features=new['ordinary']['feature_sha256'])
    require(all(sets) and sum(map(len,sets))==len(set.union(*sets)),'Separate search realizations used the same process')
    stats=search_stats(phases,study.groups(rows))
    for p in PASSES:
        source=read(OUT/p/'completion.json')['ordinary']['scores']
        donor.verify_numbers(stats['fids'][p],{a:source[a]['fid'] if a!=STOCK else proofs[p]['donor']['fid'] for a in CANDIDATES})
    selection=OUT/'selection.json'
    require(not verify or selection.exists(),'Missing frozen FID selection')
    require(selection.exists() or not (OUT/'confirm').exists(),'Holdout generation started before decision')
    donor.store_result(selection,dict(**stats,protocol=digest(OUT/'protocol.json'),source_fit=FIT,sessions=proofs,
                        winner_schedule=spec['schedules'][stats['winner']],nonstock_schedule=spec['schedules'][stats['nonstock']],
                        prompt_count=len(rows),new_images=4*len(rows),inherited_images=2*len(rows),
                        groups_sha256=spec['search']['groups_sha256']))
    return read(selection)


def confirm_stats(bank,labels):
    table=sample_scores(bank,labels,CONFIRM)
    comparisons=dict(native_selected_minus_stock=dict(native_selected=1,native_stock=-1),
                     bf16_selected_minus_stock=dict(bf16_selected=1,bf16_stock=-1),
                     native_minus_bf16_stock=dict(native_stock=1,bf16_stock=-1),
                     native_minus_bf16_selected=dict(native_selected=1,bf16_selected=-1),
                     quantization_interaction=dict(native_selected=1,native_stock=-1,bf16_selected=-1,bf16_stock=1))
    pairs={k:contrast(table,w) for k,w in comparisons.items()}
    return dict(fids=table[0],deleted_scores=table[1:],fid_sensitivity={a:contrast(table,{a:1}) for a in CONFIRM},
                contrasts=pairs,primary='quantization_interaction')


def execute(stage):
    search,confirm,spec=register()
    if stage=='prepare':
        return
    if stage in PASSES:
        require(all((donor.OUT/p/'completion.json').exists() for p in PASSES),'Wait for both original stock donors')
        require(stage==PASSES[0] or (OUT/PASSES[0]/'completion.json').exists(),'Complete first fresh search session')
        measure(stage,search,spec,roles_for(stage),replay=(OUT/stage/'completion.json').exists())
        return
    if stage in ('select','verify'):
        choose(search,spec,verify=stage=='verify')
    if stage=='select':
        return
    path=OUT/'selection.json'
    require(path.exists(),'Holdout requires both frozen decisions')
    choice=read(path)
    for phase in PASSES:
        measured=read(OUT/phase/'completion.json')['ordinary']['scores']
        original=read(donor.OUT/phase/'completion.json')['ordinary']['scores'][STOCK]['fid']
        donor.verify_numbers(choice['fids'][phase],{k:original if k==STOCK else measured[k]['fid'] for k in CANDIDATES})
    scores={k:sum(choice['fids'][p][k] for p in PASSES)/2 for k in CANDIDATES}
    donor.verify_numbers(choice['fids']['mean'],scores)
    a=choice['nonstock']
    require(choice['protocol']==digest(OUT/'protocol.json') and choice['winner']==min(CANDIDATES,key=scores.__getitem__)
            and a==min(CANDIDATES[1:],key=scores.__getitem__) and choice['nonstock_schedule']==spec['schedules'][a]
            and choice['winner_schedule']==spec['schedules'][choice['winner']]
            and all(choice['sessions'][p]['fresh']==digest(OUT/p/'completion.json') and
                    choice['sessions'][p]['donor']['completion']==digest(donor.OUT/p/'completion.json') for p in PASSES),
            'Unmatched frozen image-FID choices or search evidence')
    require(stage!='verify' or (OUT/'completion.json').is_file(),'Missing completed SANA difference-in-differences study')
    roles=roles_for('confirm',a)
    bank,report=measure('confirm',confirm,spec,roles,replay=stage=='verify' or (OUT/'confirm/completion.json').is_file(),selection=digest(path))
    earlier={tuple(pid) for rec in choice['sessions'].values() for pid in rec['fresh_processes']+rec['donor']['processes']}
    require(not earlier.intersection(map(tuple,report['calls']['processes'])),'Holdout and search used the same generator process')
    outcome=confirm_stats(bank,study.groups(confirm))
    donor.verify_numbers(outcome['fids'],{k:v['fid'] for k,v in report['ordinary']['scores'].items()})
    seconds=report['timing']['median_seconds']
    outcome.update(n=len(confirm),protocol=digest(OUT/'protocol.json'),selection=digest(path),global_winner=choice['winner'],
                   confirmed_nonstock=a,roles={k:list(v) for k,v in roles.items()},timing=report['timing'],
                   native_speedup={s:seconds['bf16_'+s]/seconds['native_'+s] for s in ('stock','selected')},
                   groups_sha256=spec['confirm']['groups_sha256'],confirm_completion=digest(OUT/'confirm/completion.json'),
                   embeddings=report['embeddings'],features=report['ordinary']['feature_sha256'],observed_calls=report['calls'])
    donor.store_result(OUT/'confirmation.json',outcome)
    freeze(OUT/'completion.json',dict(status='measured',n=len(confirm),winner=choice['winner'],nonstock=a,selection=digest(path),
          confirmation_sha256=digest(OUT/'confirmation.json'),latency_sha256=report['timing']['latency_sha256'],
          new_search_images=4*len(search),inherited_search_images=2*len(search),new_confirmation_images=4*len(confirm)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare',*PASSES,'select','confirm','verify'])
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(cli.parse_args().stage)
