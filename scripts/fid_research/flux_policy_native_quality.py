"""Re-render a qualified expected-FID router through its actual native deployment at MJHQ2000."""
import argparse
import fcntl
from importlib.metadata import version
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

import flux_policy_native_clock as timer
import flux_schnell_context_confirm2000 as controls
from flux_prompt_response import response
from verify_deployment_table import gaussian_fid

quality, native, ctx = timer.quality, timer.native, timer.ctx
read, digest, require, seal = timer.read, timer.digest, timer.require, timer.seal
OUT = timer.STUDY/'ordinary_quality2000'
FEATURES = OUT/'features.npz'
EXECUTION = OUT/'execution.json'


def register():
    protocol = OUT/'protocol.json'
    if not protocol.exists():
        require(not timer.RESULT.exists() and not (controls.OUT/'outcome.json').exists(),
                'Register before either prospective policy result')
    files = [Path(__file__),Path(timer.__file__),Path(native.__file__),Path(controls.__file__),
             Path(controls.donor.read_feature.__code__.co_filename),Path(controls.cache_features.__code__.co_filename),
             Path(controls.fid_terms.__code__.co_filename),Path(gaussian_fid.__code__.co_filename),
             controls.PANEL,native.DESIGN,timer.OUT/'protocol.json',timer.STUDY/quality.REG,controls.INTENT]
    seal(protocol,dict(input_sha256={quality.prior.rel(p):digest(p) for p in files},
         n=2000, steps=4,resolution=1024,batch_size=1,source='custom original Nunchaku SVD32, 304 NVFP4 groups',
         gate='Run exactly one new adaptive arm if the frozen RB endpoint-selection FID2000 strictly wins '
              'over custom unit, high and prior T5 and the ordinary timing session has been verified. '
              'Report its speed ratio, without an additional timing threshold for this replication.',
         deployment='Use the same native adaptive gains and actual all-token T5 moment as clocking. '
                    'Every row traverses the full four-step model; compare the observed signed score, route, '
                    'T5 input bytes, runtime and physical PNG against the frozen manifest.',
         primary='New ordinary expected-FID route minus old ordinary projected-T5 route on identical '
                 '2000 MJHQ prompts and real JPEGs. Secondary contrasts: unit, high, official, and the '
                 'archived rowwise selection of the new rule. Ten equal paired delete groups from '
                 'PCG64(20261207); report matched dedicated clocks separately. No new fit or threshold adjustment.'))
    return digest(protocol)


def qualified():
    protocol = register()
    path = timer.OUT/'completion.json'
    require((timer.OUT/'verified.sha256').read_text()==digest(path)+'  '+quality.prior.rel(path)+'\n',
            'Await an independently verified ordinary timing gate')
    result=read(path)
    eligible=timer.gate(False)
    require(result['status']==('measured' if eligible else 'not_advanced') and
            result['gate']==digest(timer.OUT/'gate.json') and result['protocol']==digest(timer.OUT/'protocol.json'),
            'Changed timing decision')
    seal(OUT/'gate.json',dict(eligible=eligible,clock=digest(path),protocol=protocol))
    if not eligible:
        require(not EXECUTION.exists(),'Found native image state after closed gate')
        seal(OUT/'completion.json',dict(protocol=protocol,clock=digest(path),status='not_advanced',
                                       fresh_native_images=0))
    return eligible


def native_inputs():
    params=read(timer.STUDY/'selection.json')
    rule=read(timer.STUDY/quality.REG)
    require(rule['folded']==params['folded'] and rule['checkpoint']==params['checkpoint'],
            'Different native policy parameters')
    rows=read(controls.PANEL)
    frozen=read(timer.STUDY/quality.ROUTES)
    require(frozen['ids']==[r['id'] for r in rows] and frozen['panel']==digest(controls.PANEL) and
            frozen['protocol']==digest(timer.STUDY/quality.REG) and len(set(frozen['ids']))==len(rows)==2000,
            'Unexpected physical population')
    # The old ordinary T5 scorer already verified and stored this all-token text matrix.
    previous=read(controls.OUT/'routes.json')
    p=controls.OUT/'t5_mean.npz'
    require(digest(p)==previous['portable_mean_sha256'] and previous['conditions']==frozen['conditions'],
            'Different text tensor inputs')
    with np.load(p, allow_pickle=False) as z:
        mean=z['mean']
        require(z['ids'].tolist()==frozen['ids'] and ctx.array_hash(mean)==frozen['conditions']['mean_sha256'],
                'Changed numeric conditioning')
    mask,logit=quality.prior.hard(mean,params['folded'])
    cost_model=timer.online_cost_model(params['folded'],'rb')
    costs=response(mean,cost_model)
    require(mask.tolist()==frozen['masks']['rb'] and ctx.array_hash(logit)==frozen['logit_sha256'] and
            np.array_equal(costs<0,mask) and np.allclose(costs,-logit,atol=1e-8,rtol=0),
            'The deployed cost differs from the frozen rule')
    return rows,frozen,mask.tolist(),costs,cost_model


def generation(verify):
    rows,frozen,mask,costs,model=native_inputs()
    seal(EXECUTION,dict(protocol=digest(OUT/'protocol.json'),clock=digest(timer.OUT/'completion.json'),
                        quality=digest(timer.RESULT),routes=digest(timer.STUDY/quality.ROUTES),
                        panel=digest(controls.PANEL),arm='ordinary_expected_fid'))
    run=digest(EXECUTION)
    certified=OUT/'generation.json'
    verify=verify or certified.exists()
    live=None if verify else native.Deployment(read(native.DESIGN),dict(folded=model))
    owner=None if verify else native.session()
    if live is not None:
        live.capture_condition=True
        seal(OUT/'sessions'/(owner+'.json'),dict(session=owner,run=run,runtime=live.runtime()))
    sources=[]
    sessions=set()
    folder=OUT/'ordinary'
    hashes=[]
    paths=[]
    for i,(r,h,c,condition) in enumerate(zip(rows,mask,costs,frozen['conditions']['rows'],strict=True)):
        require(condition['id']==r['id'] and condition['cache_key']==ctx.encoder_cache_key(r),'Misaligned condition')
        receipt,s=native.physical_row(folder,r,h,float(c),condition['t5_bf16_sha256'],run,live,owner)
        sources.append(receipt)
        sessions.add(s)
        hashes.append(read(folder/'rows'/(r['filename']+'.json'))['png_sha256'])
        paths.append(folder/'images/adaptive'/(r['filename']+'.png'))
        if live is not None and (i+1)%100==0:
            print('Live expected-FID policy',i+1,'/',len(rows),flush=True)
    require({r['filename'] for r in rows}=={p.stem for p in (folder/'rows').glob('*.json')}==
            {p.stem for p in (folder/'images/adaptive').glob('*.png')},'Noncanonical images')
    session_files={}
    for s in sorted(sessions):
        require(s==Path(s).name and s not in ('.','..',''),'Invalid native session id')
        source=OUT/'sessions'/(s+'.json')
        rec=read(source)
        require(rec['run']==run and rec['session']==s and rec['runtime']['capability']==[12,0] and
                '5090' in rec['runtime']['gpu'],'Unexpected native generation provenance')
        session_files[s]=digest(source)
    seal(certified,dict(run=run,n=len(rows),high_count=sum(mask),row_hash=native.row_hash(sources),
                        sessions=session_files,png_hash=native.row_hash(hashes)))
    return rows,paths,hashes,np.asarray(mask)


def extract():
    rows,paths,_,_=generation(True)
    policy=read(controls.donor.SHARED/'design.json')['feature_policy']
    require(digest(controls.DEFAULT_ASSETS/'inception-2015-12-05.pt')==policy['extractor_sha256'] and
            all(version(k)==v for k,v in policy['packages'].items()) and
            {k:os.getenv(k) for k in policy['blas_thread_environment']}==policy['blas_thread_environment'],
            'Different feature extraction implementation or threading')
    controls.exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Wrong GPU')
    torch.set_num_threads(4)
    with controls.scoring_precision():
        controls.cache_features(FEATURES,controls.ImageEvaluator(device='cuda',batch_size=8),rows,paths,policy,
                                {'config_sha256':digest(EXECUTION)})
    seal(OUT/'extraction.json',dict(sha256=digest(FEATURES),generation=digest(OUT/'generation.json'),
                                    policy=policy))


def score_contrasts(arms,real):
    n=len(real)
    require(n>=20 and n%10==0 and all(x.shape==real.shape for x in arms.values()),'Different populations')
    groups=np.random.default_rng(20261207).permutation(n).reshape(10,-1)
    def score(keep):
        return {k:controls.fid_terms(x[keep],real[keep])['fid'] for k,x in arms.items()}
    full=score(slice(None))
    for name,x in arms.items():
        require(abs(full[name]-gaussian_fid(x,real))<1e-7,'Independent image FID check failed')
    drops=[score(~np.isin(np.arange(n),omit)) for omit in groups]
    pairs={}
    for key in arms:
        if key!='live':
            delta=full['live']-full[key]
            draws=np.array([x['live']-x[key] for x in drops])
            radius=float(t.ppf(.975,9)*3*draws.std())
            pairs[key]=dict(delta=delta,deleted=draws.tolist(),t95=[delta-radius,delta+radius])
    return dict(scores=full,paired_live_minus=pairs,groups=groups.tolist())


def evaluate():
    rows,_,hashes,mask=generation(True)
    archive=read(OUT/'extraction.json')
    policy=read(controls.donor.SHARED/'design.json')['feature_policy']
    require(archive['generation']==digest(OUT/'generation.json') and archive['policy']==policy,'Unbound extraction')
    physical,meta=controls.donor.read_feature(FEATURES,rows,archive['sha256'],dict(**policy,config_sha256=digest(EXECUTION)))
    require(meta['image_hashes']==hashes,'Live features refer to other PNGs')
    earlier=read(controls.OUT/'outcome.json')
    require((controls.OUT/'verified.sha256').is_file() and earlier['native_run']==digest(controls.NATIVE)
            and earlier['extraction']==digest(controls.OUT/'extraction.json'),
            'The ordinary T5 control must have complete verification')
    _,oldhashes=controls.ordinary(rows,read(controls.OUT/'routes.json'))
    old,meta=controls.donor.read_feature(controls.FEATURES,rows,earlier['sources']['adaptive']['sha256'],
                                        dict(**policy,config_sha256=digest(controls.NATIVE)))
    require(meta['image_hashes']==oldhashes,'Ordinary T5 features refer to other PNGs')
    banks,sources=controls.replay.physical_banks(rows)
    source_hashes=controls.source_control_checks(rows,banks,sources)
    reference=banks.pop('reference')
    offline=np.where(mask[:,None],banks['challenger'],banks['unit'])
    stats=score_contrasts(dict(**banks,live=physical,old_t5=old,offline=offline),reference)
    reproduced=read(timer.RESULT)['statistics']['scores']
    for key,ref_score in [(k,reproduced[k]) for k in banks]+[('old_t5',earlier['statistics']['scores']['adaptive']),
                                                              ('offline',reproduced['rb'])]:
        require(abs(stats['scores'][key]-ref_score)<1e-7,'Original comparator FID changed')
    plan,_,devrows,_,_=timer.register()
    times=timer.check_session(read(timer.OUT/'completion.json'),plan,devrows)
    result=dict(protocol=digest(OUT/'protocol.json'),status='measured',fresh_native_images=len(rows),
                reference_n=len(reference),high_count=int(mask.sum()),statistics=stats,median_seconds=times,
                replay_agreement=controls.replay_agreement(physical,offline,hashes,source_hashes,mask),
                clock=digest(timer.OUT/'completion.json'),sources=sources,extraction=digest(OUT/'extraction.json'),
                generation=digest(OUT/'generation.json'),prior_t5=digest(controls.OUT/'outcome.json'),
                offline=digest(timer.RESULT))
    seal(OUT/'completion.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','gate','generate','extract','score'))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stage=='register':
            register()
        elif qualified() and stage!='gate':
            if stage=='generate':
                generation(False)
            elif stage=='extract':
                extract()
            else:
                evaluate()
