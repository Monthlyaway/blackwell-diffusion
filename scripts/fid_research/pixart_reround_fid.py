"""Optimize a three-point PixArt terminal NVFP4 intervention by measured matched clean FID100."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import t
import torch

import pixart_fid_reround_diagnostic as diagnostic
import pixart_scale_fit as prior
import pixart_terminal_scale as scale
from audit_next_round_data import lexical
from blackwell_quant.evaluation import DEFAULT_ASSETS
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, save_tensors
from pixart_terminal_packed import check_scoring_repeat, decoded_rgb_uint8, layer_for
from search_fid_features import fid_terms
from search_gains import record
from single_image_io import atomic_save_png

read, require, sha = diagnostic.read,diagnostic.require,diagnostic.sha_tensor
ROOT, OUT = diagnostic.ROOT,diagnostic.FIT.parent/'reround_fid_v1'
ORDER = ('baseline','fixed','joint')
FRACTION = .01
DIRECTION = ('selected_minus_baseline','joint_minus_fixed','joint_minus_baseline','fixed_minus_baseline')


def candidates():
    archive = read(diagnostic.OUT/'diagnostic.json')
    for path,h in archive['source_sha256'].items():
        require(digest(ROOT/path)==h,'Changed rerounding diagnostic source')
    model,_,proof = diagnostic.get_model()
    state,s0,outer,original,stored,before,target,_,_ = model
    require(proof==archive['reconstruction'],'Changed teacher, physical low-rank transform or native codebook')
    g,history,rows,receipts = diagnostic.gradient_bank(s0)
    require(receipts==archive['gradient_sha256_in_order'] and [r['id'] for r in rows]==archive['fit_prompt_order']
            and digest(prior.OUT/'selection.json')==archive['fit_selection_sha256'], 'Changed original FID100 scale decisions')
    s1 = scale.step_scales(s0,g.double().sum(0).reshape_as(s0),FRACTION)
    mask = s1.float()!=s0.float()
    physical = {'baseline':(original['qweight'],s0),'fixed':(original['qweight'],s1)}
    symbols = stored.clone()
    symbols[mask] = diagnostic.bits(diagnostic.encoded(target,s1,outer))[mask]
    residual = torch.tensor(scale.E2M1)[symbols.long()]*(s1.float()*outer)[...,None]
    packed = diagnostic.packed_state(state,residual,s1)
    physical['joint'] = packed['qweight'],s1
    recovered = diagnostic.bits(diagnostic.layout(scale.unpack_weight(packed['qweight'])))
    base = diagnostic.bits(before)
    row = next(t for t in archive['trials'] if t['fraction']==FRACTION)
    require(int(mask.sum())==row['groups_changed']==3317 and (recovered[~mask]==base[~mask]).all()
            and int((recovered!=base).sum())==row['arms']['joint']['changed_physical_codes']==7462
            and torch.equal(recovered,torch.where(symbols==8,0,symbols))
            and torch.equal(scale.pack_scales(s1).view(torch.uint8),packed['wscales'].view(torch.uint8))
            and torch.equal(stored[~mask],symbols[~mask]), 'Joint checkpoint does not reproduce the 1% intervention')
    h={a:dict(qweight=sha(q),wscales=sha(scale.pack_scales(s)),logical_microscale=sha(s)) for a,(q,s) in physical.items()}
    require(h['baseline']['qweight']==proof['native_hashes']['qweight'] and h['baseline']['wscales']==proof['native_hashes']['wscales']
            and all(h[a]['qweight']==row['arms'][a]['physical_qweight_sha256'] and h[a]['wscales']==row['arms'][a]['physical_wscales_sha256']
                    for a in ('fixed','joint')) and h['fixed']['wscales']==h['joint']['wscales'] and h['fixed']['qweight']!=h['joint']['qweight'],
            'Diagnostic and evaluation candidate bytes differ')
    return physical,h,history


def balanced_groups(rows,count):
    require(len({r['id'] for r in rows})==len(rows) and len(rows)%count==0,'Invalid paired rows')
    groups=np.empty(len(rows),dtype=np.int64)
    for cat in sorted({r['category'] for r in rows}):
        ix=sorted((i for i,r in enumerate(rows) if r['category']==cat),key=lambda i:objhash(['pixart-small-joint-v1',rows[i]['id']]))
        require(len(ix)%count==0,'Category cannot be balanced across omissions')
        groups[ix]=np.arange(len(ix))%count
    require(len(set(groups.tolist()))==count,'Missing omission group')
    return groups


def sources(rows,h,fit):
    directory=prior.PREFIXES/'capture'
    run=digest(prior.PREFIXES/'design.json')
    fixed_run=digest(prior.OUT/'design.json')
    spec={}
    for row in rows:
        filename=row['filename']
        require(Path(filename).name==filename,'Expected a basename')
        cap=directory/(filename+'.pt')
        base=cap.with_suffix('.baseline.pt')
        png=cap.with_suffix('.png')
        c=diagnostic.load(cap)
        checksum=digest(cap)
        b=checked_checkpoint(base,dict(id=row['id'],run=run,capture_sha256=checksum))
        p=c['packed']
        require(c['run']==run and c['id']==row['id'] and c['png_sha256']==digest(png) and c['step_index']==19
                and (p['rank'],p['physical_in'],p['physical_out'],p['precision'],p['unpadded_rows'])==(32,4608,1152,'nvfp4',8192)
                and b['clean_features_checked_against_PNG'] and b['exact_pipeline_PIL'] and b['feature'].dtype==torch.float32
                and b['feature'].numel()==2048 and torch.isfinite(b['feature']).all(),'Invalid archived prefix or native baseline')
        item=dict(capture_sha256=checksum,original_png_sha256=c['png_sha256'],original_feature_sha256=digest(base))
        if fit:
            s=h['fixed']['logical_microscale']
            file=prior.OUT/'features'/s/cap.name
            old=checked_checkpoint(file,dict(id=row['id'],run=fixed_run,capture_sha256=checksum,weight=s))
            require(old['feature'].shape==(2048,) and old['feature'].dtype==torch.float32 and torch.isfinite(old['feature']).all(),
                    'Wrong archived fixed-code clean feature')
            item['fixed_feature_sha256']=digest(file)
        spec[row['id']]=item
    return spec


def archive_features(row,src,h,fit):
    cap=prior.PREFIXES/'capture'/(row['filename']+'.pt')
    require(digest(cap.with_suffix('.baseline.pt'))==src['original_feature_sha256']
            and digest(cap.with_suffix('.png'))==src['original_png_sha256'],'Original PNG or baseline feature receipt changed')
    result=dict(baseline=load_tensors(cap.with_suffix('.baseline.pt'))['feature'].numpy().reshape(2048))
    if fit:
        f=prior.OUT/'features'/h['fixed']['logical_microscale']/cap.name
        require(digest(f)==src['fixed_feature_sha256'],'Frozen fixed FID100 feature changed')
        result['fixed']=load_tensors(f)['feature'].numpy().reshape(2048)
    return result


def prepare():
    physical,identities,history=candidates()
    rows,fit,dev,real=prior.prepare()
    stages={'fit100':([rows[i] for i in fit],real[fit]),'development160':([rows[i] for i in dev],real[dev])}
    old=read(prior.OUT/'design.json')['design']
    parent=read(prior.PREFIXES/'design.json')['design']
    joined=[rows[i] for i in [*fit,*dev]]
    require(len(fit)==100 and len(dev)==160 and len({r['id'] for r in joined})==len({lexical(r['prompt']) for r in joined})==260
            and [rows[i]['id'] for i in fit]==old['fit_ids'] and [rows[i]['id'] for i in dev]==old['rerank_ids']
            and sha(torch.from_numpy(real[fit]))==old['fit_real_sha256'] and sha(torch.from_numpy(real[dev]))==old['rerank_real_sha256']
            and sorted(Counter(rows[i]['category'] for i in dev).values())==[16]*10,'Invalid development split or matched real bank')
    source={stage:sources(r,identities,stage=='fit100') for stage,(r,_) in stages.items()}
    assets=ROOT/'artifacts/models/pixart'
    require(all(digest(assets/k)==v for k,v in parent['deployed_model_files'].items()) and all(digest(Path(prior.__file__).with_name(k))==v
            for k,v in old['sources'].items()),'Old replay implementation or model changed')
    fit_rows,fit_real=stages['fit100']
    archived=[archive_features(r,source['fit100'][r['id']],identities,True) for r in fit_rows]
    for arm,i in [('baseline',0),('fixed',1)]:
        value=fid_terms(np.stack([b[arm] for b in archived]),fit_real)['fid']
        require(abs(value-history['training'][i]['fid'])<1e-7,'Archived FID100 features do not reproduce the exact historical score')
    paths=[Path(__file__),Path(scale.__file__),Path(diagnostic.__file__),Path(prior.__file__),
           Path(__file__).with_name('pixart_terminal_packed.py'),Path(__file__).with_name('pixart_terminal_gradient.py'),
           Path(__file__).with_name('pixart_last_step_paired2000.py'),ROOT/'scripts/search_fid_features.py',
           ROOT/'src/blackwell_quant/evaluation.py',ROOT/'scripts/single_image_io.py']
    spec=dict(order=list(ORDER),fixed_fraction=FRACTION,changed_scale_groups=3317,changed_joint_codes=7462,physical=identities,
              predecessor_sha256={str(f.relative_to(ROOT)):digest(f) for f in [diagnostic.OUT/'diagnostic.json',
                  diagnostic.ARCHIVE,diagnostic.STATEFILE,prior.OUT/'fit_manifest.json',prior.OUT/'selection.json',prior.OUT/'design.json',
                  prior.PREFIXES/'rerank_manifest.json',prior.PREFIXES/'design.json']},
              source_sha256={str(f.resolve().relative_to(ROOT)):digest(f) for f in paths},
              packages={k:version(k) for k in ('torch','nunchaku','triton','diffusers','clean-fid','pillow','numpy','scipy')},
              archive_stage_sha256={name:objhash(s) for name,s in source.items()},
              ordered_rows={stage:objhash(r) for stage,(r,_) in stages.items()},ordered_real_features={stage:sha(torch.from_numpy(x)) for stage,(_,x) in stages.items()},
              groups_sha256=objhash(balanced_groups(stages['development160'][0],8).tolist()),native_model=parent['deployed_model_files'],
              deployment=parent['settings'],clean_extractor=digest(DEFAULT_ASSETS/'inception-2015-12-05.pt'),
              scoring='CUDA Clean-FID 2048 features on RGB PNG with batch one and both TF32 flags disabled during scoring. Same archived step-20 inputs, ordinary rank32 FF and terminal suffix.',
              baseline='For every row replay the original weights, enforce FF/latent/decoded identities and exact RGB against the original pipeline PNG, check replayed feature against the original audited clean feature, and score that original feature.',
              fixed='Use the authenticated historical 1% fixed-code features on all fit100 rows after reproducing their original FID100. On development160 render fixed from the same original inputs as joint.',
              fresh='Render joint on all 260 rows. Save new PNGs and feature plus per-row input, physical and image receipts. No complete new trajectories.',
              selection='Argmin of the three measured fit100 FIDs, with exact ties in baseline, fixed, joint order. Freeze before reading development FIDs.',
              analysis='Measure all three development160 FIDs. Primary joint-minus-fixed at matched groups/scales, and frozen selected-minus-baseline. Eight common balanced omissions of two rows per category, paired t(7).',
              stage='Development160 previously served the ancestor study. A positive development result requires fresh ordinary FID400 and latency before any deployment claim. No FID5000 here.')
    file=OUT/'protocol.json'
    if not file.exists():
        require(not any((OUT/key).exists() for key in ('fit100','fit.json','development160','development160.json','completion.json')),
                'Cannot register after rerounding FID measurements exist')
    record(file,spec,immutable=True)
    record(OUT/'prefixes.json',source,immutable=True)
    return stages,source,physical,spec


def choose(scores):
    require(set(scores)==set(ORDER) and all(np.isfinite(scores[a]['fid']) for a in ORDER),'Missing or nonfinite measured arm FID')
    return min(ORDER,key=lambda a:scores[a]['fid'])


def development(banks,real,labels,selected):
    require(set(banks)==set(ORDER) and selected in ORDER and len(labels)==len(real) and len(real)%8==0
            and Counter(labels.tolist())=={j:len(real)//8 for j in range(8)}
            and all(x.shape==real.shape and np.isfinite(x).all() for x in banks.values()) and np.isfinite(real).all(),'Unmatched uncertainty groups or features')
    fits=[{k:fid_terms(v[keep],real[keep]) for k,v in banks.items()} for keep in [slice(None),*(labels!=j for j in range(8))]]
    contrasts={}
    for label,(a,b) in zip(DIRECTION,[(selected,'baseline'),('joint','fixed'),('joint','baseline'),('fixed','baseline')],strict=True):
        ds=[v[a]['fid']-v[b]['fid'] for v in fits]
        d=np.asarray(ds[1:])
        se=float(np.sqrt(7/8*np.square(d-d.mean()).sum()))
        width=float(t.ppf(.975,7)*se)
        contrasts[label]=dict(candidate=a,control=b,fid_delta=ds[0],delete_group_deltas=ds[1:],delete_group_se=se,approximate_t95=[ds[0]-width,ds[0]+width])
    return dict(scores=fits[0],deleted_scores=fits[1:],contrasts=contrasts)


@contextmanager
def temporary_qweight(native,installed,original):
    try:
        native.qweight.copy_(installed)
        yield
    finally:
        native.qweight.copy_(original)


class Replay:
    def __init__(self,physical):
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Expected the RTX 5090')
        prior.exclusive()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        self.pipe=prior.load_pipeline('pixart')
        layers=prior.replace_layers(self.pipe.transformer,diagnostic.STATE,'native')
        require(len(layers)==280 and diagnostic.LAYER in layers,'Wrong PixArt native deployment')
        self.pipe.transformer.eval().requires_grad_(False)
        self.pipe.vae.eval().requires_grad_(False)
        self.evaluator=prior.ImageEvaluator(device='cuda',batch_size=1)
        self.native=layer_for(self.pipe).native
        self.physical=physical
        self.original=self.native.qweight.detach().clone()
        self.joint=physical['joint'][0].to(self.original)
        require(torch.equal(self.original.cpu(),physical['baseline'][0]) and torch.equal(scale.canonical_scales(self.pipe).view(torch.uint8),
                physical['baseline'][1].view(torch.uint8)),'Loaded original physical checkpoint differs from the archived intervention')
    @torch.no_grad()
    def image(self,arm,capture):
        q,s=self.physical[arm]
        if arm=='joint':
            with temporary_qweight(self.native,self.joint,self.original):
                return scale.replay_scales(self.pipe,capture,s,self.evaluator)
        return scale.replay_scales(self.pipe,capture,s,self.evaluator)


def row_features(stage,row,src,spec,run,engine):
    folder=OUT/stage
    f=folder/'rows'/(row['filename']+'.pt')
    cap=prior.PREFIXES/'capture'/(row['filename']+'.pt')
    cached=archive_features(row,src,spec['physical'],stage=='fit100')
    fresh=[a for a in ORDER if a not in cached]
    identity=dict(id=row['id'],seed=row['seed'],run=run,capture_sha256=src['capture_sha256'],archived=src,physical=spec['physical'],fresh=fresh)
    if not f.exists():
        require(engine is not None,'Replay row is incomplete')
        require(digest(cap)==src['capture_sha256'],'Prefix bytes changed during the study')
        capture=load_tensors(cap)
        original,feature=engine.image('baseline',capture)
        with Image.open(cap.with_suffix('.png')) as png:
            same=np.array_equal(np.asarray(original),np.asarray(png.convert('RGB')))
        require(same and np.array_equal(np.asarray(original),decoded_rgb_uint8(capture['decoded'])[0]),'Ordinary original no longer matches captured RGB')
        audit=check_scoring_repeat(feature,cached['baseline'])
        new={}
        for a in fresh:
            image,feat=engine.image(a,capture)
            require(image.mode=='RGB' and image.size==(1024,1024),'Wrong physical replay image geometry')
            png=folder/'images'/a/(row['filename']+'.png')
            png.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(image,png)
            with scale.score_precision():
                rescored=engine.evaluator.fid_features([png])[0]
            agree=check_scoring_repeat(feat,rescored)
            new[a]=dict(png_sha256=digest(png),feature=torch.from_numpy(rescored).reshape(2048),scoring_repeat=agree)
        save_tensors(f,dict(**identity,baseline_exact_rgb=True,baseline_repeat=audit,new=new))
    receipt=checked_checkpoint(f,identity)
    require(receipt['baseline_exact_rgb'] and set(receipt['new'])==set(fresh) and
            0<=receipt['baseline_repeat']['scorer_repeat_relative_l2']<=1e-5 and
            0<=receipt['baseline_repeat']['scorer_repeat_max_abs']<=5e-5,'Invalid original replay audit')
    for a in fresh:
        item=receipt['new'][a]
        feat=item['feature']
        require(digest(folder/'images'/a/(row['filename']+'.png'))==item['png_sha256'] and feat.shape==(2048,)
                and feat.dtype==torch.float32 and torch.isfinite(feat).all()
                and 0<=item['scoring_repeat']['scorer_repeat_relative_l2']<=1e-5 and
                0<=item['scoring_repeat']['scorer_repeat_max_abs']<=5e-5,'Finalized PNG or clean feature changed')
        cached[a]=feat.numpy()
    return cached,digest(f)


def measured(stage,data,source,spec,engine,selection=None):
    rows,real=data
    folder=OUT/stage
    ex=dict(stage=stage,protocol_sha256=digest(OUT/'protocol.json'),source_sha256=spec['archive_stage_sha256'][stage],
            prefixes_sha256=digest(OUT/'prefixes.json'),n=len(rows),selection_sha256=selection,physical=spec['physical'],
            gpu=torch.cuda.get_device_name() if engine is not None else read(folder/'execution.json')['gpu'],
            matmul_tf32=False,cudnn_tf32=True,stable_down=False)
    require('5090' in ex['gpu'],'Different native GPU')
    record(folder/'execution.json',ex,immutable=True)
    run=digest(folder/'execution.json')
    banks={a:[] for a in ORDER}
    receipts=[]
    for i,r in enumerate(rows,1):
        cached,h=row_features(stage,r,source[r['id']],spec,run,engine)
        receipts.append(h)
        for a in ORDER:
            banks[a].append(cached[a])
        if i%20==0:
            print(f'PixArt joint {stage} {i}/{len(rows)}',flush=True)
    banks={a:np.stack(v) for a,v in banks.items()}
    return banks,dict(stage=stage,n=len(rows),run=run,ordered_rows_sha256=spec['ordered_rows'][stage],
                      real_features_sha256=spec['ordered_real_features'][stage],row_receipts_sha256=objhash(receipts),
                      feature_bank_sha256={a:sha(torch.from_numpy(v)) for a,v in banks.items()})


def verify_values(old,new):
    if isinstance(new,dict):
        require(isinstance(old,dict) and set(old)==set(new),'Changed report fields')
        for k in new:
            verify_values(old[k],new[k])
    elif isinstance(new,list):
        require(isinstance(old,list) and len(old)==len(new),'Changed report list')
        for v,w in zip(old,new,strict=True):
            verify_values(v,w)
    elif isinstance(new,float):
        require(np.isclose(old,new,atol=1e-7,rtol=1e-10),'Replayed FID differs')
    else:
        require(old==new,'Changed report identity')


def publish(path,new,verify):
    if path.is_file():
        verify_values(read(path),new)
    else:
        require(not verify,'Missing completed report')
        record(path,new,immutable=True)


def run(stage):
    stages,sources_by_stage,physical,spec=prepare()
    if stage=='prepare':
        return
    verify=stage=='verify'
    if verify:
        require(all((OUT/name).exists() for name in ('fit100/execution.json','fit.json','development160/execution.json','development160.json','completion.json')),
                'Missing completed study')
    engine=None
    for name,filename in [('fit100','fit.json'),('development160','development160.json')]:
        resultfile=OUT/filename
        if name=='development160':
            previous=read(OUT/'fit.json')
            require(choose(previous['scores'])==previous['selected'],'Invalid frozen FID100 selection')
        prior_sha=digest(OUT/'fit.json') if name=='development160' else None
        replay=verify or resultfile.is_file()
        if not replay and engine is None:
            engine=Replay(physical)
        bank,proof=measured(name,stages[name],sources_by_stage[name],spec,None if replay else engine,prior_sha)
        rows,real=stages[name]
        if name=='fit100':
            scores={a:fid_terms(v,real) for a,v in bank.items()}
            result=dict(**proof,scores=scores,selected=choose(scores),selection_metric='matched_FID100')
        else:
            result=dict(**proof,selected=previous['selected'],fit_sha256=prior_sha,group_count=8,**development(bank,real,balanced_groups(rows,8),previous['selected']))
        publish(resultfile,result,verify)
        if stage=='fit':
            return
    end=dict(status='measured_development',n_fit=100,n_development=160,selected=result['selected'],fit_sha256=digest(OUT/'fit.json'),
             development_sha256=digest(OUT/'development160.json'),protocol_sha256=digest(OUT/'protocol.json'))
    publish(OUT/'completion.json',end,verify)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','fit','run','verify'))
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
