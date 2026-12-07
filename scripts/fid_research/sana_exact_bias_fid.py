"""Fit released self-attention output bias magnitude on a rebuilt, physically bias-enabled Nunchaku SANA."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

import sana_public_bias_fid as fold
import sana_public_nvfp4_eval as stock
from flux_dev_packed_weight_audit import PACK, packed_vector
from sana_depth_confirm import verify_numbers
from sana_public_bias_adapter import tensor_sha

ROOT, study, masked = stock.ROOT, stock.study, stock.joint.masked
read, freeze, require, digest = stock.read, stock.freeze, stock.require, stock.digest
OUT = stock.OUT.parent/'exact_bias_fid_v1'
SOURCE = ROOT/'artifacts/software/sana_attention_bias/source'
PATCH = Path(__file__).with_name('sana_exact_output_bias.patch')
COMMIT = 'c01772562ab103d4958349250df626696d763d89'
SENTINEL = 512.
POINTS = {'zero':0., 'half':.5, 'full':1.}
KEYS = [f'transformer_blocks.{i}.attn.out_proj.bias' for i in range(20)]
WIDTH = 2240


def pack(x):
    packed = PACK.pack_scale(x[:,None],-1).reshape(-1).contiguous()
    require(torch.equal(packed_vector(packed).view(torch.int16), x.view(torch.int16)), 'Bias packing changed words')
    return packed


def scale(original, gain):
    require(gain in POINTS.values() and original.dtype==torch.bfloat16 and original.shape==(2304,),
            'Invalid physical bias or amplitude')
    x = packed_vector(original)
    require(x.isfinite().all().item() and x[:WIDTH].count_nonzero().item()>0, 'Missing active released bias')
    if gain == 1.:
        return original.clone()
    logical = x.clone()
    if gain == 0.:
        logical[:WIDTH] = 0
    else:
        logical[:WIDTH] = (x[:WIDTH].float()*gain).bfloat16()
    return pack(logical)


def tensor_hashes(bank):
    require(set(bank)==set(KEYS), 'Expected one self-attention output bias per block')
    return {k:tensor_sha(v) for k,v in bank.items()}


def weights():
    blocks = stock.release.MODELDIR/'transformer_blocks.safetensors'
    stock.release.verify(blocks)
    with safe_open(blocks,framework='pt',device='cpu') as src:
        originals = {k:src.get_tensor(k) for k in KEYS}
    banks = {arm:{k:scale(x,gain) for k,x in originals.items()} for arm,gain in POINTS.items()}
    hashes = {a:tensor_hashes(b) for a,b in banks.items()}
    require(all(len({v[k] for v in hashes.values()})==3 for k in KEYS) and hashes['full']==tensor_hashes(originals),
            'Original/half/zero physical biases alias in at least one block')
    return banks, hashes


def choose(scores):
    require(set(scores)==set(POINTS) and all(np.isfinite(scores[a]['fid']) for a in POINTS),'Incomplete FID80')
    return min(POINTS,key=lambda a:scores[a]['fid'])


def prepare():
    # This stage uses source files and registered manifests only. The isolated ELF can still be compiling.
    commit = subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    patch = subprocess.check_output(['git','-C',str(SOURCE),'diff','--no-ext-diff','HEAD','--'])
    require(commit==COMMIT and hashlib.sha256(patch).hexdigest()==digest(PATCH), 'Wrong Nunchaku commit or patch')
    inputs = read(fold.OUT/'protocol.json')
    search = read(fold.OUT/'search80.json')
    confirm = read(stock.scope.PARENT/'confirm400.json')
    spec = read(stock.OUT/'protocol.json')
    require(digest(fold.OUT/'search80.json')==inputs['search_manifest_sha256'] and
            spec['manifest_sha256']==inputs['confirm_manifest_sha256']==digest(stock.scope.PARENT/'confirm400.json')
            and inputs['stock_protocol_sha256']==digest(stock.OUT/'protocol.json')
            and inputs['stock_execution_sha256']==digest(stock.OUT/'execution.json')
            and inputs['scorer']==spec['scorer']==study.policy() and inputs['settings']==spec['settings']
            and dict(search=study.objhash(search),confirm=study.objhash(confirm))==inputs['ordered_rows_sha256'],
            'Different original search/confirmation cohort, stock runtime or FID implementation')
    banks, hashes = weights()
    plan = dict(model='SANA-1.6B', roles=POINTS, keys=KEYS, packed_tensor_sha256=hashes,
          stock_physical=spec['physical'][stock.PUBLIC], release_weights_sha256=digest(stock.OUT/'weights.json'),
          stock_revision=stock.release.REV, source_commit=commit, target_sm='120a', patch_sha256=digest(PATCH),
          source_sha256=digest(SOURCE/'src/SanaModel.cpp'), setup_sha256=digest(SOURCE/'setup.py'),
          driver_sha256=digest(Path(__file__)), fold_protocol_sha256=digest(fold.OUT/'protocol.json'),
          stock_protocol_sha256=digest(stock.OUT/'protocol.json'), stock_execution_sha256=digest(stock.OUT/'execution.json'),
          manifest_sha256=dict(search=inputs['search_manifest_sha256'],confirm=inputs['confirm_manifest_sha256']),
          scorer=inputs['scorer'], settings=inputs['settings'], gen_tf32=inputs['gen_tf32'], binding=inputs['binding'],
          ordered_rows_sha256=inputs['ordered_rows_sha256'], search_reference=inputs['search_reference'],
          objective='Choose minimum ordinary rendered matched FID80 for gain 0, 0.5 or 1. Ties in that order. All 20 released BF16 self-attention output biases. Each arm uses one isolated, patched SM120a backend.',
          confirmation='On the disjoint, previously evaluated 400-prompt development panel, measure rebuilt zero and the frozen winner. Reuse authenticated unmodified-wheel stock FID400 as the external backend comparator. Compare all distinct arms with ten paired category-balanced delete groups.',
          timing='Rebuilt zero/winner use one interleaved three-warmup ten-timed session. Released stock timing is separately identified with its own prior five-arm session.',
          smoke='Trace real first denoising call and a 20-step RGB trajectory with full biases. On an isolated fixed input to each of the 20 native layers, compare pre-gate self attention output at zero versus a packed alternating-sign channel sentinel; restore the released state afterwards.')
    freeze(OUT/'design.json',plan)
    return search, confirm, banks, inputs, plan


def bind(plan):
    import nunchaku._C as extension
    import nunchaku.models.transformers.transformer_sana as wrapper
    build = read(OUT/'build.json')
    ext, model = Path(extension.__file__).resolve(), Path(wrapper.__file__).resolve()
    require(build['source_commit']==plan['source_commit']==COMMIT and build['version']=='1.0.2'
            and build['sm']==plan['target_sm']=='120a' and build['nvcc']=='12.8.93'
            and build['torch']==str(torch.__version__) and all(build[k]==plan[k] for k in ('source_sha256','setup_sha256','patch_sha256'))
            and ext.parent==SOURCE/'nunchaku' and ext.name.startswith('_C.') and ext.suffix=='.so'
            and ext==ROOT/build['extension'] and digest(ext)==build['extension_sha256']
            and model==SOURCE/'nunchaku/models/transformers/transformer_sana.py' and model==ROOT/build['transformer']
            and digest(model)==build['transformer_sha256'], 'Loaded runtime or build receipt differs from isolated patched SANA')
    previous=read(stock.OUT/'execution.json')['wheel_files']
    upstream=[v for k,v in previous.items() if k.startswith('nunchaku/_C.')]
    require(len(upstream)==1 and build['extension_sha256']!=upstream[0] and
            build['transformer_sha256']==previous['nunchaku/models/transformers/transformer_sana.py'],
            'Expected changed binary and identical Python wrapper')
    identity = dict(design_sha256=digest(OUT/'design.json'), build_sha256=digest(OUT/'build.json'),
                    extension_sha256=digest(ext),transformer_sha256=digest(model), extension=build['extension'],
                    physical={a:study.objhash(dict(stock=plan['stock_physical'],elf=build['extension_sha256'],biases=hashes))
                              for a,hashes in plan['packed_tensor_sha256'].items()})
    freeze(OUT/'binding.json',identity)
    return identity


class Deployment:
    def __init__(self, banks):
        self.pipe = stock.load_public()
        self.block = self.pipe.transformer.transformer_blocks[0]
        self.banks = banks
        self.current = None

    def activate(self,arm):
        require(arm in self.banks,'Unexpected rebuilt SANA state')
        if self.current!=arm:
            self.current=None
            self.block.m.loadDict(self.banks[arm],True)
            self.current=arm

    def image(self,arm,row):
        require(self.current==arm,'Wrong deployed gain')
        return study.generate_one(self.pipe,'sana',row,1024,20)


def sentinel_bank(full):
    sign = torch.where(torch.arange(WIDTH)%2==0,SENTINEL,-SENTINEL).bfloat16()
    sentinel = {}
    for k,v in full.items():
        logical=packed_vector(v).clone()
        logical[:WIDTH]=sign
        sentinel[k]=pack(logical)
    return sentinel,sign


def response_error(delta,expected):
    require(delta.ndim==3 and delta.shape[-1]==len(expected) and delta.numel()>0 and delta.isfinite().all().item(),
            'Invalid native self-attention response')
    rel=((delta-expected.float()).square().mean()/expected.float().square().mean()).sqrt().item()
    require(rel < .15,'Native layer did not respond to its alternating physical bias')
    return rel


@torch.no_grad()
def smoke(rows,banks,plan):
    from torch.profiler import profile,ProfilerActivity
    row=rows[0]
    stock.joint.shared.device_binding('rebuilt smoke',rows,plan['binding']['search'])
    live=Deployment(banks)
    live.activate('full')
    fixed,trace={},{}
    steps=[]
    profile_first=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
    def before(_,args):
        if not steps:
            h,_,c,mask,t,H,W=args
            require(h.shape==(2,1024,WIDTH) and (H,W)==(32,32) and c.shape==(2,300,WIDTH) and
                    mask.shape==(2,1,300) and t.shape[0]==2 and all(x.isfinite().all().item() for x in (h,c,t)),
                    'Wrong first-step native CFG inputs')
            fixed.update(hidden_states=h[:1,:256].clone(),encoder_hidden_states=c[:1].clone(),
                         encoder_attention_mask=mask[:1].clone(),timestep=t[:1].clone(),height=16,width=16)
            profile_first.start()
    def after(_,args,out):
        if not steps:
            torch.cuda.synchronize()
            profile_first.stop()
            trace.update(stock.kernel_summary([e.name for e in profile_first.events() if e.device_type==torch.autograd.DeviceType.CUDA]))
        require(out.shape==args[0].shape and out.dtype==torch.bfloat16 and out.isfinite().all().item(),'Bad native trajectory')
        steps.append(out.float().abs().max().item())
    handles=[live.block.register_forward_pre_hook(before),live.block.register_forward_hook(after)]
    try:
        img=live.image('full',row)
    finally:
        for handle in handles:
            handle.remove()
    pix=np.asarray(img)
    require(len(steps)==20 and img.mode=='RGB' and pix.shape==(1024,1024,3) and
            (np.ptp(pix,axis=(0,1))>0).all(),'Malformed smoke image or missing native steps')
    sentinel,sign=sentinel_bank(banks['full'])
    seen={}
    m=live.block.m
    def capture(index,values):
        key=KEYS[index]
        m.loadDict({key:values[key]},True)
        m.startDebug()
        try:
            live.block.forward_layer_at(index,**fixed)
            name=f'transformer_blocks.{index}.attn_output_la'
            activation=m.getDebugResults()[name].detach().cpu().float().clone()
            require(activation.shape==(1,256,WIDTH),'Wrong pre-gate debug output shape')
            return activation
        finally:
            m.stopDebug()
    try:
        for i in range(20):
            before=capture(i,banks['zero'])
            after=capture(i,sentinel)
            seen[str(i)]=response_error(after-before,sign)
    finally:
        m.loadDict(banks['full'],True)
    freeze(OUT/'smoke.json',dict(status='passed', binding_sha256=digest(OUT/'binding.json'), id=row['id'], seed=row['seed'],
          ordinary_gain=1., steps=steps, rgb_bytes_sha256=hashlib.sha256(pix.tobytes()).hexdigest(),
          sentinel_amplitude=SENTINEL, sentinel_relative_rms_error=seen, **trace))


def smoke_hash(search):
    s=read(OUT/'smoke.json')
    require(s['binding_sha256']==digest(OUT/'binding.json') and s['status']=='passed' and
            (s['id'],s['seed'])==(search[0]['id'],search[0]['seed']) and len(s['steps'])==20
            and s['ordinary_gain']==1. and np.isfinite(s['steps']).all() and len(s['rgb_bytes_sha256'])==64
            and s['sentinel_amplitude']==SENTINEL and set(s['sentinel_relative_rms_error'])=={str(i) for i in range(20)}
            and all(0<=v<.15 for v in s['sentinel_relative_rms_error'].values()),'Missing patched-runtime bias response')
    names=[name for name,n in s['fp4_kernel_counts'].items() for _ in range(n)]
    require(all(s[k]==v for k,v in stock.kernel_summary(names).items()), 'Wrong patched-runtime kernel profile')
    return digest(OUT/'smoke.json')


def measure(stage, rows, arms, banks, plan, binding, smoke_sha, *, replay):
    folder=OUT/('search80' if stage=='search' else 'confirm400')
    ex=folder/'execution.json'
    require(not replay or ex.is_file(),'No execution to replay')
    freeze(ex,dict(stage=stage,smoke_sha256=smoke_sha,binding_sha256=digest(OUT/'binding.json'),
           arms=arms,physical={a:binding['physical'][a] for a in arms},ordered_rows_sha256=study.objhash(rows),
           **plan['binding'][stage],scorer=plan['scorer'],
           selection_sha256=digest(OUT/'selection.json') if stage=='confirm' else None))
    live=None
    if not replay:
        stock.joint.shared.device_binding(stage,rows,plan['binding'][stage])
        live=Deployment({a:banks[a] for a in arms})
    run=digest(ex)
    values, report=study.measure(folder,rows,arms,run,plan['scorer'],live)
    clocks=None
    if stage=='confirm':
        require(not replay or (folder/'latency.json').is_file(),'Missing rebuilt timing')
        clocks=study.benchmark(folder,live,rows,arms,run)
    return values,report,clocks


def export(path,bank,*,replay):
    if not path.exists():
        require(not replay,'Missing frozen output bias export')
        temp=path.with_suffix('.tmp')
        save_file(bank,temp)
        temp.replace(path)
    loaded=load_file(path,device='cpu')
    require(tensor_hashes(loaded)==tensor_hashes(bank) and
            all(x.shape==(2304,) and x.dtype==torch.bfloat16 for x in loaded.values()),'Different saved physical bias state')
    return loaded


def selection(search,banks,plan,binding,smoke_sha,*,verify):
    path=OUT/'selection.json'
    replay=path.is_file()
    require(not verify or replay,'Missing measured FID80 selection')
    features,report,_=measure('search',search,list(POINTS),banks,plan,binding,smoke_sha,replay=replay)
    registered=plan['search_reference']
    ref=ROOT/registered['feature']
    require(digest(ref)==registered['sha256'] and registered['prefix']==len(search)==80,'Wrong real bank')
    with np.load(ref,allow_pickle=False) as data:
        require(data['ids'][:80].tolist()==[r['id'] for r in search] and
                np.array_equal(data['features'][:80],features['reference']),'Rebuilt FID80 uses different real images')
    winner=choose(report['scores'])
    checkpoint=OUT/'selected_biases.safetensors'
    loaded=export(checkpoint,banks[winner],replay=replay)
    sel=dict(n=len(search),selected=winner,gain=POINTS[winner],physical=binding['physical'][winner],
             checkpoint_sha256=digest(checkpoint),binding_sha256=digest(OUT/'binding.json'),ordinary=report)
    if replay:
        prior=read(path)
        require(masked.same_report(prior['ordinary'],report),'Changed search realizations or FID80')
        sel['ordinary']=prior['ordinary']
    freeze(path,sel)
    return winner,loaded


def confirmation(rows,banks,inputs,plan,binding,smoke_sha,winner,*,verify):
    path,end=OUT/'confirmation.json',OUT/'completion.json'
    replay=path.is_file()
    require(not verify or (replay and end.is_file()),'No verified rebuilt FID400 available')
    # Validated stock feature banks and native smoke refer to the original wheel process.
    external_smoke=stock.checked_smoke(rows[0],inputs['stock_execution_sha256'])
    original,real,seconds,stock_sha=fold.stock_bank(rows,inputs,external_smoke)
    arms=list(dict.fromkeys(['zero',winner]))
    features,ordinary,times=measure('confirm',rows,arms,banks,plan,binding,smoke_sha,replay=replay)
    require(np.array_equal(real,features.pop('reference')),'Different reference features between backends')
    labels=study.groups(rows)
    summary=stock.scope.statistics(dict(released=original, **features),real,labels)
    output=dict(n=400,selected=winner,zero_and_selected_same=winner=='zero',selection_sha256=digest(OUT/'selection.json'),
                physical={a:binding['physical'][a] for a in arms},stock_completion_sha256=stock_sha,
                binding_sha256=digest(OUT/'binding.json'),ordinary=ordinary,group_assignments_sha256=study.objhash(labels.tolist()),
                new_quality_images=400*len(arms), reused_external_images=400,
                rebuilt_timing=dict(median_seconds=times,source=str((OUT/'confirm400/latency.json').relative_to(ROOT)),
                                    sha256=digest(OUT/'confirm400/latency.json')),
                released_timing=dict(median_seconds=seconds,source=str((stock.OUT/'latency.json').relative_to(ROOT)),
                                     sha256=digest(stock.OUT/'latency.json')), **summary)
    if replay:
        old=read(path)
        require(masked.same_report(old['ordinary'],ordinary),'Different rebuilt confirmation realization')
        output['ordinary']=old['ordinary']
        for key in ('scores','deleted_fids'):
            verify_numbers(output[key],old[key])
            output[key]=old[key]
        require(set(summary['contrasts'])==set(old['contrasts']),'Different paired comparisons')
        for name,contrast in summary['contrasts'].items():
            archived=old['contrasts'][name]
            require(all(contrast[k]==archived[k] for k in ('candidate','control')),'Reversed cross-backend contrast')
            keys=set(contrast)-{'candidate','control'}
            verify_numbers({k:contrast[k] for k in keys},{k:archived[k] for k in archived if k not in ('candidate','control')})
        output['contrasts']=old['contrasts']
    freeze(path,output)
    freeze(end,dict(status='measured',n=400,selected=winner,selection_sha256=digest(OUT/'selection.json'),
                    confirmation_sha256=digest(path),binding_sha256=digest(OUT/'binding.json'),
                    rebuilt_latency_sha256=output['rebuilt_timing']['sha256'],stock_completion_sha256=stock_sha))


def execute(stage):
    search,confirm,banks,inputs,plan=prepare()
    if stage=='prepare':
        return
    binding=bind(plan)
    if stage=='bind':
        return
    if stage=='smoke':
        if not (OUT/'smoke.json').is_file():
            smoke(search,banks,plan)
        smoke_hash(search)
        return
    smoke_sha=smoke_hash(search)
    winner,loaded=selection(search,banks,plan,binding,smoke_sha,verify=stage!='search')
    if stage in ('confirm','verify'):
        banks[winner]=loaded
        confirmation(confirm,banks,inputs,plan,binding,smoke_sha,winner,verify=stage=='verify')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','bind','smoke','search','verify-search','confirm','verify'))
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(cli.parse_args().stage)
