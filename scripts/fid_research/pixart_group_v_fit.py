"""Compare opposing block-specific PixArt V updates by their realized native FID40."""
import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch

import pixart_physical_line_search as line
from pixart_poll_winner import store_result
from search_fid_features import fid_terms

native, grid, data = line.parent, line.grid, line.data
ROOT = native.ROOT
OUT = line.OUT.parent/'gradient_group_fid_v1'
GEOMETRY = OUT.parent/'trajectory_gain_layer_contributions_v1'
DESIGN_SHA = '1d2e0a8fbdbe47036ae89cb43f3794b617aeaed446b618497061d7227841469e'
BASE, CENTER, ANCHOR, DOWN, UP = 'svd32', 'grid_center', 'v_anchor', 'high_decrease', 'high_increase'
ARMS = (BASE, CENTER, ANCHOR, DOWN, UP)


def design():
    path=OUT/'design.json'
    if line.digest(path)!=DESIGN_SHA:
        raise ValueError('The preregistered V contrast rule changed')
    plan=line.read(path)
    if any(line.digest(ROOT/name)!=sha for name,sha in plan['sources'].items()):
        raise ValueError('A frozen V contrast training input changed')
    return plan


def groups(ste,local):
    values=np.asarray([ste,local],dtype=np.float64)
    if values.shape!=(2,28) or not np.isfinite(values).all() or np.any(np.abs(values).sum(axis=1)==0):
        raise ValueError('Need two finite nonzero 28-block V contribution vectors')
    ranks=np.stack([rankdata(row,method='average') for row in values]).mean(axis=0)
    order=sorted(range(28),key=lambda i:(ranks[i],i))
    magnitude=np.abs(values)
    for k in range(1,15):
        low,high=order[:k],order[-k:]
        coverage=magnitude[:,low+high].sum(axis=1)/magnitude.sum(axis=1)
        if np.all(coverage>=2/3):
            return dict(k=k,low=low,high=high,mean_rank=ranks.tolist(),
                        coverage=dict(ste=float(coverage[0]),local=float(coverage[1])))
    raise ArithmeticError('All blocks do not cover the contributions')


def signature(bank):
    if set(bank)!=set(grid.KV):
        raise ValueError('Expected exactly 56 packed BF16 projections')
    return line.objhash({n:line.sha_tensor(w) for n,w in bank.items()})


def weights():
    plan=design()
    vectors=[]
    manifest=line.read(native.OUT/'protocol.json')['spec']['panels']['fit']['manifest']
    for mode in ('ste','local'):
        result=line.read(GEOMETRY/(mode+'_geometry.json'))
        block=np.asarray(result['block_gradients_28_by_2'])
        if (result['mode']!=mode or result['manifest']!=manifest or result['layers']!=grid.KV or block.shape!=(28,2)):
            raise ValueError('Wrong projector order, geometry mode or FID40 training manifest')
        vectors.append(block[:,1])
    info=groups(*vectors)
    k_gain,v=plan['anchor']
    h=plan['radius']
    tied={BASE:[0.,0.],CENTER:[k_gain,v+h],ANCHOR:[k_gain,v],'v_lower':[k_gain,v-h]}
    initial,aliases,hashes=native.packed_weights(tied)
    if (set(aliases)!=set(aliases.values()) or len(info['low']+info['high'])!=8
            or plan['anchor'] != [.5,.375] or h!=.125):
        raise ValueError('Expected four distinct tied points and eight selected blocks')
    prior=line.read(line.OUT/'fit.json')
    ex=line.read(line.OUT/'fit/execution.json')
    if (prior['gains']!=plan['anchor'] or prior['physical']!=hashes[ANCHOR]
            or ex['physical'][BASE]!=hashes[BASE] or ex['physical'][CENTER]!=hashes[CENTER]
            or ex['physical'][line.gain_name(tied['v_lower'])]!=hashes['v_lower']):
        raise ValueError('Physical SVD32, center, anchor or lower V differs from line run')
    banks={role:initial[role] for role in (BASE,CENTER,ANCHOR)}
    configs={role:[tied[role][1]]*28 for role in banks}
    for role,high_source,low_source in ((DOWN,'v_lower',CENTER),(UP,CENTER,'v_lower')):
        banks[role]=banks[ANCHOR].copy()
        configs[role]=configs[ANCHOR].copy()
        changed=set()
        for group,source in ((info['high'],high_source),(info['low'],low_source)):
            for i in group:
                name=f'transformer_blocks.{i}.attn2.to_v'
                changed.add(name)
                banks[role][name]=initial[source][name]
                configs[role][i]=tied[source][1]
        if {n for n,w in banks[role].items() if not torch.equal(w,banks[ANCHOR][n])}!=changed:
            raise ValueError('Packed perturbation changed the wrong projections')
    physical={role:signature(bank) for role,bank in banks.items()}
    if len(set(physical.values()))!=len(ARMS):
        raise ValueError('Two physical measurement arms alias')
    return banks,physical,dict(info,v_gains=configs)


def register():
    _,physical,info=weights()
    original=line.read(native.OUT/'implementation.json')
    base=line.read(native.CONFIG)
    if (original['native_config']!=line.digest(native.CONFIG) or original['state']!=base['state_fingerprint']
            or original['state']!=native.state_fingerprint(native.STATE)
            or any(line.digest(ROOT/name)!=sha for name,sha in original['sources'].items())
            or any(line.digest(ROOT/'src/blackwell_quant'/name)!=sha for name,sha in base['runtime_sha256'].items())):
        raise ValueError('Original native model state or fixed-order search runtime changed')
    files=[Path(__file__).resolve(),Path(line.__file__),Path(native.__file__),Path(grid.__file__),Path(data.__file__),
           Path(line.poll.__file__),Path(__file__).with_name('pixart_text_kv_calibrate.py'),ROOT/'scripts/search_fid_features.py']
    path=OUT/'implementation.json'
    receipt=dict(design=DESIGN_SHA,physical=physical,groups=info,base_fingerprint=original['state'],
                 original_implementation=line.digest(native.OUT/'implementation.json'),
                 source={str(p.relative_to(ROOT)):line.digest(p) for p in files})
    if not path.exists() and (OUT/'fit/execution.json').exists():
        raise ValueError('Fit started without a bound implementation')
    store_result(path,receipt)
    return line.digest(path)


def winner(scores):
    order=(ANCHOR,DOWN,UP)
    if set(scores)!=set(order) or not np.isfinite([scores[k] for k in order]).all():
        raise ValueError('Three finite, measured physical FIDs required')
    return min(order,key=scores.__getitem__)


def borrowed(spec,rows,physical):
    prior=line.validated_fit(line.digest(line.OUT/'implementation.json'))
    poll=line.read(line.poll.OUT/'fit.json')
    _,probes,summary=data.physical_banks(line.read(data.OUT/'design.json'),rows)
    ref=data.training_reference(rows)
    matrix=probes['v_minus']
    archive=line.fd.OUT/'fit/features/v_minus.npz'
    fid=fid_terms(matrix,ref)['fid']
    if (len(rows)!=40 or len(ref)!=2500 or summary['real_features']!=data.array_sha(ref)
            or poll['points']['v_minus']!=[.5,.375] or poll['physical']['v_minus']!=physical[ANCHOR]
            or line.digest(archive)!=poll['endpoint_feature_archives']['v_minus']
            or prior['physical']!=physical[ANCHOR] or abs(prior['fid']-fid)>1e-7
            or prior['real_features']!=summary['real_features'] or poll['manifest']!=spec['panels']['fit']['manifest']
            or abs(fid-poll['scores']['v_minus'])>1e-7):
        raise ValueError('Incumbent FID40 inputs do not match the native line')
    source=dict(role=ANCHOR,physical=physical[ANCHOR],fid=fid,archive=str(archive.relative_to(ROOT)),
                archive_sha256=line.digest(archive),features_sha256=data.array_sha(matrix),reused=True)
    return ref,source


def fit():
    begun=time.monotonic()
    impl=register()
    banks,physical,info=weights()
    spec,panels=line.load()
    rows=panels['fit']
    ref,anchor=borrowed(spec,rows,physical)
    folder=OUT/'fit'
    marker=OUT/'fit.json'
    previous=line.read(marker) if marker.exists() else None
    schedule=grid.orders(rows,[DOWN,UP],'pixart-group-v-fit')
    ex=folder/'execution.json'
    identity=dict(implementation=impl,design=DESIGN_SHA,manifest=spec['panels']['fit']['manifest'],
                  rows=[r['id'] for r in rows],seeds=[r['seed'] for r in rows],embeddings=line.embedding_receipt(rows),
                  order=line.objhash(schedule),real_features=data.array_sha(ref),scorer=spec['scorer'],fixed_down=True,
                  anchor=anchor,physical=physical)
    if identity['embeddings']!=line.read(line.OUT/'fit/execution.json')['embeddings']:
        raise ValueError('Training embeddings changed')
    store_result(ex,identity)
    run=line.digest(ex)
    gpu=None
    if previous is None:
        native.runtime()
        deployment=grid.Deployment(banks,mixed=False)
        control=native.FixedPixArtDown(deployment.native.transformer)
        with control.enabled():
            for i,row in enumerate(rows,1):
                grid.row_images(folder,row,schedule[row['id']],run,deployment)
                if i%10==0:
                    print('Block V FID40',i,'/',len(rows),'per arm',flush=True)
        gpu=native.ImageEvaluator(device='cuda',batch_size=8)
    receipts,image_hashes=data.measured_images(folder,rows,run,[DOWN,UP])
    scores={ANCHOR:anchor['fid']}
    sources={ANCHOR:anchor}
    for role in (DOWN,UP):
        archive=folder/'features'/(role+'.npz')
        paths=[folder/'images'/role/(r['filename']+'.png') for r in rows]
        meta=dict(run=run,source=role,physical_sha256=physical[role],ordered_receipts_sha256=receipts)
        if previous is None:
            with grid.score_precision():
                grid.cache_features(archive,gpu,rows,paths,spec['scorer'],meta)
            archive_sha=line.digest(archive)
        else:
            archive_sha=previous['sources'][role]['archive_sha256']
        mat=data.checked_feature(archive,rows,archive_sha,dict(spec['scorer'],**meta,image_hashes=image_hashes[role]))
        scores[role]=fid_terms(mat,ref)['fid']
        sources[role]=dict(role=role,physical=physical[role],fid=scores[role],archive=str(archive.relative_to(ROOT)),
                           archive_sha256=archive_sha,features_sha256=data.array_sha(mat),reused=False)
    selected=winner(scores)
    summary=dict(winner=selected,advance=selected!=ANCHOR,physical=physical,scores=scores,sources=sources,
                fid=scores[selected],group_info=info,manifest=identity['manifest'],fit_n=len(rows),n=len(rows),real_n=len(ref),
                real_features=identity['real_features'],new_images=2*len(rows),reused_images=len(rows),
                impl=impl,run=run,design=DESIGN_SHA,ordered_receipts_sha256=receipts,
                budget=dict(new_fit_images=80,max_new_search_images=100,max_new_confirm_images=800),
                wall_seconds_this_attempt=previous['wall_seconds_this_attempt'] if previous else time.monotonic()-begun)
    store_result(marker,summary)
    print('Block V physical FID40',scores,'selected',selected,flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','fit'])
    args=parser.parse_args()
    if args.stage=='register':
        torch.set_num_threads(2)
        print(register(),flush=True)
    else:
        with (OUT/'.fit.lock').open('a+b') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fit()
