"""Fit PixArt's native step-20 rank32 up directly to KID of 400 generated and 2500 real images."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import load_pipeline, replace_layers
from cubic_kid import CubicKID
from paired_fid_sensitivity import paired_sensitivity
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import CACHE, MATCHED, OUT as LARGE_FID, PARENT, REAL, STATE, prepare as matched_design, real_bank
from pixart_last_step_fit import read, sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_shrunk_fid import direction
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_up import canonical_up, replay_up, up_vjp
from pixart_up_fit import FRACTIONS
from search_fid_features import fid_terms

OUT = PARENT.parent / 'large_real_shrunk_kid400_v1'


def prepare():
    data = matched_design()
    design = read(LARGE_FID/'design.json')['design']
    fields = ('parent','training','development','settings','original_up_sha256','fractions','matched_fit_sha256',
              'real_protocol_sha256','budget')
    spec = {k:design[k] for k in fields}
    spec.update(paired_fid_study_sha256=digest(LARGE_FID/'design.json'), real_features_sha256=digest(CACHE),
                real_receipt_sha256=digest(REAL/'real_fit2500.json'),
                objective='Unscaled cubic KID with k(x,y)=(1+x.y/2048)^3. All ordered off-diagonal within-source '
                          'terms and all n*m cross-source terms, no subset draws. Backpropagate all 400 cotangents.',
                update='Same Nunchaku packed suffixes, straight-through derivatives, activation-eigenbasis shrinkage, '
                       'preconditioner, output RMS, physical BF16 rounding and five signed fractions as paired FID fit.',
                selection='Minimize actual training KID on the 400 generated features vs the fixed 2500 real features. '
                          'First in registered order wins ties. Freeze before looking up FID160. Record matched-real '
                          'train FID400, FID vs 2500 real and standalone matched-real FID160. Developmental run_independent '
                          'uses the original matched FID160 threshold of at least 1e-6 strict improvement.',
                comparisons='On the same 160 prefixes compare to SVD32 and previously frozen matched-real shrinkage. '
                            'Report a separate paired comparison when FID/R2500 becomes available, with no reselection.',
                data_use='Previously examined 400/160 panels. The earlier matched-real shrinkage FID800 confirmation '
                         'was already scored when this study was registered. This driver does not read those 800 features.',
                source={f:digest(Path(__file__).with_name(f)) for f in
                        (Path(__file__).name,'cubic_kid.py','pixart_large_real_fit.py','pixart_terminal_up.py','pixart_shrunk_fid.py')})
    path = OUT/'design.json'
    if path.exists():
        if read(path)['design'] != spec:
            raise ValueError('KID study inputs or generator program changed')
    else:
        if any((OUT/name).exists() for name in ('objective_response.json','gradients','features','fit_selection.json')):
            raise ValueError('Register before probing or fitting the KID objective')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return data


def baseline_receipts(panel):
    source = digest(PARENT/'design.json')
    receipts = []
    for row in panel:
        item = checked_checkpoint(PARENT/'capture'/(row['filename']+'.baseline.pt'), dict(run=source,id=row['id']))
        if not item['exact_pipeline_PIL'] or not item['clean_features_checked_against_PNG']:
            raise ValueError('Unaudited clean-FID feature for a physical prefix')
        receipts.append(item)
    return receipts


def physical_bank(folder, wid, panel, receipts):
    design = read(OUT/'design.json')['design']
    source = digest(folder/'design.json')
    features = []
    for row,receipt in zip(panel,receipts,strict=True):
        if wid==design['original_up_sha256']:
            item = receipt
        else:
            item = checked_checkpoint(folder/'features'/wid/(row['filename']+'.pt'),
                dict(run=source,id=row['id'],weight=wid,capture_sha256=receipt['capture_sha256']))
        features.append(item['feature'].reshape(-1).numpy())
    matrix = np.stack(features)
    if matrix.shape!=(len(panel),2048) or not np.isfinite(matrix).all():
        raise ValueError('Incomplete candidate features')
    return matrix


def offline(data):
    rows, train, _, real, real_rows = data
    target = real_bank(real_rows)
    metric = CubicKID(target)
    panel = [rows[i] for i in train]
    receipts = baseline_receipts(panel)
    base_id = read(OUT/'design.json')['design']['original_up_sha256']
    base = physical_bank(PARENT,base_id,panel,receipts)
    f0, g = metric.score_gradient(base)
    _, gf = fid_cotangent(base,target)
    curves = {}
    slope = None
    for label, folder in [('plain',PARENT),('shrink',MATCHED)]:
        lock = read(folder/'fit_selection.json')
        trials = []
        for j,trial in enumerate(lock['training']):
            x = physical_bank(folder,trial['weight'],panel,receipts)
            matched = fid_terms(x,real[train])['fid']
            if abs(matched-trial['fid'])>1.e-7:
                raise ValueError('Existing physical feature bank does not reproduce its score')
            h = x.astype(np.float64)-base
            score = metric.score(x)
            trials.append(dict(fraction=trial['fraction'],weight=trial['weight'],kid=score,delta=score-f0,
                               feature_linear=float(np.vdot(g,h)),matched_fid=matched))
            if label=='shrink' and j==lock['fit_winner_index']:
                analytic = float(np.vdot(g,h))
                finite = (metric.score(base+1e-4*h)-metric.score(base-1e-4*h))/2e-4
                if not np.isclose(finite,analytic,atol=2e-10,rtol=1e-5):
                    raise ArithmeticError('Real-feature KID directional derivative disagrees')
                slope = dict(analytic=analytic, finite_difference=finite)
        curves[label] = dict(training=trials, fid_winner=trials[lock['fit_winner_index']]['fraction'],
            kid_winner=min(trials,key=lambda v:v['kid'])['fraction'],fit_sha256=digest(folder/'fit_selection.json'))
    record(OUT/'objective_response.json',dict(design_sha256=digest(OUT/'design.json'),baseline_kid=f0,
           cotangent_vs_large_fid_cosine=float(np.vdot(g,gf)/(np.linalg.norm(g)*np.linalg.norm(gf))),
           directional_derivative=slope, existing_fid_trained_endpoints=curves,
           scope='Offline evaluation on actual previous physical endpoints. These weights were trained with matched FID; '
                 'the new KID-trained update has not been evaluated in these curves.'),immutable=True)


def frozen_bank(folder, panel, receipts):
    s = read(folder/'selection.json')
    lock = read(folder/'fit_selection.json')
    if (any(s[k]!=v for k,v in lock.items()) or s['design_sha256']!=digest(folder/'design.json')
            or s['checkpoint_sha256']!=digest(folder/'frozen_up.safetensors')):
        raise ValueError('Candidate freeze or design changed')
    weight = s['training'][s['fit_winner_index']]['weight']
    saved = load_file(str(folder/'frozen_up.safetensors'))
    if sha_tensor(saved['logical_up'])!=weight:
        raise ValueError('Physical up differs from frozen minimum')
    return physical_bank(folder,weight,panel,receipts), s


def compare(candidate, baseline, reference):
    s = paired_sensitivity(candidate,baseline,reference,8,20261207)
    return dict(delta=s['full']['difference'],approximate_t95=s['approximate_t95'])


def compare_fid(data):
    rows, _, rank, real, _ = data
    panel = [rows[i] for i in rank]
    receipts = baseline_receipts(panel)
    matrices = []
    for folder in (OUT,LARGE_FID):
        x, s = frozen_bank(folder,panel,receipts)
        if abs(fid_terms(x,real[rank])['fid']-s['rerank_fid'])>1e-7:
            raise ValueError('Frozen rerank features do not reproduce FID160')
        matrices.append(x)
    record(OUT/'comparison_to_large_fid160.json',dict(kid_selection_sha256=digest(OUT/'selection.json'),
           fid_selection_sha256=digest(LARGE_FID/'selection.json'),count=len(rank),
           kid_minus_fid=compare(*matrices,real[rank])),immutable=True)


def fit(data):
    rows, train, rank, real, real_rows = data
    target = real_bank(real_rows)
    metric = CubicKID(target)
    study, parent = digest(OUT/'design.json'), digest(PARENT/'design.json')
    entries = checked_prefixes(rows,train,parent)
    base = np.stack([entries[i][2] for i in train])
    original_loss, cotangents = metric.score_gradient(base)
    audit = read(OUT/'objective_response.json')
    if audit['design_sha256']!=study or abs(original_loss-audit['baseline_kid'])>1e-10:
        raise ValueError('Physical original differs from verified training objective')
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    gpu = ImageEvaluator(device='cuda',batch_size=1)
    cpu = ImageEvaluator(device='cpu',batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    original = canonical_up(pipe)
    original_id = sha_tensor(original)
    if original_id!=read(OUT/'design.json')['design']['original_up_sha256']:
        raise ValueError('Physical original rank32 changed')
    gradients, moments = [], []
    for i,g in zip(train,cotangents,strict=True):
        path, signature, baseline_feature = entries[i]
        keys = dict(run=study,id=rows[i]['id'],capture_sha256=signature,original_up_sha256=original_id,
                    cotangent_sha256=sha_tensor(torch.from_numpy(g)))
        cache = OUT/'gradients'/path.name
        if not cache.exists():
            grad, moment, diagnostics = up_vjp(pipe,load_tensors(path),original,gpu,cpu,g,baseline_feature)
            save_tensors(cache,{**keys,'gradient':grad,'second_moment':moment,'audit':diagnostics})
        item = checked_checkpoint(cache,keys)
        gradients.append(item['gradient'])
        moments.append(item['second_moment'])
    rms = read(PARENT/'gradient_diagnostics.json')['statistics']['equivalent_output_rms']
    update, stats = direction(torch.stack(gradients).double(),torch.stack(moments).double().mean(0),rms)
    weights = [(original.double()+f*update).bfloat16().contiguous() for f in FRACTIONS]
    record(OUT/'direction.json',dict(design_sha256=study,real_features_sha256=digest(CACHE),
           physical_candidate_sha256=[sha_tensor(w) for w in weights],statistics=stats),immutable=True)

    def generate(weight, indices):
        wid = sha_tensor(weight)
        if wid==original_id:
            return np.stack([entries[i][2] for i in indices])
        output = []
        for i in indices:
            path, signature, _ = entries[i]
            cache = OUT/'features'/wid/path.name
            keys = dict(run=study,id=rows[i]['id'],weight=wid,capture_sha256=signature)
            if not cache.exists():
                _, feature = replay_up(pipe,load_tensors(path),weight,gpu)
                save_tensors(cache,{**keys,'feature':torch.from_numpy(feature).reshape(2048)})
            output.append(checked_checkpoint(cache,keys)['feature'].numpy())
        return np.stack(output)

    trials = []
    for f,w in zip(FRACTIONS,weights,strict=True):
        x = generate(w,train)
        trials.append(dict(fraction=f,weight=sha_tensor(w),kid=metric.score(x),
               descriptive_matched_fid400=fid_terms(x,real[train])['fid'],descriptive_large_fid=fid_terms(x,target)['fid']))
        print('KID400',trials[-1],flush=True)
    best = min(range(len(trials)),key=lambda j:trials[j]['kid'])
    chosen = weights[best]
    path = OUT/'frozen_up.safetensors'
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        save_file(dict(logical_up=chosen.clone(),original_up=original.clone()),str(tmp))
        tmp.replace(path)
    saved = load_file(str(path))
    if not torch.equal(saved['logical_up'],chosen) or not torch.equal(saved['original_up'],original):
        raise ValueError('Frozen KID minimum changed')
    lock = dict(design_sha256=study,training=trials,fit_winner_index=best,fraction=FRACTIONS[best],
                checkpoint_sha256=digest(path),reference_features_sha256=digest(CACHE))
    record(OUT/'fit_selection.json',lock,immutable=True)
    entries.update(checked_prefixes(rows,rank,parent))
    base, x = generate(original,rank), generate(chosen,rank)
    panel = [rows[i] for i in rank]
    matched,s = frozen_bank(MATCHED,panel,baseline_receipts(panel))
    base_fid, fid = [fid_terms(m,real[rank])['fid'] for m in (base,x)]
    if (abs(base_fid-s['rerank_baseline_fid'])>1.e-7 or abs(fid_terms(matched,real[rank])['fid']-s['rerank_fid'])>1.e-7):
        raise ValueError('FID160 control on the shared physical prefixes changed')
    validation_metric = CubicKID(real[rank])
    roles = {'original':base,'matched_real_shrinkage':matched,'kid':x}
    record(OUT/'selection.json',dict(**lock,fit_selection_sha256=digest(OUT/'fit_selection.json'),
           rerank_count=len(rank),rerank_fid=fid,rerank_baseline_fid=base_fid,rerank_delta=fid-base_fid,
           run_independent=bool(fid<base_fid-1e-6), matched_real_selection_sha256=digest(MATCHED/'selection.json'),
           contrasts={k:compare(x,v,real[rank]) for k,v in roles.items() if k!='kid'},
           rerank_kid={k:dict(matched=validation_metric.score(v),fixed_real=metric.score(v)) for k,v in roles.items()}),
           immutable=True)
    if (LARGE_FID/'selection.json').exists():
        compare_fid(data)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--offline',action='store_true',help='Score existing physical endpoints on CPU')
    mode.add_argument('--compare-fid',action='store_true',help='Compare the completed frozen FID and KID fits on CPU')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = prepare()
        if args.offline:
            offline(data)
        elif args.compare_fid:
            compare_fid(data)
        elif not args.prepare:
            if not (OUT/'objective_response.json').exists():
                offline(data)
            fit(data)
