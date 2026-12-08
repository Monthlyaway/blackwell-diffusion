"""Compensated dyadic scaling of two released FLUX.1-dev text FF contraction projections."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from blackwell_quant.quantizer import round_e2m1
import stored_scale_transfer_dev as prior
from search_fid_features import ROOT, digest
from search_flux_gains import save


OUT = ROOT/'results/flux_dev/text_ff_dyadic_range_v1'
GRID = tuple(range(-3,4))
REGIMES = ('zero_input', 'overflow_either', 'underflow_either', 'low_range_either', 'normal_both')
LAYERS = tuple(prior.capture.LAYERS)
UNIT_EVIDENCE = '4ab9bc371a6d4f482acbdb858736f1e941627c211ee308262c7803d3cd627059'
require, read = prior.require, prior.read


def freeze(name,value):
    path = OUT/name
    if path.exists():
        require(read(path)==value,'Frozen result differs at '+name)
    else:
        save(path,value,immutable=True)


def plan():
    require(digest(prior.OUT)==UNIT_EVIDENCE, 'Prior portable projection evidence changed')
    source = read(prior.OUT)
    require(source['split_prompt_positions']=={'train':[0,1],'heldout':[2,3]} and set(source['layers'])==set(LAYERS),
            'Unexpected prompts or projections')
    for name,h in source['files_sha256'].items():
        require(digest(ROOT/name)==h,'Prior native source or evidence changed at '+name)
    spec = dict(origin='Block 1 on these same four archived prompts previously exhibited clipped groups. Descriptive reuse.',
        process='First verify the precision, loader, fused path, packed values and power-of-two representability for every exponent. '
                'Freeze train winners before computing the transformed holdout. This is a local replay on known prompts.',
        unit_reference_sha256=UNIT_EVIDENCE, layers=list(LAYERS), k_grid=list(GRID),
        sample='All 512 tokens of each MJHQ prompt at dev timestep 1000, on BF16 teacher prefix. All 12,288 input columns '
               'and the same 64 output rows as the audited release per original layer.',
        prompts=[r['id'] for r in source['input_receipts']], split_prompt_positions=source['split_prompt_positions'],
        settings="d' = 2^k * active smooth_factor; alpha' = 2^k * wtscale. Leave archived smooth_factor_orig, "
                 'E2M1 qweight, E4M3 wscales, BF16 down/up and bias alone. Unit channel epilogue multiplier.',
        projection='Fixed BF16 unshifted post-GELU activation, original FP32-RN reciprocal of capped dynamic amax/6 for E2M1 '
                   'codes, then stored E4M3 scale. Rank-down on unscaled raw BF16 input. Candidate residual matmul '
                   'uses candidate activation and candidate alpha, BF16 main and bias, rank-up with FP32 reduction, final BF16.',
        objectives='Per layer minimum summed dense-BF16 output SSE on the first two prompts. Ties prefer smallest abs(k), then smaller k. '
                   'Also show the full frozen grid. Activation error uses baseline smoothed units, and projected error includes alpha.',
        regimes='In priority order: zero input for both, any ideal amax/6 > 448, any nonzero-input stored zero, '
                'either nonzero ideal scale < 2^-6 (includes values rounding to smallest normal), remaining normal in both. '
                'Standalone effect of each group bucket mixes only its compensated decoded values into the unit input and replays full output. '
                'Nonadditivity = total output difference minus sum of standalone bucket differences.',
        settings_source=str(prior.OUT.relative_to(ROOT)))
    freeze('protocol.json',spec)
    return spec,source


def stock(z):
    peak = z.abs().amax(-1)
    ideal = peak*(1./6.)
    raw = ideal.clamp_max(448.)
    byte = raw.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = byte.view(torch.float8_e4m3fn).float()
    inv = torch.where(raw>0,raw.reciprocal(),0.)
    level = torch.copysign(round_e2m1(z*inv[...,None]).abs(),z)
    q = level*scale[...,None]
    return dict(q=q,code=level,peak=peak,byte=byte)


def cells(unit,trial):
    base, new = unit['peak'],trial['peak']
    zero = (base==0)&(new==0)
    high = (base>2688.)|(new>2688.)
    under = ((unit['byte']==0)|(trial['byte']==0))&~zero&~high
    low = ((base<6./64.)|(new<6./64.))&~zero&~high&~under
    normal = ~(zero|high|under|low)
    return zip(REGIMES,(zero,high,under,low,normal),strict=True)


def sse(x):
    return x.double().square().sum().item()


def rounded_output(q, residual, alpha, bias, hidden, up):
    main = (F.linear(q.flatten(1),residual)*alpha).bfloat16()
    return torch.addmm((main+bias).float(),hidden,up.T).bfloat16().float()


def prompt(x, weights, baseline):
    weight,residual,alpha,bias,down,up,smooth = weights
    up = up.float()
    totals = {k:Counter() for k in GRID}
    buckets = {k:{r:Counter() for r in REGIMES} for k in GRID}
    # Hash input and encoded streams in row-major order independent of chunking.
    digests = {k:{f:hashlib.sha256() for f in ('e4m3','e2m1_levels','output_bf16')} for k in GRID}
    settings = {k:(smooth*(2.**k),alpha*(2.**k)) for k in GRID}
    require(all(torch.equal(d.double(),smooth.double()*2.**k) and torch.isfinite(d).all() and (d>0).all()
                and torch.tensor(a).item()==a for k,(d,a) in settings.items()),'Nonrepresentable transformed scalar or divisor')
    for block in x.split(32):
        raw = block+0.
        z0 = (raw/smooth).float().reshape(len(raw),-1,16)
        hidden = F.linear(raw,down).float()
        target = F.linear(raw,weight,bias).float()
        unit = stock(z0)
        out0 = rounded_output(unit['q'],residual,alpha,bias,hidden,up)
        base_sse = sse(out0-target)
        for k,(divisor,a) in settings.items():
            mult = 2.**k
            z = (raw/divisor).float().reshape_as(z0)
            trial = stock(z) if k else unit
            q = trial['q']*mult
            # Powers of two commute with FP32 finite products and accumulate in identical order.
            out = rounded_output(trial['q'],residual,a,bias,hidden,up)
            require(torch.equal(out,rounded_output(q,residual,alpha,bias,hidden,up)), 'Native outer and compensated coordinates disagree')
            proj = F.linear((q-z0).flatten(1),residual)*alpha
            dst = totals[k]
            dst.update(dict(elements=z.numel(),outputs=target.numel(),groups=trial['byte'].numel(),
                            clipped_groups=int((trial['peak']>2688.).sum()),
                            subnormal_stored_groups=int(((trial['byte']>0)&(trial['byte']<8)).sum()),
                            underflow_nonzero_groups=int(((trial['peak']>0)&(trial['byte']==0)).sum()),
                            zero_input_groups=int((trial['peak']==0).sum()),
                            compensated_z_differences=int((z*mult!=z0).sum()),changed_decoded=int((q!=unit['q']).sum()),
                            activation_sse=sse(q-z0),projected_sse=sse(proj),output_sse=sse(out-target),
                            changed_output_words=int((out!=out0).sum())))
            for label,t in (('e4m3',trial['byte']),('e2m1_levels',trial['code']),('output_bf16',out.bfloat16())):
                digests[k][label].update(t.contiguous().view(torch.uint8).numpy())
            for region,mask in cells(unit,trial):
                b = buckets[k][region]
                mv = (q!=unit['q']) & mask[...,None]
                nonzero = int(mv.sum())
                if region in ('normal_both','zero_input'):
                    require(nonzero==0,'Invariance failure in '+region)
                if nonzero:
                    hybrid = torch.where(mask[...,None],q,unit['q'])
                    changed_out = rounded_output(hybrid,residual,alpha,bias,hidden,up)
                    isolated = sse(changed_out-target)-base_sse
                    displaced = sse(changed_out-out0)
                    changed_words = int((changed_out!=out0).sum())
                else:
                    isolated, displaced, changed_words = 0.,0.,0
                b.update(dict(groups=int(mask.sum()),changed_decoded=nonzero,changed_groups=int(mv.any(-1).sum()),
                    code_level_changes=int(((trial['code'].view(torch.int32)!=unit['code'].view(torch.int32)) & mask[...,None]).sum()),
                    activation_unit_sse=sse((unit['q']-z0)[mask]),activation_candidate_sse=sse((q-z0)[mask]),
                    hybrid_output_delta_sse=isolated,hybrid_output_move_sse=displaced,hybrid_changed_output_words=changed_words))
    result = {}
    for k in GRID:
        dst = totals[k]
        region = buckets[k]
        require(sum(b['groups'] for b in region.values())==dst['groups'] and
                sum(b['changed_decoded'] for b in region.values())==dst['changed_decoded'] and
                np.isclose(sum(b['activation_candidate_sse'] for b in region.values()),dst['activation_sse'],rtol=1e-12),
                'Bucket partition failure')
        delta = dst['output_sse']-totals[0]['output_sse']
        result[str(k)] = dict(**dst,output_delta_sse=delta,regimes={r:dict(v) for r,v in region.items()},
                nonadditive_output_delta_sse=delta-sum(b['hybrid_output_delta_sse'] for b in region.values()),
                sha256={n:h.hexdigest() for n,h in digests[k].items()})
    base = result['0']
    for f,den in [('activation','elements'),('projected','outputs'),('output','outputs')]:
        require(np.isclose(base[f+'_sse']/base[den],baseline['mse'][f]['stock'],rtol=5e-12,atol=1e-14),
                'Unit candidate disagrees with the independent existing measurement for '+f)
    require(base['changed_decoded']==base['changed_output_words']==0,'Unit is not identity')
    return result


def aggregate(cases):
    denominator = sum(row['0']['output_sse'] for row in cases)
    agg = {}
    for k in map(str,GRID):
        values = [row[k] for row in cases]
        totals = Counter()
        for r in values:
            totals.update({a:b for a,b in r.items() if isinstance(b,(int,float))})
        ratios = {f:sum(row[k][f+'_sse'] for row in cases)/sum(row['0'][f+'_sse'] for row in cases)
                  for f in ('activation','projected','output')}
        regs = {name:{f:sum(r['regimes'][name][f] for r in values) for f in values[0]['regimes'][name]} for name in REGIMES}
        agg[k] = dict(**totals,output_mse=totals['output_sse']/totals['outputs'],unit_output_sse=denominator,
                      ratio=ratios,regimes=regs)
    return agg


def run():
    from flux_dev_dyadic_path import check_path
    spec,source = plan()
    gate = check_path()
    rows,inputs = prior.captures()
    require([r['id'] for r in rows]==spec['prompts'],'Changed sampled prompts')
    params = {}
    for name in LAYERS:
        fp = source['layers'][name]['provenance']
        ix = torch.tensor(fp['selected_output_rows'])
        ph = read(prior.FLOOR/'results.json')['results'][name]['physical']
        weights,proof = prior.weights(name,ix,ph)
        require(proof==fp,'Different weights, smooth, alpha, or sampled teacher')
        alpha,smooth = weights[2],weights[-1]
        settings = gate['layers'][name]['settings']
        for k in GRID:
            setting = settings[str(k)]
            require(setting['alpha']==alpha*2.**k and
                    setting['logical_smooth_sha256']==prior.word_hash(smooth*2.**k) and
                    setting['runtime_alpha_fp32_sha256']==prior.word_hash(torch.tensor([alpha*2.**k])),
                    'Analytic matrix scaling differs from the actual installed layer')
        params[name] = weights
    evidence = dict(protocol=digest(OUT/'protocol.json'),dispatch=gate,code=prior.fingerprints(
        [Path(__file__),Path(check_path.__code__.co_filename),Path(prior.__file__),Path(round_e2m1.__code__.co_filename)]))
    freeze('implementation.json',evidence)
    summaries = {}
    for split in ('train','heldout'):
        if split=='heldout':
            selection = read(OUT/'selection.json')
            require(selection['train_sha256']==digest(OUT/'train.json'),'Different frozen train choice')
        records = {}
        sums = {}
        for name in LAYERS:
            records[name] = []
            for idx in spec['split_prompt_positions'][split]:
                base = source['layers'][name]['prompts'][idx]
                x = inputs[idx][name]
                require(prior.word_hash(x)==base['bf16_input_sha256'],'Different real BF16 observations')
                measured = prompt(x,params[name],base['measured'])
                records[name].append(dict(id=base['id'],input_sha256=base['bf16_input_sha256'],settings=measured))
            sums[name] = aggregate([v['settings'] for v in records[name]])
        freeze(split+'.json',dict(implementation=digest(OUT/'implementation.json'),rows=records,summary=sums))
        summaries[split] = sums
        if split=='train':
            winners = {n:min(GRID,key=lambda k:(sums[n][str(k)]['output_sse'],abs(k),k)) for n in LAYERS}
            freeze('selection.json',dict(train_sha256=digest(OUT/'train.json'),chosen_k=winners))
    decision = read(OUT/'selection.json')['chosen_k']
    full = {}
    for split,s in summaries.items():
        united = [s[n]['0'] for n in LAYERS]
        candidate = [s[n][str(decision[n])] for n in LAYERS]
        pool = {}
        for m in ('activation','projected','output'):
            name = m+'_sse'
            den = 'elements' if m=='activation' else 'outputs'
            n = sum(u[den] for u in united)
            a,b = sum(u[name] for u in united)/n,sum(c[name] for c in candidate)/n
            pool[m] = dict(unit_mse=a,chosen_mse=b,ratio=b/a)
        full[split] = pool
    freeze('result.json',dict(winner=decision,splits=full,sources={f:digest(OUT/f) for f in
            ('protocol.json','implementation.json','train.json','selection.json','heldout.json')},scope='Fixed teacher prefix; CPU local errors'))
    print(json.dumps(dict(selected=decision,pooled=full),indent=2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register',action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        plan() if args.register else run()
