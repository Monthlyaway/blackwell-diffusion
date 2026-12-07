"""Fit a native SANA per-prompt K/V switch by exact terminal-image FID."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from pixart_last_step_paired2000 import objhash
from sana_masked_kv_proposal import active_caption_tokens, cache_path
import sana_objective_comparison as comparison
from search_fid_features import digest, fid_terms
from search_gains import record

trial, parent = comparison.trial, comparison.PARENT
OUT = parent.parent/'token_policy_fid_v1'
FIXED = ('k4_v0','k2_v2')
QUANTILES = (.25,.5,.75)
read = trial.read


def register():
    selected = read(trial.OUT/'selection.json')
    if (selected['roles']['five_fid'],selected['roles']['local']) != FIXED:
        raise ValueError('This policy compares the two distinct frozen optimizers')
    protocol = OUT/'design.json'
    if not protocol.exists() and ((trial.OUT/'confirmation.json').exists() or (OUT/'selection.json').exists()):
        raise ValueError('Register before the local selection has its FID400')
    spec = dict(source=digest(Path(__file__)), parent_selection=digest(trial.OUT/'selection.json'),
        parent_confirm=digest(parent/'confirmation.json'), calibration=digest(parent/'calibration_receipt.json'),
        fit_manifest=digest(parent/'search128.json'), check_manifest=digest(parent/'confirm400.json'),
        physical={k:selected['physical'][r] for k,r in zip(FIXED,('five_fid','local'),strict=True)},
        setting='Ordinary NVFP4 1024 px, 20 steps, 40 K/V factors available in each of two native packed states; same 200 native layers.',
        observation='In the 128 training prompts, valid positive-caption length spans 3 to 300. Spearman correlation '
        'with the K-only versus SVD32 terminal-feature L2 change is 0.178. This measures magnitude, not the sign of FID change.',
        fit='Measure two constants then both directions for each cutoff at observed length quartiles (nearest value). '
        'Choose smallest exact FID128 of bank assembled by selecting the physically generated final image for each prompt. '
        'Threshold only sees positive-text mask. Ties retain first option, constant for equal scores. No new images or reference-aware inference.',
        check='Reconstruct exactly the frozen route on the 400 ordinary matched trajectories from both configurations. '
        'Report paired FID400 against both constants, selecting neither thresholds nor orientation on these 400. '
        'The aggregate K-only and SVD32 FID400 were known when the study was proposed. This is development validation. '
        'Only a mixed policy outperforming both physical endpoints on these 400 is eligible for fresh ordinary confirmation and live latency. '
        'A mixed policy has no latency measurement until the mask decision and packed-factor switch are included in a timed generator call.')
    record(protocol,spec,immutable=True)


def lengths(rows, encoder):
    values = []
    for r in rows:
        cached = torch.load(cache_path(r),map_location='cpu',weights_only=True)
        _, counts = active_caption_tokens(cached,r,encoder)
        values.append(counts[1])
    return np.asarray(values)


def policy_mask(rule, counts):
    if rule['short'] == rule['long']:
        return np.full(len(counts),rule['short']==FIXED[0],dtype=bool)
    take_short = counts<=rule['max_short_tokens']
    return take_short if rule['short']==FIXED[0] else ~take_short


def training():
    design = read(OUT/'design.json')
    rows = read(parent/'search128.json')
    bank_hash = read(parent/'selection.json')['reports']['probes']['feature_sha256']
    ids=[r['id'] for r in rows]
    folder=parent/'probes128/features'
    x,y,real=(comparison.matched(folder/(n+'.npz'),bank_hash[n],ids) for n in (*FIXED,'reference'))
    counts=lengths(rows,read(parent/'fid_implementation.json')['encoder_sha256'])
    cutoffs=sorted(set(int(k) for k in np.quantile(counts,QUANTILES,method='nearest')))
    rules=[dict(short=n,long=n,max_short_tokens=None) for n in FIXED]
    for cutoff in cutoffs:
        for a,b in (FIXED,FIXED[::-1]):
            rules.append(dict(short=a,long=b,max_short_tokens=cutoff))
    scored=[]
    for rule in rules:
        mask=policy_mask(rule,counts)
        v=fid_terms(np.where(mask[:,None],x,y),real)
        scored.append(dict(rule=rule,fid=v['fid'],k_only_count=int(mask.sum()),mask_sha256=objhash(mask.tolist())))
    if (design['fit_manifest'] != digest(parent/'search128.json') or
        any(abs(e['fid']-read(trial.OUT/'selection.json')['five_probe_fid128'][a])>1e-7 for a,e in zip(FIXED,scored[:2],strict=True))):
        raise ValueError('Frozen training endpoints failed to reproduce')
    selected=min(range(len(rules)),key=lambda i:scored[i]['fid'])
    out=dict(design_sha256=digest(OUT/'design.json'),score_sha256={k:bank_hash[k] for k in (*FIXED,'reference')},
             counts=counts.tolist(),cutoffs=cutoffs,candidates=scored,winner=selected,rule=rules[selected],
             incremental_generated_images=0,required_existing_images=len(rows)*2,
             length_vs_endpoint_feature_l2_spearman=float(spearmanr(counts,np.linalg.norm(x-y,axis=1)).statistic))
    record(OUT/'selection.json',out,immutable=True)
    return out


def validation():
    chosen=training()
    end=read(trial.OUT/'completion.json')
    observation=read(trial.OUT/'confirmation.json')
    if end['confirmation_sha256']!=digest(trial.OUT/'confirmation.json') or end['status']!='measured':
        raise ValueError('Missing completed local and FID-supervised controls')
    rows=read(parent/'confirm400.json')
    ids=[r['id'] for r in rows]
    paths=observation['features']
    banks=[comparison.matched(trial.parent.ROOT/paths[role]['feature'],paths[role]['sha256'],ids) for role in ('five_fid','local')]
    real=comparison.matched(parent/'confirm400/features/reference.npz',read(parent/'confirmation.json')['feature_sha256']['reference'],ids)
    mask=policy_mask(chosen['rule'],lengths(rows,read(parent/'fid_implementation.json')['encoder_sha256']))
    scores={a:fid_terms(x,real)['fid'] for a,x in zip(FIXED,banks,strict=True)}
    expected=dict(zip(FIXED,[observation['scores'][k]['fid'] for k in ('five_fid','local')],strict=True))
    if any(abs(scores[k]-expected[k])>1e-7 for k in scores):
        raise ValueError('Changed physical endpoints')
    routed=np.where(mask[:,None],*banks)
    scores['selected']=fid_terms(routed,real)['fid']
    groups=trial.parent.groups(rows)
    differences={}
    for a,ref in zip(FIXED,banks,strict=True):
        paired=trial.parent.paired_estimates(routed,ref,real,groups)
        delta=paired['full']['delta']['fid']
        if abs(delta-scores['selected']+scores[a])>1e-7:
            raise ValueError('Inconsistent paired FID difference')
        differences[a]=dict(delta=delta,approximate_t95=paired['intervals']['fid']['approximate_t95'])
    mixed=bool(mask.any() and not mask.all())
    advance=bool(mixed and scores['selected']<min(scores[a] for a in FIXED))
    record(OUT/'development400.json',dict(selection_sha256=digest(OUT/'selection.json'),
           source_completion_sha256=digest(trial.OUT/'completion.json'),manifest_sha256=digest(parent/'confirm400.json'),
           sources=paths,mask_sha256=objhash(mask.tolist()),k_only_count=int(mask.sum()),mixed=mixed,
           scores=scores,selected_minus_endpoints=differences,advance=advance,incremental_generated_images=0),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','fit','check'))
    stage=parser.parse_args().stage
    register()
    if stage=='fit':
        training()
    if stage=='check':
        validation()
