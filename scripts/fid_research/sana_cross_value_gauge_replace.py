"""Registered follow-up distinguishing replacement of a public smoother from stacking two smoothers."""
import argparse
from copy import copy
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

import sana_cross_value_gauge as base

OUT,ROOT,stock,prior=base.OUT,base.ROOT,base.stock,base.prior
require,digest,read=base.require,base.digest,base.read
ARMS=['unit_no_smooth','public_s_fold','public_s_repack','official_d_replace']


def register():
    before=OUT/'measurements.json'
    require(digest(before)=='7cced8207cf4b4813aa29e2878536c367d16aae6013bd9804f4846888fe2248f','Different completed first diagnostic')
    spec=dict(parent_measurements_sha256=digest(before),code_sha256=digest(Path(__file__).resolve()),
        parent_protocol_sha256=digest(OUT/'protocol.json'),parent_execution_sha256=digest(OUT/'execution.json'),arms=ARMS,
        motivation='After observing the initial stacked-gain failure and high release-gain vs public inverse-smooth correlation, directly replace public activation normalization. This is exploratory reuse of the same captures.',
        arms_definition='All four paths set native runtime smooth to 1. unit_no_smooth repacks with unit V. public_s_fold absorbs 1/public_s into V and divides rank-down columns by that gain, retaining public main codes. public_s_repack requantizes for the same absorbed public gain. official_d_replace uses the fitted official INT4 d as sole V gain and repacks the main residual. Original public row outer and rank-up shared.',
        metrics='Same frozen K/V construction, real rows, teacher BF16 targets, fixed-attention replay and error decomposition as initial measurements. Reference public, stacked d, and stock repack are sealed in parent. No parameter selection or GPU allocation.')
    require((OUT/'replacement_protocol.json').exists() or not (OUT/'replacement.json').exists(),'Late registration')
    stock.freeze(OUT/'replacement_protocol.json',spec)


def evaluate(check):
    register()
    base.register()
    parent=read(OUT/'measurements.json')
    source=read(prior.SOURCE)
    def bound(p):
        require(digest(p)==source['source_sha256'][str(p.relative_to(ROOT))],'Different real capture')
    with safe_open(base.audit.fp4.LOCAL_MODEL,framework='pt') as teacher,safe_open(base.audit.release.DIRECTORY/base.audit.release.WEIGHT,framework='pt') as official,safe_open(base.audit.fp4.MODELDIR/'transformer_blocks.safetensors',framework='pt') as public:
        sets=prior.load_sets(teacher,source,bound)
        rows=[]
        for i,reference in enumerate(parent['blocks']):
            stem=f'transformer_blocks.{i}.'
            fp=prior.response.PackedProjection(public,stem+'cross_attn.out_proj')
            unit=copy(fp)
            unit.smooth=base.packed_smooth(torch.ones_like(fp.smooth).bfloat16())
            w,b=[teacher.get_tensor(stem+'attn2.to_out.0.'+k) for k in ('weight','bias')]
            vt,bt=[teacher.get_tensor(stem+'attn2.to_v.'+k) for k in ('weight','bias')]
            kt,kb=[teacher.get_tensor(stem+'attn2.to_k.'+k) for k in ('weight','bias')]
            qs=[teacher.get_tensor(stem+'attn2.to_q.'+k) for k in ('weight','bias')]
            v=official.get_tensor(stem+'cross_attn.kv_linear.weight').chunk(2)[1]
            d=(v.float()*vt.float()).sum(1)/vt.float().square().sum(1)
            public_gain=fp.smooth.reciprocal()
            folded=copy(unit)
            folded.down=base.packed_down((fp.down.float()/public_gain).bfloat16())
            methods={'unit_no_smooth':(base.make_repack(unit,w,unit.smooth),unit.smooth),
                     'public_s_fold':(folded,public_gain),'public_s_repack':(base.make_repack(unit,w,public_gain),public_gain),
                     'official_d_replace':(base.make_repack(unit,w,d),d)}
            weights, matrices={},{}
            for arm,(p,gain) in methods.items():
                weights[arm],matrices[arm]=base.weight_stats(p,w,gain)
            splits={}
            for split,data in zip(base.SPLITS,sets,strict=True):
                x=base.select_tokens(prior.load_capture(data,stem+'attn2.to_out.0',bound)['x'])
                q=F.linear(base.select_tokens(prior.load_capture(data,stem+'attn2.to_q',bound)['x']),*qs)
                _,_,_,cap,spans=data
                attn={}
                for name,gain in [('unit',unit.smooth),('public',public_gain),('official',d)]:
                    attn[name]=base.attention(q,cap,spans,kt,kb,(vt.float()*gain[:,None]).bfloat16(),(bt.float()*gain).bfloat16())
                target=F.linear(x,w,b)
                peer=F.linear(attn['unit'],w,b)
                public_pred=fp(x)
                require(base.normsq(public_pred)==reference['splits'][split]['public']['public_ss'] and
                        base.normsq(target)==reference['splits'][split]['public']['teacher_ss'],'New controls use different rows')
                splits[split]={}
                for arm,(p,gain) in methods.items():
                    raw=attn['unit' if arm=='unit_no_smooth' else 'official' if arm=='official_d_replace' else 'public']
                    stats,pred=base.measurements(p,w,b,gain,x,raw,target,peer,matrices[arm])
                    stats['vs_public_ss']=base.normsq(pred.float()-public_pred.float())
                    stats['public_ss']=base.normsq(public_pred)
                    splits[split][arm]=stats
            rows.append(dict(block=i,splits=splits,weights=weights))
            print('Replacement block',i,flush=True)
    summary={}
    for split in base.SPLITS:
        summary[split]={}
        for arm in ARMS:
            items=[r['splits'][split][arm] for r in rows]
            total={k:sum(x[k] for x in items) for k in items[0]}
            scores={k.replace('_ss','_rel_l2'):(total[k]/total['teacher_ss'])**.5
                    for k in ('total_ss','weight_ss','act_ss','arithmetic_ss')}
            scores['fixed_attention_rel_l2']=(total['fixed_attention_ss']/total['fixed_teacher_ss'])**.5
            scores['delta_vs_public_rel_l2']=(total['vs_public_ss']/total['public_ss'])**.5
            scores['better_than_original_public_blocks']=sum(r['total_ss']<p['splits'][split]['public']['total_ss'] for r,p in zip(items,parent['blocks'],strict=True))
            scores['better_than_public_s_repack_blocks']=sum(r['total_ss']<p['splits'][split]['public_s_repack']['total_ss'] for r,p in zip(items,rows,strict=True))
            summary[split][arm]=scores
    require(not check or (OUT/'replacement.json').is_file(),'Missing frozen supplemental result')
    stock.freeze(OUT/'replacement.json',dict(status='exploratory_cpu_projection',registration_sha256=digest(OUT/'replacement_protocol.json'),summary=summary,blocks=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','run','verify'))
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if a.stage=='prepare':
            register()
        else:
            evaluate(a.stage=='verify')
