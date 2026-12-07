"""Attribute the standard held-out FID change of one terminal update on native and BF16 SANA."""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pixart_kv_confirm_attribution import integrate
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
import sana_mjhq_channel_holdout as study
from verify_deployment_table import gaussian_fid


ROOT = study.ROOT
PARENT = study.OUT
OUT = PARENT.parent / 'channel_feature_attribution_v1'


def covariance_and_mean(start, end, real):
    total, integration = integrate(start, end, real)
    displacement = end-start
    n = len(real)
    # Integral of the analytic squared-mean-distance gradient along the same straight feature path.
    mean = displacement@(start.mean(0)+end.mean(0)-2*real.mean(0))/n
    cov = total-mean
    direct = gaussian_fid(end,real)-gaussian_fid(start,real)
    study.require(abs(float(total.sum())-direct)<1e-5, 'Feature attribution does not recover measured FID')
    return dict(total=total, mean=mean, covariance=cov, displacement=np.linalg.norm(displacement,axis=1)), integration


def run():
    end=PARENT/'holdout_completion.json'
    outcome=PARENT/'holdout_result.json'
    marker=PARENT/'holdout.verified.sha256'
    study.require(marker.read_text().split()==[study.digest(end),str(end.relative_to(ROOT))] and
                  study.read(end)['result_sha256']==study.digest(outcome), 'Different verified four-deployment study')
    full=study.read(outcome)
    rows=study.read(ROOT/study.read(PARENT/'holdout_protocol.json')['manifest'])
    categories=np.array([r['category'] for r in rows])
    ids=np.array([r['id'] for r in rows])
    images={}
    for arm,h in full['ordinary']['feature_sha256'].items():
        p=PARENT/'confirm/features'/(arm+'.npz')
        study.require(study.digest(p)==h,'Changed physical images or features')
        with np.load(p,allow_pickle=False) as f:
            study.require(np.array_equal(f['ids'],ids),'Different prompt ordering')
            images[arm]=f['features'].astype(float)
    real=images.pop('reference')
    study.require(len(rows)==400 and sorted(np.unique(categories,return_counts=True)[1])==[40]*10,'Wrong MJHQ cohort')
    details,integrals={},{}
    displacements=[]
    for precision in ('native','bf16'):
        a,b=[images[precision+'_'+k] for k in ('stock','selected')]
        displacements.append(b-a)
        details[precision],integrals[precision]=covariance_and_mean(a,b,real)
        actual=details[precision]['total'].sum()
        study.require(abs(actual-full['contrasts'][precision+'_selected_minus_stock']['value'])<1e-5,'Wrong arm contrast')
    d1,d2=displacements
    inner=np.einsum('ij,ij->i',d1,d2)
    denominator=details['native']['displacement']*details['bf16']['displacement']
    defined=denominator>0
    cos=np.divide(inner,denominator,out=np.zeros_like(inner),where=defined)
    def summary(name):
        a,b=(details[k][name] for k in ('native','bf16'))
        return dict(native_sum=float(a.sum()),bf16_sum=float(b.sum()),
                    native_absolute_sum=float(np.abs(a).sum()),bf16_absolute_sum=float(np.abs(b).sum()),
                    spearman=float(spearmanr(a,b).statistic),same_sign=int((np.sign(a)==np.sign(b)).sum()))
    report={n:summary(n) for n in ('total','mean','covariance','displacement')}
    by_category={str(c):{k:{n:float(v[categories==c].sum()) for n,v in bank.items() if n!='displacement'}
                          for k,bank in details.items()} for c in np.unique(categories)}
    OUT.mkdir(exist_ok=True)
    data=OUT/'rows.npz'
    save_bank(data, ids=ids, category=categories, displacement_cosine=cos, cosine_defined=defined,
              **{k+'_'+n:v for k,bank in details.items() for n,v in bank.items()})
    store_result(OUT/'result.json',dict(holdout=study.digest(end),source_sha256=study.digest(outcome),
            implementation=study.digest(Path(__file__)),integration_source=study.digest(Path(integrate.__code__.co_filename)),
            rows_sha256=study.digest(data), category_sums=by_category, integrals=integrals, comparison=report,
            median_displacement={k:float(np.median(v['displacement'])) for k,v in details.items()},
            median_displacement_cosine=float(np.median(cos[defined])),positive_inner_products=int((inner>0).sum()),
            defined_displacement_cosines=int(defined.sum())))


if __name__=='__main__':
    run()
