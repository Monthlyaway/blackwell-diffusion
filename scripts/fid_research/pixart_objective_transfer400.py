"""Check whether the training distribution losses themselves transfer to independent ordinary and paired images."""
from pathlib import Path

import numpy as np
from scipy.stats import t

from confirm_pixart_terminal import policy, verified_bank
from cubic_kid import CubicKID
from pixart_fid_kid_panel400 import OUT
from pixart_large_real_fit import CACHE, REAL, real_bank
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record
from search_fid_features import fid_terms


def measures(x, target, kid):
    terms=fid_terms(x,target)
    return {k:terms[k] for k in ('fid','mean_squared_distance','covariance_distance')} | {'kid':kid.score(x)}


def interval(center, deleted):
    vals=np.asarray(deleted)
    se=float(np.sqrt((len(vals)-1)/len(vals)*np.square(vals-vals.mean()).sum()))
    radius=float(t.ppf(.975,len(vals)-1)*se)
    return dict(delta=center,se=se,approximate_t95=[center-radius,center+radius])


def main():
    rows, score, end = [read(OUT/f) for f in ('manifest.json','fid.json','completion.json')]
    protocol=read(OUT/'protocol.json')['design']
    labels=groups(rows)
    if (end['status']!='measured' or end['fid_sha256']!=digest(OUT/'fid.json') or score['run']!=end['run']
            or objhash(labels.tolist())!=protocol['delete_labels_sha256'] or digest(CACHE)!=protocol['real_feature_sha256']):
        raise ValueError('Need the completed registered endpoint and original training reference')
    matrices={}
    for key,sha in score['feature_sha256'].items():
        path=OUT/'features'/(key+'.npz')
        files=([Path(r['reference_image']) for r in rows] if key=='reference'
               else [OUT/key/(r['filename']+'.png') for r in rows])
        if digest(path)!=sha:
            raise ValueError('Changed feature bank for '+key)
        matrices[key]=verified_bank(path,rows,files,dict(**policy(),source=key,run=end['run'],
                                           ordered_receipts_sha256=score['ordered_receipts_sha256']))
    ref=matrices.pop('reference')
    large=real_bank(read(REAL/'manifest.json'))
    fixed=CubicKID(large)
    observed,contrast={},{}
    for refname in ('matched','training_real2500'):
        full={}
        deleted=[]
        for group in [-1,*range(10)]:
            kept=labels!=group
            target=ref[kept] if refname=='matched' else large
            metric=CubicKID(target) if refname=='matched' else fixed
            cell={k:measures(x[kept],target,metric) for k,x in matrices.items()}
            if group==-1:
                full=cell
            else:
                deleted.append(cell)
        observed[refname]=full
        stats={}
        for key, canonical in score['contrasts'].items():
            a,b=canonical['candidate'],canonical['control']
            stats[key]={k:interval(full[a][k]-full[b][k],[d[a][k]-d[b][k] for d in deleted]) for k in full[a]}
            if refname=='matched' and (abs(stats[key]['fid']['delta']-canonical['delta'])>1.e-7
                    or not np.allclose(stats[key]['fid']['approximate_t95'],canonical['approximate_t95'],atol=1.e-7,rtol=0)):
                raise ValueError('Matched standard FID does not reproduce the registered contrast')
        contrast[refname]=stats
    record(OUT/'objective_transfer.json',dict(completion_sha256=digest(OUT/'completion.json'),
        source_sha256=digest(Path(__file__)),training_real_sha256=digest(CACHE),observed=observed,contrasts=contrast,
        scope='Post-confirmation. All six frozen arms are evaluated on the 400 independent prompts, first '
              'with their 400 matched references and then with the 2500 real features used by both training losses. '
              'Clean FID, its mean and covariance components, and the unbiased unscaled cubic KID all use the '
              'same generated features. Ten balanced delete groups remove paired generated rows and, for the '
              'matched reference only, their reference rows. Intervals condition on the realized diffusion '
              'seeds and fixed reference bank. These auxiliary metrics do not select a weight.'),immutable=True)


if __name__=='__main__':
    main()
