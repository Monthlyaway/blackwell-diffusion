"""Independently recompute the terminal-offset step and three mixed image FD comparisons."""
from pathlib import Path

import numpy as np

from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from sana_offset_gradients import OUT, scalar
from verify_flux_prompt_gain import read, digest, require


def verify():
    final=read(OUT/'pilot_image_fd.json')
    pilot=read(OUT/'pilot.json')
    require(final['pilot']==digest(OUT/'pilot.json') and
            final['protocol']==digest(OUT/'pilot_render_protocol.json'),'Different frozen pilot')
    files=sorted((OUT/'gradients').glob('*.json'))
    gradient_rows={read(p)['id']:(p,read(p)) for p in files}
    require([digest(gradient_rows[k][0]) for k in pilot['ids']]==pilot['rows'],'Different calibration VJPs')
    g=np.stack([gradient_rows[k][1]['offset_gradient'] for k in pilot['ids']])
    total=g.sum(0)
    step=np.asarray(pilot['proposed_offset'])
    radius=pilot['budget']['radius']
    require(np.allclose(total,pilot['gradient'],atol=1e-12) and abs(np.mean(step**2)**.5-radius)<1e-10 and
            np.allclose(-step*np.linalg.norm(total),total*radius*np.sqrt(len(total)),atol=1e-12) and
            pilot['advance']==bool(g[:4].sum(0)@g[4:].sum(0)>0),'Frozen L2 step or trigger mismatch')
    anchor,real=scalar.reference_banks()
    ref=FixedReference(real)
    errors=[]
    for tag,r in final['scored'].items():
        split,execution=tag.split('_',1)
        with np.load(OUT/(tag+'_offset.npz'),allow_pickle=False) as f:
            require(digest(OUT/(tag+'_offset.npz'))==r['feature_sha256'],'Changed image features')
            with np.load(scalar.OUT/'features.npz',allow_pickle=False) as old:
                require(old[split+'_ids'].tolist()==f['ids'].tolist() and
                        np.array_equal(f['stock'],old[tag+'_stock']),'Different stock image bank')
            full={}
            for key,field in [('stock','stock'),('offset','features')]:
                x=np.vstack((anchor,f[field]))
                full[key]=ref.bind(x).fid(np.arange(len(x)))
                errors.append(abs(r[key]-full[key]))
            errors.append(abs((full['offset']-full['stock'])-r['delta']))
        require(len(r['image_hashes'])==len(set(r['image_hashes']))==8,'Expected eight real PNGs for each suffix arm')
        receipts=list((OUT/'pilot_png'/tag).glob('*.json'))
        require(len(receipts)==8 and {read(p)['png'] for p in receipts}==set(r['image_hashes'])
                and all(digest(p.with_suffix('.png'))==read(p)['png'] for p in receipts),'Changed rendered suffix PNG')
    require(max(errors)<1e-7,'Independent native suffix FD differs')
    result=dict(result=digest(OUT/'pilot_image_fd.json'),implementation=digest(Path(__file__)),
                scores_checked=6,paired_differences=3,physical_png_count=24,maximum_error=max(errors))
    store_result(OUT/'verification.json',result)
    print(result)


if __name__=='__main__':
    verify()
