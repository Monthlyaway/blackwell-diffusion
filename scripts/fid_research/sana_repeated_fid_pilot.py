"""Replay the historical SANA FID80 original and repeat on their shared physical arms."""
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')

import numpy as np

from atomic_metadata import atomic_write_text
import pixart_kv_fid_search as kv
from pixart_reround_fid import verify_values
from sana_repeated_fid_math import score_passes

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT/'results/sana/public_bias_fid_v1'
OUT = ROOT/'results/reports/repeated_fid_moments_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sealed(path, marker):
    digest = kv.digest(path)
    require(marker.read_text()==f'{digest}  {path.relative_to(ROOT)}\n','Stale pilot source seal '+str(marker))
    return digest


def pilot():
    first, repeat = PARENT/'search80', PARENT/'repeat80'
    source_sha = sealed(PARENT/'selection.json',PARENT/'search_verified.sha256')
    end_sha = sealed(repeat/'completion.json',repeat/'verified.sha256')
    design, selection = [kv.read(PARENT/file) for file in ('protocol.json','selection.json')]
    spec, end, results = [kv.read(repeat/file) for file in ('protocol.json','completion.json','results.json')]
    registration = kv.read(OUT/'protocol.json')
    ex1, ex2 = [kv.read(d/'execution.json') for d in (first,repeat)]
    run1,run2 = [kv.digest(d/'execution.json') for d in (first,repeat)]
    old, new = selection['ordinary'], results['ordinary']
    require(selection['protocol_sha256']==ex1['protocol_sha256']==kv.digest(PARENT/'protocol.json') and
            ex2['protocol_sha256']==kv.digest(repeat/'protocol.json') and
            end['status']=='measured' and end['n']==80 and end['new_images']==160 and
            end['results_sha256']==kv.digest(repeat/'results.json') and
            end['source_selection_sha256']==spec['source_selection_sha256']==results['source_selection_sha256']==source_sha and
            run1==ex2['source_run']==spec['source_run']==old['run']==results['source_run'] and
            run2==new['run']==results['run']==end['run'] and run1!=run2,
            'Unmatched original and repeat FID80 sessions')
    verify_values(old,spec['source_ordinary'])
    rows = kv.read(PARENT/'search80.json')
    require(len(rows)==len({r['id'] for r in rows})==len({r['seed'] for r in rows})==80 and
            kv.objhash(rows)==design['ordered_rows_sha256']['search']==ex1['ordered_rows_sha256']==spec['ordered_rows_sha256']
            and kv.digest(PARENT/'search80.json')==design['search_manifest_sha256']==spec['manifest_sha256'],
            'Different historical prompt or seed panel')
    arms=[a for a in design['tie_order'] if a in spec['physical']]
    require(ex1['arms']==design['tie_order'] and arms==spec['arms']==['stock','early'] and
            ex1['physical']==design['physical'] and {a:ex1['physical'][a] for a in arms}==spec['physical']==ex2['physical'] and
            selection['selected']=='early' and selection['physical']==spec['physical']['early'] and
            spec['source_export_sha256']==selection['packed_biases_sha256']==kv.digest(PARENT/'selected_biases.safetensors'),
            'Different physical candidate or frozen bias overlay')
    require(spec['binding']==design['binding']['search']==ex2['binding'] and
            all(ex1[k]==v for k,v in spec['binding'].items()) and
            design['settings']==spec['settings'] and design['gen_tf32']==spec['gen_tf32'] and
            design['scorer']==spec['scorer']==ex1['scorer']==registration['scorer'],
            'Different generator, prompts, real images or CleanFID scorer')
    # No deployment is passed: measure authenticates all PNGs, session receipts and saved Inception matrices on CPU.
    x1,proof1=kv.measure(first,rows,ex1['arms'],run1,spec['scorer'])
    x2,proof2=kv.measure(repeat,rows,arms,run2,spec['scorer'])
    verify_values(old,proof1)
    verify_values(new,proof2)
    require(np.array_equal(x1['reference'],x2['reference']) and
            ex2['reference_sha256']==old['feature_sha256']['reference'],
            'Different empirical reference feature matrices')
    scores={}
    for arm in arms:
        scores[arm]=score_passes(x1[arm],x2[arm],x1['reference'])
        expected=[results['fids'][p][arm] for p in ('first','repeat')]
        require(np.allclose(scores[arm]['pass_fids'],expected,rtol=0,atol=1e-7),'Ordinary FID80 no longer reproduces')
    choices={key:min(arms,key=lambda a:scores[a][key]) for key in ('mean_fid','moment_fid')}
    paths=[PARENT/f for f in ('protocol.json','search80.json','search80/execution.json','selection.json','search_verified.sha256',
                              'selected_biases.safetensors')]
    paths.extend(repeat/f for f in ('protocol.json','execution.json','results.json','completion.json','verified.sha256'))
    return dict(status='measured',model=spec['model'],n=80,sessions=['search80','repeat80'],settings=spec['settings'],
                gen_tf32=spec['gen_tf32'],binding=spec['binding'],scorer=spec['scorer'],arm_order=arms,
                physical=spec['physical'],scores=scores,choices=choices,
                early_minus_stock={k:scores['early'][k]-scores['stock'][k] for k in ('mean_fid','moment_fid','jensen_gap')},
                source_selection_sha256=source_sha,source_repeat_sha256=end_sha,protocol_sha256=kv.digest(OUT/'protocol.json'),
                sources={str(p.relative_to(ROOT)):kv.digest(p) for p in paths},
                ordered_rows_sha256=spec['ordered_rows_sha256'],reference_arrays_identical=True,
                feature_sha256={p:{k:proof['feature_sha256'][k] for k in ['reference',*arms]}
                                for p,proof in [('search80',proof1),('repeat80',proof2)]},
                ordered_receipts_sha256=[p['ordered_receipts_sha256'] for p in (proof1,proof2)],
                arm_order_sha256=[p['order_sha256'] for p in (proof1,proof2)],
                interpretation='Historical paired feasibility on the two settings repeated after original four-way selection. '
                               'Both passes use identical prompts, seeds and real features. Each ordinary FID uses 80 generated images. '
                               'The two-pass estimators reuse the prompt panel.')


if __name__=='__main__':
    value=pilot()
    dest=OUT/'pilot.json'
    if dest.exists():
        verify_values(kv.read(dest),value)
    else:
        atomic_write_text(dest,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'scores':value['scores'],'choices':value['choices'],'early_minus_stock':value['early_minus_stock']},indent=2))
