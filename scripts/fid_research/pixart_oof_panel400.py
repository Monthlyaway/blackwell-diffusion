"""Reserve an untouched PixArt deployment cohort for the two-fold FID step rule."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_next_round_data import lexical
from blackwell_quant.runtime import ROOT
from confirm_pixart_terminal import policy
from pixart_fid_kid_panel400 import PANELS, OUT as DIRECT
from pixart_large_real_fit import OUT as FULL, PARENT
from pixart_last_step_fit import CONFIG, draw, read
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record
from pixart_tied_scale_panel400 import OUT as SCALES

FIT=PARENT.parent/'large_real_oof_fid_step_v1'
OUT=PARENT.parent/'oof_step_ordinary400_v1'
SEED='pixart-cross-fitted-FID400-independent-order-v1'


def register():
    first=read(DIRECT/'protocol.json')['design']
    registry=read(PANELS/'protocol.json')
    excluded={**first['excluded'],str((DIRECT/'manifest.json').relative_to(ROOT)):first['manifest_sha256'],
              str((SCALES/'manifest.json').relative_to(ROOT)):read(SCALES/'protocol.json')['design']['manifest_sha256']}
    ids,text=set(),set()
    for rel,h in excluded.items():
        path=ROOT/rel
        if digest(path)!=h:
            raise ValueError('Registered exclusion changed: '+rel)
        rows=read(path)
        ids.update(r['id'] for r in rows)
        text.update(lexical(r['prompt']) for r in rows)
    pool=PANELS/'verification2000.json'
    if registry['panels']['verification2000']!={'n':2000,'sha256':digest(pool)}:
        raise ValueError('Wrong verification population')
    rest=[r for r in read(pool) if r['id'] not in ids and lexical(r['prompt']) not in text]
    if (len(rest)!=400 or sorted(Counter(r['category'] for r in rest).values())!=[40]*10
            or len({r['id'] for r in rest})!=400 or len({lexical(r['prompt']) for r in rest})!=400):
        raise ValueError('Expected 400 disjoint unused verification prompts')
    rows=[rest[i] for i in draw(rest,SEED,40)]
    labels=groups(rows)
    if any(sorted(Counter(r['category'] for r,l in zip(rows,labels,strict=True) if l==g).values())!=[4]*10 for g in range(10)):
        raise ValueError('Unbalanced paired uncertainty groups')
    train=read(FIT/'design.json')['design']
    parent=read(FULL/'design.json')['design']
    spec=dict(model='PixArt-Sigma',settings=parent['settings'],training_fit_sha256=digest(FIT/'design.json'),
        old_training_sha256=digest(FULL/'design.json'),old_fit_lock_sha256=digest(FULL/'fit_selection.json'),
        selection_rule=train['selection'],full_refit_rule=train['refit'],original_up_sha256=parent['original_up_sha256'],
        pool_sha256=digest(pool),exclusions=excluded,ids_sha256=objhash([r['id'] for r in rows]),
        group_sha256=objhash(labels.tolist()),native_config_sha256=digest(CONFIG),scoring=policy(),
        arms=['svd32','training_minimum','cross_fitted_step'], unique='Deduplicate identical physical BF16 up bytes.',
        evaluation='Run every unique ordinary deployed weight on each of these 400 prompt/seed pairs regardless '
                   'of training or development FID. Keep rank32 native FP4 and switch only on denoising call 20. '
                   'Compare the cross-fitted selection minus the training-minimum selection as the primary '
                   'standard clean FID400 contrast. Report both versus SVD32, including aliases, and ten '
                   'balanced paired delete-group t(9) intervals. No use of these rows to choose weights.',
        timing='Same ordinary native render for quality and timing with cached embeddings, excluding PNG write. '
               'Independently interleave unique arms over three warmups and ten timed prompts. Report each median.',
        scope='The older 800-image panel, the FID/KID 400, and the reserved tied-scale 400 are excluded. '
              'Other prospective 2000-image PixArt studies share the population. Prior FID/KID results motivated '
              'the cross-fitting study. No outcome from this 400 prompted its registration.',
        program_sha256=digest(Path(__file__)))
    path=OUT/'protocol.json'
    if not path.exists() and any((FIT/k).exists() for k in ('gradients','folds','fit_selection.json','selection.json','oof_selection.json')):
        raise ValueError('Register before training the two fold-specific optimizers')
    record(OUT/'manifest.json',rows,immutable=True)
    spec['manifest_sha256']=digest(OUT/'manifest.json')
    if path.exists():
        if read(path)['design']!=spec: raise ValueError('Locked out-of-fold confirmation changed')
    else:
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,labels,spec


if __name__=='__main__':
    register()
