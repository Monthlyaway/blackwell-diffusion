"""Authenticate the fitted packed UP, ordinary FID400 gate and common final cohort on CPU."""
from pathlib import Path
import sys

import numpy as np

from plot_sana_head_final import common_cohort
import sana_ff_up_confirm as measured
import sana_ff_up_fid as fit
import sana_ff_up_isolated as isolated
import sana_public_velocity_final5000 as shared
from sana_depth_confirm import verify_numbers

ROOT, PARENT, cap = fit.ROOT, fit.OUT, fit.cap
OUT = PARENT.parent/'ff_up_final5000_v1'
DESIGN = 'f665f447934a8cc5757ca7d6f06305c3ee8c22c0dc7c77dbccd345247e12990d'
MANIFEST = '8855ebb89b493ec9279582936b744c522e935e348972731733ea15778c6a6a2f'
INITIAL = '36da3c76d541c5d3bb5160f4feb6a1b2c4171be68175d6fd863f0bbe0291747d'
ARMS = ('stock','selected')
read, digest, require, freeze = fit.read, fit.digest, fit.require, cap.freeze


def rel(p):
    return str(p.resolve().relative_to(ROOT))


def prepare():
    require(digest(OUT/'design.md')==DESIGN and digest(PARENT/'protocol.json')==isolated.PROTOCOL,
            'Changed prospective design or native FF fit')
    parent = read(PARENT/'protocol.json')
    env = read(cap.PARENT)
    former = read(shared.OUT/'protocol.json')
    require(digest(shared.OUT/'protocol.json')=='4afdc272a11c18daa1e1647e6ab89d09a00ad2d6895dcc85f23e145c8a28b916',
            'Changed common protocol adapter')
    plan = {k:former[k] for k in ('panel','physical','reference_sha256','group_assignments_sha256','common_protocol_sha256',
            'stock_protocol_sha256','stock_decision_sha256','settings','gen_tf32','wheel','scorer','gpu')}
    require(plan['physical']['released']==parent['actual_native_release']==env['stock_transformer'] and
            plan['wheel']==parent['wheel']==env['wheel'] and plan['scorer']==env['scorer']==shared.study.policy()
            and plan['settings']==env['settings'] and plan['gen_tf32']==env['tf32'] and plan['panel']['manifest_sha256']==MANIFEST,
            'Different native release, sampler, precision, scorer or manifest')
    rows,_ = common_cohort(sys.modules[__name__],plan,shared.archived.public.COMMON)
    final_ids = cap.head.panels.identities(rows,[])
    for manifest in (cap.OUT/'train120.json',cap.midpoint.CONFIRM):
        cap.head.panels.no_overlap(final_ids,cap.head.panels.identities(read(manifest),[]),rel(manifest))
    selection = read(PARENT/'selection.json')
    winner,up = measured.selected_weight()
    source_paths = [Path(__file__).with_name(name) for name in ('sana_ff_up_final_gate.py','sana_ff_up_final5000.py',
                    'sana_ff_up_final_score.py','sana_ff_up_isolated.py','sana_ff_up_confirm.py','sana_ff_up_fid.py',
                    'sana_offset_confirm.py','pixart_kv_final5000.py','plot_sana_head_final.py',
                    'sana_public_bias_final5000.py','sana_exact_bias_final5000.py')]
    kernel_scope = cap.head.stock.OUT/'smoke.json'
    coverage = read(kernel_scope)
    require(coverage['status']=='passed' and coverage['calls']==20 and coverage['fp4_gemm_launches']==120
            and coverage['fp4_litela_launches']==20 and coverage['int4_gemm_launches']==0
            and env['native_projections']==160 and env['total_projections']==200, 'Different release kernel coverage')
    plan.update(design=DESIGN, protocol120=isolated.PROTOCOL, selection=digest(PARENT/'selection.json'),
                winner=winner, gain=selection['gains'][winner], selected_file=digest(PARENT/'selected_up.safetensors'),
                selected_words=cap.tensor_hash(up), key=fit.KEY, isolated=digest(PARENT/'isolated_capture120.json'),
                stage_sources={rel(p):digest(p) for p in source_paths}, scope_source=digest(kernel_scope),
                native_scope=dict(native_logical_projections_per_call=160,total_logical_projections_per_call=200,
                                  fp4_gemm_launches_per_profiled_call=120, fp4_litela_per_profiled_call=20,
                                  cross_attention_kv='BF16', rank=32, group=16),
                timing='Alternate stock/selected order by prompt parity on first 13 final rows, 3 warmups and 10 measured per arm.',
                allocation='Nonstock and selected FID400 < stock FID400 and selected/stock median latency <= 1.05.')
    freeze(OUT/'protocol.json',plan)
    return rows,plan


def verify_fit(plan):
    train,spec,mode = isolated.inputs()
    require(all(digest(ROOT/p)==h for p,h in spec['code'].items()), 'Changed generation, encoder, timestep or scoring source')
    require(digest(PARENT/'isolated_start.json')==INITIAL,'Different original nine captures')
    records = isolated.inventory(train,mode)
    require(read(PARENT/'isolated_capture120.json')==isolated.capture_receipt(train,mode,records)
            and plan['isolated']==digest(PARENT/'isolated_capture120.json'), 'Unbound physical stock traces')
    start = read(PARENT/'isolated_start.json')
    require(start['original_rows']=={r['id']:h for r,h in zip(train[:9],records[:9],strict=True)},'Lost original nine captures')
    selection = read(PARENT/'selection.json')
    stencil = read(PARENT/'stencil.json')
    require(stencil['protocol']==isolated.PROTOCOL and stencil['smoke']==digest(PARENT/'smoke.json')
            and selection['gains']==dict(fit.ARMS,**({'vertex':stencil['gain']} if stencil['vertex_distinct'] else {}))
            and all(stencil[k]==v for k,v in fit.vertex(stencil['scores']).items())
            and all(selection['pngs'][k]==stencil['images'][k] and selection['scores'][k]==stencil['scores'][k]
                    for k in fit.ARMS), 'Changed physical search grid, fit, or training image selection')
    base,positive = fit.weights()
    for arm,gain in selection['gains'].items():
        word = cap.tensor_hash(fit.physical(base,positive,gain))
        files = []
        for r,h in zip(train,records,strict=True):
            if arm=='stock':
                files.append(read(fit.paths(r)[2])['png'])
            else:
                receipt = read(PARENT/arm/(r['filename']+'.json'))
                sha = digest(fit.LOCAL/arm/(r['filename']+'.png'))
                require((receipt['protocol'],receipt['id'],receipt['weight'],receipt['stock'],receipt['png'])
                        ==(isolated.PROTOCOL,r['id'],word,h,sha),'Different packed source for a realized FID120 image')
                files.append(sha)
        require(files==selection['pngs'][arm],'Different fitted PNGs')
    env = read(cap.PARENT)
    active_assets = {p:h for p,h in env['bf16_and_shared_assets'].items() if '/transformer/' not in p}
    require(active_assets and all(digest(ROOT/p)==h for p,h in active_assets.items()),
            'Different VAE, scheduler or pipeline configuration')
    require(cap.head.stock.release_identity()==plan['physical']['released'] and cap.head.fit.cap.repeat.wheel()==plan['wheel'],
            'Released weight files or native binary differ')


def disposition(winner,scores,medians):
    if winner=='stock':
        return dict(promote=False,reason='stock_selected',delta400=None,ratio400=None)
    require(set(scores)==set(medians)==set(ARMS) and np.isfinite([*scores.values(),*medians.values()]).all()
            and min(medians.values())>0, 'Invalid ordinary FID400 or latency')
    delta = scores['selected']-scores['stock']
    ratio = medians['selected']/medians['stock']
    reason = 'fid400' if delta>=0 else 'latency400' if ratio>1.05 else 'advanced'
    return dict(promote=reason=='advanced',reason=reason,delta400=delta,ratio400=ratio)


def gate(plan,*,full):
    end = read(PARENT/'confirmation.json')
    identity = dict(protocol=isolated.PROTOCOL,selection=plan['selection'],winner=plan['winner'])
    require(all(end[k]==v for k,v in identity.items()),'400 decision changed its physical winner')
    if plan['winner']=='stock':
        require(end==dict(**identity,new_ordinary_pngs=0),'Unexpected confirmation allocation')
    else:
        require(end['new_ordinary_pngs']==800,'Missing paired ordinary 400 comparison')
        if full:
            validate_400(plan,end)
    if full:
        verify_fit(plan)
    choice = disposition(plan['winner'],end.get('scores'),end.get('median_seconds'))
    if plan['winner']!='stock':
        require(choice['promote']==end['promoted'] and choice['ratio400']==end['latency_ratio']
                and abs(choice['delta400']-end['delta'])<=1e-7,'Wrong original 400 gate')
    choice.update(protocol=digest(OUT/'protocol.json'),confirmation=digest(PARENT/'confirmation.json'),
                  **{k:plan[k] for k in ('selection','winner','selected_file','selected_words')})
    if full:
        freeze(OUT/'decision.json',choice)
    else:
        require(choice==read(OUT/'decision.json'),'Unverified final decision')
    return choice


def validate_400(plan,end):
    directory = PARENT/'confirm400'
    rows = read(cap.midpoint.CONFIRM)
    ids = [r['id'] for r in rows]
    run = digest(directory/'run.json')
    labels = measured.groups(rows)
    require(read(directory/'run.json')==dict(selection=plan['selection'],protocol=isolated.PROTOCOL,
            manifest=digest(cap.midpoint.CONFIRM),embeddings=cap.head.panels.embeddings(rows,encode=False),
            groups=cap.head.panels.group_receipt(rows),physical=plan['selected_file'])
            and run==end['run'] and end['clock']==digest(directory/'latency.json')
            and end['features']==digest(directory/'features.npz'), 'Unbound 400 source')
    with np.load(directory/'features.npz',allow_pickle=False) as f:
        require(set(f.files)=={'ids','groups','reference',*ARMS} and f['ids'].tolist()==ids and np.array_equal(f['groups'],labels)
                and all(f[k].shape==(400,2048) and f[k].dtype==np.float32 and np.isfinite(f[k]).all()
                for k in (*ARMS,'reference')), 'Different FID400 banks')
        result = measured.paired(dict(stock=f['stock'],offset=f['selected']),f['reference'],labels)
    verify_numbers({k:result[k] for k in ('delta','t95','deleted')},{k:end[k] for k in ('delta','t95','deleted')})
    verify_numbers(dict(stock=result['scores']['stock'],selected=result['scores']['offset']),end['scores'])
    timing = read(directory/'latency.json')
    require(timing['run']==run and timing['ids']==ids[:13],'Unbound 400 clocks')
    for arm in ARMS:
        secs,warm = timing['measured_seconds'][arm],timing['warmup_seconds'][arm]
        require(len(secs)==10 and len(warm)==3 and np.isfinite(secs+warm).all() and min(secs+warm)>0
                and np.median(secs)==end['median_seconds'][arm] and end['pngs'][arm][:13]==timing['pngs'][arm],
                'Invalid 400 times or timed PNGs')
        for i,(r,sha) in enumerate(zip(rows,end['pngs'][arm],strict=True)):
            expected = dict(run=run,id=r['id'],seed=r['seed'],arm=arm,order=list(ARMS if i%2==0 else ARMS[::-1]),png=sha)
            require(read(directory/arm/(r['filename']+'.json'))==expected and
                    digest(fit.LOCAL/'confirm400'/arm/(r['filename']+'.png'))==sha, 'Changed 400 image or receipt')
