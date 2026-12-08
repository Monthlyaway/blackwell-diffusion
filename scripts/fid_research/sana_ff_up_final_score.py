"""Authenticate ordinary SANA images and compare the frozen native FF-UP winner on common MJHQ5000."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image
from safetensors.torch import load_file

from compare_flux_supervisors import read_feature
from flux_final5000 import MANIFEST
from pixart_kv_fid_search import orders
from pixart_last_step_paired2000 import groups, objhash
import sana_ff_up_fid as fit
import sana_ff_up_final_gate as gate
from sana_masked_kv_final5000 import estimates
import sana_public_bias_final5000 as donor
from search_fid_features import cache_features
from verify_deployment_table import gaussian_fid

ROOT, read, require, digest = fit.ROOT, fit.read, fit.require, fit.digest
OUT = ROOT/'results/sana/ff_up_final5000_v1'
MANIFEST_SHA = '8855ebb89b493ec9279582936b744c522e935e348972731733ea15778c6a6a2f'
ARMS = ('stock', 'selected')


def open_gate(plan):
    """The final bank may only be opened after ordinary FID400 and timing are signed."""
    choice = gate.gate(plan,full=False)
    require(choice['promote'] is True and read(OUT/'protocol.json') == plan, 'Final FID400 gate is closed or unbound')
    path = fit.OUT/'selected_up.safetensors'
    require(digest(path) == plan['selected_file'] and
            fit.cap.tensor_hash(load_file(str(path), device='cpu')[fit.KEY]) == plan['selected_words'],
            'Selected physical tensor changed after promotion')


def balanced_groups(rows):
    labels = groups(rows)
    categories = Counter(r['category'] for r in rows)
    require(len(rows) == 5000 and len(categories) == 10 and set(categories.values()) == {500}
            and all(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g == i)
                    == {c:50 for c in categories} for i in range(10)), 'Wrong final population or paired omissions')
    return labels


def inputs(rows, plan):
    labels = balanced_groups(rows)
    common = read(donor.COMMON/'reference_inputs.json')
    require(digest(MANIFEST) == MANIFEST_SHA == common['manifest'] and rows == read(MANIFEST)
            and digest(donor.COMMON/'protocol.json') == plan['common_protocol_sha256']
            and common['n'] == len(rows) and objhash(labels.tolist()) == plan['group_assignments_sha256']
            and plan['scorer'] == donor.study.policy(), 'Unmatched final manifest, group assignment or Inception scorer')
    refs = [digest(Path(r['reference_image'])) for r in rows]
    require(objhash(refs) == plan['reference_sha256'] == common['ordered_jpeg_sha256'], 'Unmatched reference JPEGs')
    return labels, refs, [fit.embedding(r) for r in rows]


def path_info(path, sha):
    return dict(path=str(path.relative_to(ROOT)), sha256=sha)


def feature(path, rows, sha, metadata):
    bank, provenance = read_feature(path, rows, sha, metadata)
    require(provenance == metadata and bank.dtype == np.float32 and bank.shape == (len(rows),2048)
            and np.isfinite(bank).all(), 'Wrong feature dtype, shape, values or provenance for '+str(path))
    return bank


def donor_runtime(plan, protocol, decision):
    public = donor.stock
    release_protocol = read(public.OUT/'protocol.json')
    release_execution = read(public.OUT/'execution.json')
    bias = read(donor.fit.OUT/'protocol.json')
    parent = read(fit.OUT/'protocol.json')
    capture = read(fit.cap.OUT/'capture_protocol.json')
    release = plan['physical']['released']
    require(protocol['fit_protocol_sha256'] == digest(donor.fit.OUT/'protocol.json')
            and bias['stock_protocol_sha256'] == release_execution['protocol_sha256'] == digest(public.OUT/'protocol.json')
            and bias['stock_execution_sha256'] == digest(public.OUT/'execution.json')
            and decision['arms'] == ['stock'] and decision['advance'] is False and decision['physical'] == {'stock':release}
            and public.release_identity() == parent['actual_native_release'] == capture['stock_transformer']
            == release == bias['physical']['stock'] == release_protocol['physical'][public.PUBLIC],
            'Donor is not exclusively the physically matched original SANA public release')
    require((protocol['model'],protocol['resolution'],protocol['steps'],protocol['guidance'],protocol['batch']) ==
            ('SANA-1.6B',1024,20,4.5,1) and protocol['scorer'] == bias['scorer'] == capture['scorer'] == plan['scorer']
            and plan['settings'] == capture['settings'] == bias['settings'] == release_protocol['settings']
            == dict(resolution=1024,steps=20,guidance=4.5,batch_size=1)
            and plan['gen_tf32'] == capture['tf32'] == bias['gen_tf32'] == release_protocol['gen_tf32']
            == dict(cudnn=True,matmul=False) and protocol['gpu'] == plan['gpu'] == 'NVIDIA GeForce RTX 5090',
            'Donor sampler, generation precision, device or Clean-FID settings differ')
    wheels = public.wheel_sources()
    require(release_execution['wheel_files'] == wheels and release_execution['diffusers'] == version('diffusers')
            and release_execution['torch'] == plan['scorer']['torch'] and release_execution['nunchaku'] == version('nunchaku')
            and plan['wheel'] == parent['wheel'] == capture['wheel'] == fit.cap.head.fit.cap.repeat.wheel()
            and all(wheels[k] == v for k,v in plan['wheel'].items()), 'Original sampler or Nunchaku wheel differs')
    # Both paths use load_public() and generate_one(). Bind those implementations, the original
    # row-to-feature code, and local components used by the public pipeline (VAE and scheduler).
    for filename, sha in protocol['source_sha256'].items():
        require(digest(Path(donor.__file__).with_name(filename)) == sha, 'Donor implementation changed at '+filename)
    for name in ('src/blackwell_quant/runtime.py','scripts/fid_research/pixart_kv_fid_search.py','scripts/search_fid_features.py'):
        require(digest(ROOT/name) == release_execution['source_sha256'][name], 'Donor generator or extraction changed at '+name)
    assets = read(public.scope.PARENT/'fid_implementation.json')['model_files_sha256']
    active = ['model_index.json','scheduler/scheduler_config.json','vae/config.json','vae/diffusion_pytorch_model.bf16.safetensors']
    for name in active:
        require(digest(public.model_path('sana')/name) == assets[name], 'Changed public SANA component '+name)
    return dict(release=release, weights_sha256=digest(public.OUT/'weights.json'), wheel=plan['wheel'],
                public_execution_sha256=digest(public.OUT/'execution.json'), components={k:assets[k] for k in active},
                donor_fit_protocol_sha256=protocol['fit_protocol_sha256'], generation_sources=protocol['source_sha256'])


def donor_sources(rows, plan, refs, embeddings):
    root = donor.OUT
    protocol, decision, execution, confirmation, end = [read(root/(name+'.json')) for name in
        ('protocol','decision','execution','confirmation','completion')]
    completion = digest(root/'completion.json')
    require((root/'verified.sha256').read_text().split() == [completion,str((root/'completion.json').relative_to(ROOT))],
            'Donor verification marker is missing or does not match')
    run = digest(root/'execution.json')
    require(end['confirmation_sha256'] == digest(root/'confirmation.json') and end['n'] == confirmation['n'] == protocol['n'] == len(rows)
            and end['status'] == 'measured' and end['unique_arms'] == 1 and end['run'] == confirmation['run'] == run
            and plan['stock_protocol_sha256'] == digest(root/'protocol.json') == decision['protocol_sha256'] == execution['protocol_sha256']
            and plan['stock_decision_sha256'] == digest(root/'decision.json') == execution['decision_sha256'] == confirmation['decision_sha256']
            and decision['arms'] == execution['arms'] == confirmation['arms']
            and decision['physical'] == execution['physical'] == confirmation['physical']
            and set(confirmation['feature_sha256']) == {'stock','reference'}, 'Unbound donor execution or physical arms')
    require(protocol['manifest_sha256'] == MANIFEST_SHA and protocol['ordered_rows_sha256'] == objhash(rows)
            and protocol['group_assignments_sha256'] == plan['group_assignments_sha256']
            and protocol['reference_sha256'] == plan['reference_sha256'] == execution['references_sha256'] == objhash(refs)
            and protocol['common_protocol_sha256'] == plan['common_protocol_sha256']
            and execution['gpu'] == plan['gpu'] and execution['embeddings_sha256'] == objhash(embeddings),
            'Donor row order, groups, matched JPEGs or cached prompt embeddings differ')
    runtime = donor_runtime(plan,protocol,decision)
    folder = root/'ordinary'
    order = orders(rows,['stock'],'masked-kv/ordinary')
    require(objhash(order) == confirmation['order_sha256'], 'Donor arm order differs')
    row_shas, images = [], []
    for row in rows:
        receipt = folder/'rows'/(row['filename']+'.json')
        record = read(receipt)
        png = folder/'images/stock'/(row['filename']+'.png')
        image_sha = digest(png)
        require(record == dict(id=row['id'],seed=row['seed'],run=run,order=order[row['id']],images={'stock':image_sha}),
                'Wrong donor row, seed, execution or image at '+str(receipt))
        row_shas.append(digest(receipt))
        images.append(image_sha)
    receipt_sha = objhash(row_shas)
    require(receipt_sha == confirmation['rows_sha256'], 'Different ordered donor receipts')
    banks, archives = {}, {}
    for arm, hashes in [('stock',images),('reference',refs)]:
        path = folder/'features'/(arm+'.npz')
        sha = confirmation['feature_sha256'][arm]
        meta = dict(plan['scorer'],run=run,source=arm,ordered_receipts_sha256=receipt_sha,image_hashes=hashes)
        banks[arm] = feature(path,rows,sha,meta)
        archives[arm] = path_info(path,sha)
    proof = dict(runtime=runtime, run=run, completion=completion, confirmation=end['confirmation_sha256'],
                 protocol=plan['stock_protocol_sha256'], decision=plan['stock_decision_sha256'], ordered_rows=objhash(rows),
                 ordered_receipts=receipt_sha, order=confirmation['order_sha256'], stock_pngs=objhash(images),
                 reference_jpegs=objhash(refs), embeddings=objhash(embeddings), scorer=plan['scorer'])
    return dict(reuse=True,**archives,proof=proof,reason='Verified stock-only public release and aligned clean features'), banks


def stock_policy(rows, spec):
    open_gate(spec)
    existing = None
    if (OUT/'execution.json').is_file():
        ex = read(OUT/'execution.json')
        require(ex['protocol'] == digest(OUT/'protocol.json') and ex['decision'] == digest(OUT/'decision.json'),
                'Frozen stock allocation is bound to a different decision')
        existing = ex['choice']
        if existing['reuse'] is False:
            require(existing['stock'] is None and existing['reference'] is None and existing['reason']
                    and existing['proof'] == dict(donor=str(donor.OUT.relative_to(ROOT))),
                    'Invalid frozen both-fresh allocation')
            return existing
    _,refs,embeddings = inputs(rows,spec)
    if existing is not None:
        current,_ = donor_sources(rows,spec,refs,embeddings)
        require(current == existing,'Stock donor changed after the original allocation')
        return existing
    try:
        choice,_ = donor_sources(rows,spec,refs,embeddings)
        return choice
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
        return dict(reuse=False,stock=None,reference=None,proof=dict(donor=str(donor.OUT.relative_to(ROOT))),
                    reason=f'{type(error).__name__}: {error}')


def fresh_rows(rows, embeddings, run, arm):
    paths, images, receipts = [], [], []
    folder = OUT/'ordinary'
    from sana_ff_up_final5000 import route
    trace = route(arm)
    for row,embedding in zip(rows,embeddings,strict=True):
        name = row['filename']
        path = folder/'images'/arm/(name+'.png')
        receipt = folder/'rows'/arm/(name+'.json')
        saved = read(receipt)
        identity = dict(run=run,id=row['id'],seed=row['seed'],embedding=embedding,arm=arm,png=digest(path),trace=trace)
        require(saved == identity, 'Unbound generated PNG at '+str(receipt))
        with Image.open(path) as image:
            require(image.mode == 'RGB' and image.size == (1024,1024) and image.format == 'PNG',
                    'Wrong generated PNG format at '+str(path))
        paths.append(path)
        images.append(identity['png'])
        receipts.append(digest(receipt))
    return paths, images, objhash(receipts)


def fresh_feature(rows, files, hashes, arm, run, plan, receipt, physical, expected, replay):
    path = OUT/'ordinary/features'/(arm+'.npz')
    metadata = dict(run=run,source=arm,ordered_receipts_sha256=receipt,physical_sha256=physical)
    if not path.is_file():
        require(not replay and expected is None, 'Missing frozen feature cache '+str(path))
        with fit.cap.score_precision():
            evaluator = fit.cap.ImageEvaluator(device='cuda',batch_size=plan['scorer']['batch_size'])
            cache_features(path,evaluator,rows,files,plan['scorer'],metadata)
    sha = digest(path) if expected is None else expected['sha256']
    archive = path_info(path,sha)
    require(expected is None or expected == archive,'Feature path changed for '+arm)
    return feature(path,rows,sha,dict(plan['scorer'],**metadata,image_hashes=hashes)), archive


def statistics(banks, real, labels):
    result = estimates(banks,real,labels,dict(selected='selected',baseline='stock'))
    contrast = result['contrasts']['selected_minus_baseline']
    for arm in ARMS:
        require(abs(gaussian_fid(banks[arm],real) - result['scores'][arm]['fid']) < 1e-5,
                'Full empirical FID factorizations disagree at '+arm)
    return dict(scores=result['scores'],delta=contrast['delta'],t95=contrast['approximate_t95'],
                deleted=contrast['delete_group_deltas'],deleted_scores=result['deleted_scores'],delete_group_se=contrast['se'])


def evaluate(rows, plan, stock_choice, run, *, replay):
    open_gate(plan)
    path = OUT/'quality.json'
    if replay:
        require(path.is_file(),'Missing quality.json for CPU replay')
    prior = read(path) if path.is_file() else None
    execution = read(OUT/'execution.json')
    new = ['selected'] if stock_choice['reuse'] else list(ARMS)
    require(digest(OUT/'execution.json') == run and execution['protocol'] == digest(OUT/'protocol.json')
            and read(OUT/'protocol.json') == plan and execution['decision'] == digest(OUT/'decision.json')
            and execution['choice'] == stock_choice and execution['arms'] == new
            and execution['selected_words'] == plan['selected_words'],
            'Feature request differs from the frozen execution or stock allocation')
    labels, refs, embeddings = inputs(rows,plan)
    require(objhash(embeddings) == execution['embeddings'], 'Conditioning changed since generation')
    banks, archives = {}, {}
    if stock_choice['reuse']:
        certified,banks = donor_sources(rows,plan,refs,embeddings)
        require(certified == stock_choice,'Stock or reference donor changed after the allocation was frozen')
        archives = {a:certified[a] for a in ('stock','reference')}
    sources = {a:fresh_rows(rows,embeddings,run,a) for a in new}
    ordinary = read(OUT/'ordinary/completion.json')
    ordered_receipts = {a:sources[a][2] for a in new}
    require(ordinary['run'] == run and ordinary['n'] == len(rows) and ordinary['arms'] == new
            and ordinary['ordered_receipts'] == ordered_receipts, 'Row bytes differ from the signed generation inventory')
    physical = dict(selected=plan['selected_file'],stock=plan['physical']['released'],reference=plan['reference_sha256'])
    if not stock_choice['reuse']:
        sources['reference'] = ([Path(r['reference_image']) for r in rows],refs,
                                objhash({a:sources[a][2] for a in new}))
    for arm,(files,hashes,receipt) in sources.items():
        expected = prior['features'][arm] if prior is not None else None
        banks[arm], archives[arm] = fresh_feature(rows,files,hashes,arm,run,plan,receipt,physical[arm],
                                                  expected,replay or prior is not None)
    # No score is computed until both arms and the reference have passed provenance and alignment checks.
    real = banks.pop('reference')
    report = dict(n=len(rows),run=run,source_choice=stock_choice,features=archives,
                  group_assignments_sha256=plan['group_assignments_sha256'],selection=plan['selection'],
                  selected_file=plan['selected_file'],selected_words=plan['selected_words'],
                  ordinary=digest(OUT/'ordinary/completion.json'),new_rows_sha256=ordered_receipts,**statistics(banks,real,labels))
    fit.store_result(path,report)
    return read(path)
