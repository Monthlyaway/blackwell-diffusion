"""Select a public SANA NVFP4 bias overlay by ordinary FID80 and confirm it against stock FID400."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
import sana_masked_kv_panel as panels
import sana_public_bias_adapter as adapter
import sana_public_nvfp4_eval as stock
from sana_depth_confirm import verify_numbers

ROOT, read, record, digest, require = stock.ROOT, stock.read, stock.record, stock.digest, stock.require
study, masked = stock.study, stock.joint.masked
OUT = stock.OUT.parent / 'public_bias_fid_v1'
DIRECTION_SHA = '153841d38217b30cca8b58a10be55d66b4f6eebc977b21ae528400add258f80a'
ARMS = {'stock': (0., None), 'half': (.5, None), 'full': (1., None), 'early': (1., tuple(range(10)))}
N = 80


def choose(scores):
    require(set(scores) == set(ARMS) and all(np.isfinite(scores[a]['fid']) for a in ARMS),
            'Expected finite FIDs for all four registered physical arms')
    return min(ARMS, key=lambda a: scores[a]['fid'])


def check_panels(search, confirm, calibration):
    require(len(search) == N and len(confirm) == 400 and len(calibration) == 16, 'Unexpected panel size')
    for rows in (search, confirm):
        require(sorted(Counter(r['category'] for r in rows).values()) == [len(rows)//10]*10,
                'Expected equal representation of ten categories')
    rows = search + confirm + calibration
    for field, norm in [('id', str), ('prompt', lexical)]:
        require(len({norm(r[field]) for r in rows}) == len(rows), 'Repeated ' + field)
    images = [digest(Path(r['reference_image'])) for r in search + confirm]
    require(len(set(images)) == len(images), 'A real image appears more than once across FID panels')


def packed_identities(base, overlay):
    banks = {a:overlay.weights(gain, blocks) for a,(gain, blocks) in ARMS.items()}
    base_hashes = {k:adapter.tensor_sha(t) for k,t in overlay.original.items()}
    require(set(base_hashes) == set(adapter.KEYS) and len(base_hashes) == 40, 'Invalid stock bias bank')
    hashes, physical = {}, {}
    for arm, bank in banks.items():
        require(set(bank) == set(base_hashes), 'Partial physical bias bank')
        hashed = {k:adapter.tensor_sha(t) for k,t in bank.items()}
        expected = (set() if arm == 'stock' else
                    {k for k in base_hashes if arm != 'early' or int(k.split('.')[1]) < 10})
        require({k for k in hashed if hashed[k] != base_hashes[k]} == expected, 'Changed wrong set of biases at ' + arm)
        hashes[arm] = study.objhash(hashed)
        physical[arm] = base if arm == 'stock' else study.objhash(dict(stock=base, packed_biases=hashed))
    require(len(set(hashes.values())) == len(ARMS), 'Duplicate candidates after BF16 packing')
    return physical, hashes


def register():
    all_search, confirm, design = panels.load_panels()
    search = all_search[:N]
    response = read(adapter.OUT/'result.json')
    captures = [r for r in read(ROOT/'artifacts/data/calibration.json') if r['id'] in response['prompt_ids']]
    check_panels(search, confirm, captures)
    require(set(response['prompt_ids']) == {r['id'] for r in captures} and response['blocks'] == list(range(20))
            and response['directions_sha256'] == digest(adapter.DIRECTIONS) == DIRECTION_SHA
            and response['gate_receipt_sha256'] == digest(stock.OUT/'bias_gate_audit.json'), 'Wrong fold direction or captures')
    spec, ex = read(stock.OUT/'protocol.json'), read(stock.OUT/'execution.json')
    require(ex['protocol_sha256'] == digest(stock.OUT/'protocol.json') and ex['physical'] == spec['physical']
            and ex['wheel_files'] == stock.wheel_sources()
            and all(digest(ROOT/k) == v for k,v in ex['source_sha256'].items())
            and spec['weights_sha256'] == digest(stock.OUT/'weights.json')
            and spec['physical'][stock.PUBLIC] == stock.release_identity() and spec['scorer'] == study.policy()
            and spec['settings'] == dict(resolution=1024, steps=20, guidance=4.5, batch_size=1)
            and spec['gen_tf32'] == dict(matmul=False,cudnn=True), 'Changed stock implementation, model or settings')
    overlay = adapter.BiasAdapter(DIRECTION_SHA)
    physical, packed = packed_identities(spec['physical'][stock.PUBLIC], overlay)
    gpu = spec['gpu']
    binding = {stage: dict(gpu=gpu, embeddings_sha256=masked.embedding_hash(rows),
                           references_sha256=study.objhash([digest(Path(r['reference_image'])) for r in rows]))
               for stage, rows in [('search', search), ('confirm', confirm)]}
    require(all(binding['confirm'][k] == spec[k] == ex[k] for k in binding['confirm'])
            and digest(panels.OUT/'confirm400.json') == spec['manifest_sha256']
            and study.objhash(confirm) == spec['ordered_rows_sha256'], 'Stock confirmation uses another cohort')
    stock.freeze(OUT/'search80.json', search)
    ref_proof = read(panels.OUT/'proposal.json')['probes']
    ref_path = panels.OUT/'probes128/features/reference.npz'
    search_run = digest(panels.OUT/'probes128/execution.json')
    require(ref_proof['run'] == search_run, 'Different FID128 reference lineage')
    real, _ = read_feature(ref_path, all_search, ref_proof['feature_sha256']['reference'],
            dict(spec['scorer'], run=search_run, source='reference', ordered_receipts_sha256=ref_proof['ordered_receipts_sha256'],
                 image_hashes=[digest(Path(r['reference_image'])) for r in all_search]))
    require(real.shape == (len(all_search),2048) and real.dtype == np.float32 and np.isfinite(real).all(),
            'Invalid matched search reference')
    plan = dict(model='SANA-1.6B', configurations={a:dict(alpha=gain, blocks=list(range(20) if blocks is None else blocks))
                for a,(gain,blocks) in ARMS.items()}, tie_order=list(ARMS), physical=physical, packed_biases_sha256=packed,
                rationale='CPU replay at unit gain reduced post-residual RMS by 27.36% in blocks 0-9 and increased it by 36.12% in blocks 10-19. Include a fourth arm folding only blocks 0-9. Select exclusively by rendered Clean-FID80.',
                direction_sha256=DIRECTION_SHA, response_sha256=digest(adapter.OUT/'result.json'),
                stock_execution_sha256=digest(stock.OUT/'execution.json'), stock_protocol_sha256=digest(stock.OUT/'protocol.json'),
                sources={p.name:digest(p) for p in (Path(__file__),Path(adapter.__file__),Path(panels.__file__),
                    Path(__file__).with_name('pixart_last_step_paired2000.py'),Path(__file__).with_name('sana_depth_confirm.py'))},
                search_manifest_sha256=digest(OUT/'search80.json'), confirm_manifest_sha256=spec['manifest_sha256'],
                panel_design_sha256=digest(panels.OUT/'design.json'), final_manifest_sha256=design['final_manifest_sha256'],
                ordered_rows_sha256=dict(search=study.objhash(search), confirm=study.objhash(confirm)), binding=binding,
                settings=spec['settings'], gen_tf32=spec['gen_tf32'], scorer=spec['scorer'], coverage=spec['coverage'][stock.PUBLIC],
                search_reference=dict(feature=str(ref_path.relative_to(ROOT)), sha256=digest(ref_path), prefix=N),
                optimizer='Minimum Clean-FID of 80 ordinary images per physical arm, paired at fixed prompts and seeds against 80 matched real JPEGs. Exact ties use the registered order.',
                confirmation='Fixed selection on the disjoint 400-row stock development comparison. Reuse its ordinary stock images. Measure a distinct winner once and time stock/winner in one interleaved 3+10 session. A stock winner aliases the previous measurement. Report paired delete-ten-group delta and t(9) sensitivity interval.')
    stock.freeze(OUT/'protocol.json', plan)
    return search, confirm, overlay, plan, real[:N]


class Deployment:
    def __init__(self, overlay, spec, winner=None):
        self.pipe = stock.load_public()
        self.current = 'stock'
        self.banks = {'stock':overlay.original}
        if winner is None:
            self.banks.update({a:overlay.weights(*point) for a,point in ARMS.items() if a != 'stock'})
        else:
            checkpoint = OUT/'selected_biases.safetensors'
            selection = read(OUT/'selection.json')
            require(selection['selected'] == winner and selection['packed_biases_sha256'] == digest(checkpoint),
                    'Frozen deployment file differs from the FID80 selection')
            self.banks[winner] = load_file(checkpoint, device='cpu')
        for a,bank in self.banks.items():
            require(set(bank) == set(adapter.KEYS) and all(t.dtype == torch.bfloat16 and t.shape == (2304,)
                    and t.device.type == 'cpu' and t.is_contiguous() for t in bank.values()) and
                    study.objhash({k:adapter.tensor_sha(t) for k,t in bank.items()}) == spec['packed_biases_sha256'][a],
                    'Invalid physical bias bank for the native partial loader at ' + a)

    def activate(self, arm):
        require(arm in self.banks, 'Unregistered public bias configuration')
        if arm != self.current:
            self.current = None
            self.pipe.transformer.transformer_blocks[0].m.loadDict(self.banks[arm], True)
            self.current = arm

    def image(self, arm, row):
        require(arm == self.current, 'Wrong active SANA checkpoint')
        return study.generate_one(self.pipe, 'sana', row, 1024, 20)


def execution(stage, rows, arms, spec, smoke_sha, extra, *, replay):
    folder = OUT/('search80' if stage == 'search' else 'confirm400')
    identity = dict(stage=stage, protocol_sha256=digest(OUT/'protocol.json'), smoke_sha256=smoke_sha,
                    arms=arms, physical={a:spec['physical'][a] for a in arms}, scorer=spec['scorer'],
                    ordered_rows_sha256=study.objhash(rows), **spec['binding'][stage], **extra)
    if replay:
        require((folder/'execution.json').is_file(), 'Missing execution binding for replay')
    stock.freeze(folder/'execution.json', identity)
    return folder, digest(folder/'execution.json')


def deployment(stage, rows, plan, overlay, winner=None):
    stock.joint.shared.device_binding(stage, rows, plan['binding'][stage])
    return Deployment(overlay, plan, winner)


def select(search, overlay, spec, real, smoke_sha, *, verify):
    path = OUT/'selection.json'
    if verify:
        require(path.is_file(), 'Missing frozen FID80 selection')
    folder, run = execution('search', search, list(ARMS), spec, smoke_sha, {}, replay=path.is_file())
    live = None if path.is_file() else deployment('search', search, spec, overlay)
    banks, report = study.measure(folder, search, list(ARMS), run, spec['scorer'], live)
    require(np.array_equal(banks['reference'], real), 'Reference features differ from cached search JPEGs')
    winner = choose(report['scores'])
    checkpoint = OUT/'selected_biases.safetensors'
    bank = overlay.weights(*ARMS[winner])
    require(study.objhash({k:adapter.tensor_sha(t) for k,t in bank.items()}) == spec['packed_biases_sha256'][winner],
            'Unexpected packed export')
    if verify:
        require(checkpoint.is_file(), 'Missing selected physical overlay')
    adapter.export(checkpoint, bank)
    selection = dict(n=N, selected=winner, configuration=spec['configurations'][winner], physical=spec['physical'][winner],
                     packed_biases_sha256=digest(checkpoint), protocol_sha256=digest(OUT/'protocol.json'), ordinary=report)
    if path.is_file():
        old = read(path)
        require(masked.same_report(old['ordinary'], report), 'Changed FID80 evidence')
        selection['ordinary'] = old['ordinary']
    stock.freeze(path, selection)
    return winner


def stock_bank(rows, spec, smoke_sha):
    path, endpath = stock.OUT/'confirmation.json', stock.OUT/'completion.json'
    prior, end = read(path), read(endpath)
    run = spec['stock_execution_sha256']
    require(end['status'] == 'measured' and end['n'] == prior['n'] == len(rows) and end['run'] == prior['run'] == run
            and end['confirmation_sha256'] == digest(path) and prior['protocol_sha256'] == spec['stock_protocol_sha256']
            and prior['manifest_sha256'] == spec['confirm_manifest_sha256'] and prior['smoke_sha256'] == smoke_sha
            and prior['physical'][stock.PUBLIC] == spec['physical']['stock']
            and prior['latency_sha256'] == end['latency_sha256'] == digest(stock.OUT/'latency.json'), 'Wrong public FID400 donor')
    banks, observed = study.measure(stock.OUT/'ordinary', rows, [stock.PUBLIC], run, spec['scorer'])
    require(masked.same_report(prior['ordinary'], observed), 'Different stock trajectory, feature or FID400 input')
    verify_numbers(prior['scores'][stock.PUBLIC], observed['scores'][stock.PUBLIC])
    seconds = study.benchmark(stock.OUT, None, rows, stock.ARMS, run)
    require(seconds == prior['median_seconds'], 'Stock timing disagrees with samples')
    return banks[stock.PUBLIC], banks['reference'], seconds[stock.PUBLIC], digest(endpath)


def confirm(rows, overlay, spec, winner, smoke_sha, *, verify):
    path, done = OUT/'confirmation.json', OUT/'completion.json'
    if verify:
        require(path.is_file() and done.is_file(), 'Missing published FID400 or completion')
    base, real, stock_seconds, donor_sha = stock_bank(rows, spec, smoke_sha)
    arms = list(dict.fromkeys(['stock', winner]))
    folder, run = execution('confirm', rows, arms, spec, smoke_sha,
                            dict(selection_sha256=digest(OUT/'selection.json'), stock_completion_sha256=donor_sha),
                            replay=path.is_file())
    report = None
    if winner == 'stock':
        selected, times = base, {'stock':stock_seconds}
        timing = stock.OUT/'latency.json'
    else:
        live = None if path.is_file() else deployment('confirm', rows, spec, overlay, winner)
        banks, report = study.measure(folder, rows, [winner], run, spec['scorer'], live)
        require(np.array_equal(banks['reference'], real), 'Different realized real features between paired FID400 arms')
        if live is None:
            require((folder/'latency.json').is_file(), 'Missing paired interleaved timings')
        selected = banks[winner]
        times = study.benchmark(folder, live, rows, arms, run)
        timing = folder/'latency.json'
    labels = study.groups(rows)
    paired = study.paired_estimates(selected, base, real, labels)
    summary = dict(run=run, n=len(rows), selected=winner, selection_sha256=digest(OUT/'selection.json'),
                   stock_completion_sha256=donor_sha, physical={a:spec['physical'][a] for a in arms},
                   groups_sha256=study.objhash(labels.tolist()), selected_minus_stock=paired,
                   median_seconds=times, selected_over_stock=times[winner]/times['stock'], new_images=(len(arms)-1)*len(rows),
                   latency_source=str(timing.relative_to(ROOT)), latency_sha256=digest(timing), ordinary=report)
    if path.is_file():
        previous = read(path)
        verify_numbers(previous['selected_minus_stock'], paired)
        summary['selected_minus_stock'] = previous['selected_minus_stock']
        if report is not None:
            require(masked.same_report(previous['ordinary'], report), 'Changed selected FID400 evidence')
            summary['ordinary'] = previous['ordinary']
    stock.freeze(path, summary)
    receipt = dict(status='measured', n=400, selected=winner, run=run, selection_sha256=digest(OUT/'selection.json'),
                   confirmation_sha256=digest(path), latency_sha256=digest(timing), stock_completion_sha256=donor_sha)
    stock.freeze(done, receipt)


def execute(stage):
    search, holdout, overlay, spec, real = register()
    if stage == 'prepare':
        return
    smoke_sha = stock.checked_smoke(holdout[0], spec['stock_execution_sha256'])
    winner = select(search, overlay, spec, real, smoke_sha, verify=stage != 'search')
    if stage in ('confirm', 'verify'):
        confirm(holdout, overlay, spec, winner, smoke_sha, verify=stage == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'search', 'verify-search', 'confirm', 'verify'))
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(parser.parse_args().stage)
