"""Choose SANA's masked K/V rank32 correction by standard FID on actual native images."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, generate_one, load_pipeline, replace_layers
from confirm_pixart_terminal import policy
from pixart_kv_fid_search import benchmark, measure
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import GROUPS, groups, objhash, paired_estimates
from run_experiments import state_fingerprint
from search_fid_features import digest, fid_terms
from search_gains import record

BASE = (0., 0.)
HALF = (.5, .5)
FULL = (1., 1.)
KEY = (1., 0.)
VALUE = (0., 1.)
PROBES = (BASE, HALF, FULL, KEY, VALUE)
GRID = tuple((i / 4, j / 4) for i in range(5) for j in range(5))
CONFIG = ROOT / 'results/sana/search1024/svd_iter_r32/config.json'


def label(gains):
    if tuple(gains) not in GRID:
        raise ValueError('Expected a point on the registered quarter-step grid')
    return 'k%d_v%d' % tuple(int(4 * x) for x in gains)


def predict(banks, reference):
    """Approximate each prompt's terminal feature using opposite-edge finite differences."""
    if set(banks) != set(PROBES) or reference.ndim != 2 or len(reference) < 2:
        raise ValueError('Expected the five paired feature banks and an aligned reference')
    if any(x.shape != reference.shape or not np.isfinite(x).all() for x in banks.values()) or not np.isfinite(reference).all():
        raise ValueError('Invalid paired features')
    y = {p: np.asarray(banks[p], dtype=np.float64) for p in PROBES}
    key_slope = ((y[KEY] - y[BASE]) + (y[FULL] - y[VALUE])) / 2
    value_slope = ((y[VALUE] - y[BASE]) + (y[FULL] - y[KEY])) / 2
    scores = {}
    for k, v in GRID:
        feature = y[HALF] + (k - .5) * key_slope + (v - .5) * value_slope
        scores[(k, v)] = fid_terms(feature, reference)['fid']
    point = min(GRID, key=scores.__getitem__)
    return point, {label(p): scores[p] for p in GRID}


def physical_arms(points, identities):
    """Preserve first-probe tie order and run each physically distinct checkpoint once."""
    arms = {}
    aliases = {}
    seen = {}
    for point in points:
        name = label(point)
        arm = seen.setdefault(identities[name], name)
        aliases[name] = arm
        arms.setdefault(arm, point)
    return arms, aliases


def select(points, aliases, scores):
    values = [scores[aliases[label(point)]]['fid'] for point in points]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite realized search FID')
    return points[int(np.argmin(values))]


class NativeSANA:
    def __init__(self, proposals, identities):
        from sana_masked_kv_deploy import PackedKV

        self.pipe = load_pipeline('sana')
        state = ROOT / read(CONFIG)['state_dir']
        actual = replace_layers(self.pipe.transformer, state, 'native')
        if len(actual) != 200 or actual != read(CONFIG.with_name('layer_metadata.json')):
            raise ValueError('The measured SANA model differs from the 200 native SVD32 projections')
        self.pipe.transformer.eval().requires_grad_(False)
        self.pipe.vae.eval().requires_grad_(False)
        self.bound = PackedKV(self.pipe.transformer, proposals)
        self.identities = identities
        self.points = {label(p): p for p in GRID}
        self.current = None

    def activate(self, arm):
        if arm != self.current:
            if self.bound.set_gains(*self.points[arm]) != self.identities[arm]:
                raise ValueError(f'SANA physical weights disagree with frozen gain {arm}')
            self.current = arm

    def image(self, arm, row):
        if self.current != arm:
            raise ValueError('Generation requested before installing the specified checkpoint')
        return generate_one(self.pipe, 'sana', row, 1024, 20)


def prepare():
    from sana_masked_kv_deploy import packed_hash
    from sana_masked_kv_panel import OUT, load_panels
    from sana_masked_kv_proposal import load_proposals

    search, confirm, design = load_panels()
    if (len(search), len(confirm)) != (128, 400) or design != read(OUT / 'design.json'):
        raise ValueError('SANA search/confirmation registration differs')
    cfg = read(CONFIG)
    if ((cfg['model'], cfg['resolution'], cfg['denoising_steps'], cfg['batch_size'], cfg['execution_kind']) != ('sana', 1024, 20, 1, 'native')
            or state_fingerprint(ROOT / cfg['state_dir']) != cfg['state_fingerprint']
            or cfg['encoder_provenance'] != embedding_provenance('sana')
            or any(digest(ROOT / 'src/blackwell_quant' / k) != v for k, v in cfg['runtime_sha256'].items())):
        raise ValueError('SANA generator or native checkpoint changed')
    if (design['source_config_sha256'] != digest(CONFIG) or design['initial_gains'] != [list(p) for p in PROBES]
            or design['proposal_grid'] != [i/4 for i in range(5)]):
        raise ValueError('Registered source configuration or grid differs from the runnable method')
    reference_hashes = {stage: objhash([digest(Path(r['reference_image'])) for r in rows])
                        for stage, rows in [('search', search), ('confirm', confirm)]}
    if reference_hashes != design['reference_hashes']:
        raise ValueError('Registered MJHQ reference bytes changed')
    labels = groups(confirm)
    for group in range(GROUPS):
        counts = Counter(r['category'] for r, omitted in zip(confirm, labels, strict=True) if omitted == group)
        if sorted(counts.values()) != [4] * 10:
            raise ValueError('Each omission must remove four rows per category')
    proposals = load_proposals()
    model = ROOT / 'artifacts/models/sana'
    components = ['model_index.json', 'scheduler/scheduler_config.json', 'transformer/config.json', 'vae/config.json',
                  'vae/diffusion_pytorch_model.bf16.safetensors', 'transformer/diffusion_pytorch_model.bf16.safetensors']
    model_files = {name: digest(model / name) for name in components}
    receipt = read(OUT / 'calibration_receipt.json')
    if model_files['transformer/diffusion_pytorch_model.bf16.safetensors'] != receipt['teacher_sha256']:
        raise ValueError('Fitted teacher and generator transformer bytes differ')
    identities = {label(p): packed_hash(proposals, *p) for p in GRID}
    scripts = Path(__file__).resolve().parent
    sources = [scripts / name for name in ('sana_masked_kv_fid.py', 'sana_masked_kv_panel.py', 'sana_masked_kv_proposal.py',
               'sana_masked_kv_deploy.py', 'pixart_kv_fid_search.py', 'pixart_bias_search.py', 'pixart_fid_kid_panel400.py',
               'pixart_scope_baselines400.py', 'pixart_last_step_paired2000.py', 'confirm_pixart_terminal.py')]
    sources.extend(ROOT / 'scripts' / name for name in ('search_fid_features.py', 'single_image_io.py'))
    impl = dict(design_sha256=digest(OUT / 'design.json'), calibration_sha256=digest(OUT / 'calibration_receipt.json'),
                proposal_sha256=digest(OUT / 'proposals.safetensors'), source_config_sha256=digest(CONFIG),
                layer_metadata_sha256=digest(CONFIG.with_name('layer_metadata.json')), state_fingerprint=cfg['state_fingerprint'],
                model_files_sha256=model_files, encoder_sha256=cfg['encoder_provenance']['sha256'],
                physical_sha256=identities, reference_hashes=reference_hashes,
                probes=[list(p) for p in PROBES], grid=[list(p) for p in GRID], scorer=policy(),
                generator='20 ordinary steps, CFG 4.5, 1024, batch one; cuDNN TF32 on, matmul TF32 off',
                proposal='Centered at the measured half-joint terminal feature. Each K/V partial is the mean of the two parallel opposite-edge feature differences. Minimize predicted ordinary FID over the 25 grid points; ties in row-major order.',
                selection='Lowest realized ordinary FID128 among all five probes and the physical proposal. Ties follow listed probe order, then proposal.',
                uncertainty=dict(groups=GROUPS, assignments_sha256=objhash(labels.tolist()),
                                 method='Ten paired category-balanced delete groups with t(9) interval, fixed seeds.'),
                sources={str(p.relative_to(ROOT)): digest(p) for p in sources})
    record(OUT / 'fid_implementation.json', impl, immutable=True)
    return OUT, search, confirm, proposals, impl


def panel(folder, rows, arms, impl, binding, deployment):
    identity = dict(stage=folder.name, ordered_rows_sha256=objhash(rows), arms=list(arms),
                    physical={a: impl['physical_sha256'][a] for a in arms}, **binding)
    record(folder / 'execution.json', identity, immutable=True)
    return measure(folder, rows, list(arms), digest(folder / 'execution.json'), impl['scorer'], deployment)


def search_fid(root, rows, impl, binding, deployment):
    ids = impl['physical_sha256']
    arms, aliases = physical_arms(PROBES, ids)
    banks, first = panel(root / 'probes128', rows, arms, impl, binding, deployment)
    point, predicted = predict({p: banks[aliases[label(p)]] for p in PROBES}, banks['reference'])
    tested = list(PROBES)
    if point not in tested:
        tested.append(point)
    expanded, aliases = physical_arms(tested, ids)
    new = [a for a in expanded if a not in arms]
    report = dict(probes=first)
    scores = dict(first['scores'])
    proposal_path = root / 'proposal.json'
    record(proposal_path, dict(implementation_sha256=binding['implementation_sha256'], probes=first,
           point=list(point), predicted=predicted, physical=ids[label(point)], new_physical=bool(new)), immutable=True)
    if new:
        extra, second = panel(root / 'adaptive128', rows, new, impl, dict(binding, proposal_sha256=digest(proposal_path)), deployment)
        if not np.array_equal(extra['reference'], banks['reference']):
            raise ValueError('Different reference features in the two training passes')
        report['adaptive'] = second
        scores.update(second['scores'])
    winner = select(tested, aliases, scores)
    result = dict(n=len(rows), proposal_sha256=digest(proposal_path), reports=report, scores=scores, aliases=aliases,
                  gains=list(winner), winner=aliases[label(winner)], physical_sha256=ids[label(winner)],
                  training_delta=scores[aliases[label(winner)]]['fid'] - scores[aliases[label(BASE)]]['fid'])
    record(root / 'selection.json', result, immutable=True)
    return result


def run(stage):
    root, search, confirm, proposals, impl = prepare()
    if stage == 'prepare':
        return
    if torch.cuda.get_device_capability() != (12, 0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('This study requires the native RTX 5090 execution path')
    exclusive()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    rows = search if stage == 'search' else confirm
    cache = encode_manifest('sana', rows)
    binding = dict(implementation_sha256=digest(root / 'fid_implementation.json'), gpu=torch.cuda.get_device_name(),
                   embeddings_sha256=objhash([digest(cache / (encoder_cache_key(r) + '.pt')) for r in rows]),
                   references_sha256=objhash([digest(Path(r['reference_image'])) for r in rows]))
    if binding['references_sha256'] != impl['reference_hashes'][stage]:
        raise ValueError('Scoring reference bytes disagree with the registered panel')
    deployment = NativeSANA(proposals, impl['physical_sha256'])
    if stage == 'search':
        search_fid(root, rows, impl, binding, deployment)
        return
    if not (root / 'selection.json').is_file():
        raise ValueError('Complete the FID search before measuring confirmation')
    # Verify the frozen search decision directly against its image and feature receipts.
    prior = read(root / 'probes128/execution.json')
    training_binding = {k: prior[k] for k in binding}
    if training_binding['implementation_sha256'] != binding['implementation_sha256'] or training_binding['gpu'] != binding['gpu']:
        raise ValueError('Search used another deployment or scorer')
    winner = search_fid(root, search, impl, training_binding, None)
    selection = digest(root / 'selection.json')
    points = [BASE, tuple(winner['gains'])]
    arms, aliases = physical_arms(points, impl['physical_sha256'])
    folder = root / 'confirm400'
    banks, measured = panel(folder, confirm, arms, impl, dict(binding, selection_sha256=selection), deployment)
    control, selected = aliases[label(BASE)], aliases[label(points[1])]
    labels = groups(confirm)
    contrast = paired_estimates(banks[selected], banks[control], banks['reference'], labels)
    delta = contrast['full']['delta']['fid']
    if abs(measured['scores'][selected]['fid'] - measured['scores'][control]['fid'] - delta) > 1e-7:
        raise ValueError('Matched FID contrasts disagree with the measured feature banks')
    times = benchmark(folder, deployment, confirm, list(arms), measured['run'])
    latency_ratio = times[selected] / times[control]
    advance = selected != control and delta < 0 and latency_ratio <= 1.05
    result = dict(complete=True, n=len(confirm), selection_sha256=selection, **{k: v for k, v in measured.items() if k != 'n'},
                  roles=dict(baseline=control, selected=selected), gains=list(points[1]), candidate_minus_base=contrast,
                  latency_sha256=digest(folder / 'latency.json'), median_seconds=times, latency_ratio=latency_ratio,
                  advance=advance, group_assignments_sha256=objhash(labels.tolist()))
    record(root / 'confirmation.json', result, immutable=True)
    record(root / 'completion.json', dict(status='measured', n=len(confirm), advance=advance, selection_sha256=selection,
           confirmation_sha256=digest(root / 'confirmation.json'), latency_sha256=result['latency_sha256']), immutable=True)


if __name__ == '__main__':
    from sana_masked_kv_panel import OUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'search', 'confirm'))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / '.fid.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.stage)
