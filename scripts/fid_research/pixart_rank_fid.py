"""Direct ordinary-image FID search over three frozen native PixArt rank allocations."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from blackwell_quant.runtime import embedding_provenance, generate_one, load_pipeline, replace_layers
from confirm_pixart_terminal import verified_bank
import pixart_joint_ordinary400 as joint
import pixart_rank_fid_weights as weights
from sana_depth_confirm import verify_numbers

ROOT, grid, parent = joint.ROOT, joint.grid, joint.parent
OUT = ROOT / 'results/pixart/archive_rank_fid_v1/direct_fid_v1'
ARMS = ('r16', 'r32', 'mix')
LABEL = {'r16': 'Uniform R16', 'r32': 'Uniform R32', 'mix': 'R16 + 27 R32 projections'}
require, read, digest, objhash = joint.require, joint.read, joint.digest, joint.objhash
EXCLUDED = {
    'calibration128_including_first16': ('artifacts/data/calibration.json', 128),
    'historical32_plus96': ('artifacts/data/search.json', 128),
    'original_test5000': ('artifacts/data/test5000.json', 5000),
    'registered_final5000': ('results/fid_protocol/final5000.json', 5000),
}
DONOR = parent.OUT / 'confirm'
REGISTERED = {
    parent.OUT/'protocol.json': '96b6b8aa0d4babeebd536a580695bc99edacfe4291af6259220559b51a91047e',
    parent.OUT/'implementation.json': '236dfc567a38dc4aae9372eff4954b280c2a30732f1c3122133f7029e3eb8690',
    DONOR/'execution.json': '4764605facdbafb16f5f180971e7032cb38811694b3fb52aa8b208f3501bf69d',
    DONOR/'completion.json': '8f3b52ad197a75fcf00b2149e9e1ae6e5a145dc6ea3b9cbeb1f8063f2ca0dac4',
    DONOR/'features/svd32.npz': '5b0aaeca41e6ab52db7298f123bbfdd4c8a9ad8662a3de055d2f4686729511a5',
    DONOR/'features/reference.npz': '14f0859fb4c84d5040026f35c373bd1edba74e7b370873cef95c60cdc0912ec5',
    joint.OUT/'protocol.json': '5b3e1bb466751755db80a2d98cd3049ba4afed5863ef5458cb34070254285e31',
}
SETTINGS = dict(resolution=1024, steps=20, guidance=4.5, batch=1,
                generation_matmul_tf32=False, generation_cudnn_tf32=True)


def row_keys(rows, archive):
    keys = {key: set() for key in ('id', 'filename', 'lexical_prompt', 'prompt_seed', 'reference_zip_crc_size')}
    for row in rows:
        prompt = lexical(row['prompt'])
        require(bool(prompt), 'Empty normalized prompt')
        keys['id'].add(row['id'])
        keys['filename'].add(row['filename'])
        keys['lexical_prompt'].add(prompt)
        keys['prompt_seed'].add((prompt, row['seed']))
        if row['id'].startswith('mjhq:'):
            info = archive.getinfo(f"{row['category']}/{row['filename']}.jpg")
            keys['reference_zip_crc_size'].add((info.CRC, info.file_size))
    return keys


def disjoint(left, right, source):
    intersections = {k: len(v & right[k]) for k, v in left.items()}
    require(not any(intersections.values()), 'Overlapping cohort ' + source + ' ' + str(intersections))
    return intersections


def panel_audit(spec, panels):
    blocked = {}
    for label, (name, n) in EXCLUDED.items():
        path = ROOT / name
        require(spec['excluded'][name] == digest(path), 'Changed excluded manifest ' + name)
        blocked[label] = read(path)
        require(len(blocked[label]) == n, 'Wrong excluded count ' + name)
    inputs = panels | blocked
    comparisons = list(combinations(panels, 2)) + [(a, b) for a in panels for b in blocked]
    archive = ROOT/'artifacts/data/sources/mjhq/mjhq30k_imgs.zip'
    archive_digest = digest(archive)
    require(archive_digest == 'dacdc4328f294696ef0ee389be4bcf3fc96d112060ef10c13384836b54d4a8ec',
            'Changed source archive')
    with ZipFile(archive) as z:
        identities = {key: row_keys(rows, z) for key, rows in inputs.items()}
        overlaps = {a + '/' + b: disjoint(identities[a], identities[b], a + '/' + b) for a,b in comparisons}
        table = {}
        for role, rows in panels.items():
            n = {'search': 100, 'confirm': 400}[role]
            counts = dict(sorted(Counter(r['category'] for r in rows).items()))
            images = [sha256(z.read(f"{r['category']}/{r['filename']}.jpg")).hexdigest() for r in rows]
            labels = joint.groups(rows)
            require(len(rows) == n and all(len(v) == n for v in identities[role].values())
                    and sorted(counts.values()) == [n//10]*10 and
                    all(sorted(Counter(r['category'] for r,g in zip(rows, labels, strict=True) if g == i).values())
                        == [n//100]*10 for i in range(10)) and
                    spec['panels'][role]['images'] == objhash(images) and
                    all(digest(Path(r['reference_image'])) == h for r,h in zip(rows, images, strict=True)),
                    'Wrong category balance, duplicate sample, or altered reference JPEG in ' + role)
            table[role] = dict(n=n, manifest=joint.proof(parent.OUT/(role+'.json')),
                               categories=counts, reference_jpegs=objhash(images), groups=objhash(labels.tolist()),
                               embeddings=joint.line.embedding_receipt(rows), row_seeds=objhash([[r['id'],r['seed']] for r in rows]))
    return dict(panels=table, excluded={k:dict(n=n, **joint.proof(ROOT/p)) for k,(p,n) in EXCLUDED.items()},
                overlap_counts=overlaps, reference_archive_sha256=archive_digest)


def register(*, verify=False):
    require(all(p.is_file() and digest(p) == h for p,h in REGISTERED.items()), 'Changed source study or R32 donor')
    spec, source_panels = parent.load()
    panels = {k: source_panels[k] for k in ('search','confirm')}
    audit = panel_audit(spec, panels)
    state = weights.prepare(verify=verify)
    impl = read(parent.OUT/'implementation.json')
    config = read(parent.CONFIG)
    matched = read(joint.OUT/'protocol.json')
    ex = read(DONOR/'execution.json')
    require(spec['scorer'] == joint.choice.policy() == matched['scorer'] and spec['settings'] == matched['settings'] == SETTINGS
            and ex['deterministic_reduction'] is False and ex['roles'][joint.BASE] == joint.BASE
            and read(parent.OUT/'search/execution.json')['deterministic_reduction'] is True
            and ex['impl'] == digest(parent.OUT/'implementation.json') and ex['manifest'] == audit['panels']['confirm']['manifest']['sha256']
            and ex['embeddings'] == matched['embeddings'] == audit['panels']['confirm']['embeddings']
            and ex['physical'][joint.BASE] == matched['physical'][joint.BASE] and matched['gains'][joint.BASE] == [0.,0.]
            and matched['state'] == impl['state'] == state['states']['r32']['state_fingerprint']
            and impl['native_config'] == digest(parent.CONFIG) and impl['protocol'] == digest(parent.OUT/'protocol.json')
            and config['state_fingerprint'] == impl['state'] and set(state['states']) == set(ARMS)
            and config['encoder_provenance'] == embedding_provenance('pixart')
            and config['torch'] == str(torch.__version__) and config['diffusers'] == version('diffusers')
            and len({v['state_fingerprint'] for v in state['states'].values()}) == 3
            and all(digest(ROOT / n) == h for n,h in impl['sources'].items())
            and all(digest(ROOT / 'src/blackwell_quant' / n) == h for n,h in config['runtime_sha256'].items())
            and all(digest(ROOT / 'artifacts/models/pixart' / n) == h for n,h in matched['model_files'].items()),
            'Incompatible ordinary parent, rank state, embeddings, model, graph, or evaluator')
    paths = [Path(__file__), Path(weights.__file__), Path(joint.__file__), Path(grid.__file__), Path(parent.__file__),
             Path(joint.line.__file__), Path(joint.poll.__file__), Path(verified_bank.__code__.co_filename),
             Path(lexical.__code__.co_filename), Path(verify_numbers.__code__.co_filename),
             Path(grid.timing_order.__code__.co_filename), Path(grid.orders.__code__.co_filename),
             Path(joint.groups.__code__.co_filename), ROOT/'scripts/search_fid_features.py',
             ROOT/'scripts/benchmark_frozen_runs.py', ROOT/'scripts/single_image_io.py']
    native_files = {k:digest(Path(find_spec(k).origin)) for k in ('nunchaku._C','nunchaku.models.linear',
                       'deepcompressor.backend.nunchaku.convert','deepcompressor.backend.nunchaku.utils')}
    plan = dict(library_files=native_files, versions={k:version(k) for k in ('diffusers','nunchaku','torch')}, model='PixArt-Σ', weights=joint.proof(weights.RECEIPT),
                state_fingerprints={a:state['states'][a]['state_fingerprint'] for a in ARMS},
                code={str(p.resolve().relative_to(ROOT)):digest(p) for p in paths}, model_files=matched['model_files'],
                native_runtime=config['runtime_sha256'], scorer=spec['scorer'], settings=SETTINGS, **audit,
                donor_files={str(p.relative_to(ROOT)):h for p,h in REGISTERED.items()}, search_tie_order=list(ARMS),
                objective='Lowest measured ordinary CleanFID100 to the real reference JPEGs among three frozen physical checkpoints; exact ties use the arm order.',
                confirmation='Hold out all 400 rows from selection. Always compare the search winner and both uniform ranks. Generate each distinct physical model once; reuse the verified ordinary SVD32 donor. No reselection.',
                origin='Development MJHQ-30K panels shared with trajectory_gain_fid_v1. Its search used fixed reduction; generate all three search arms anew. Its ordinary R32 confirmation result was previously public. Calibration and both original test registries are excluded by identity.',
                uncertainty='Ten balanced paired delete-groups; approximate t(9) intervals on winner minus each uniform control.',
                timing='RTX 5090 SM120. Interleave 3 warmup + 10 synchronized ordinary generate_one calls per distinct arm separately in search and confirmation. Static weights and pipeline selection are outside timing.')
    joint.bind(OUT/'protocol.json', plan, verify=verify)
    return plan, panels, state


def select(scores):
    require(set(scores) == set(ARMS), 'All three search FIDs are required')
    values = [scores[a]['fid'] for a in ARMS]
    require(np.isfinite(values).all(), 'Non-finite ordinary FID')
    return ARMS[int(np.argmin(values))]


def confirmation_arms(winner):
    require(winner in ARMS, 'Unknown selected arm')
    return list(dict.fromkeys(('r16', 'r32', winner)))


class Deployment:
    def __init__(self, arms, state):
        self.pipes = {}
        self.proofs = {}
        self.current = None
        for a in arms:
            pipe = load_pipeline('pixart', native_checkpoint=None)
            if self.pipes:
                pipe.vae = next(iter(self.pipes.values())).vae
            installed = replace_layers(pipe.transformer, ROOT/state['states'][a]['path'], 'native')
            self.proofs[a] = weights.readback(pipe.transformer, installed, a, state)
            pipe.transformer.eval().requires_grad_(False)
            pipe.vae.eval().requires_grad_(False)
            self.pipes[a] = pipe

    def activate(self, arm):
        self.current = self.pipes[arm]

    def image(self, arm, row):
        require(self.current is self.pipes[arm], 'Wrong active ordinary model')
        return generate_one(self.current, 'pixart', row, SETTINGS['resolution'], SETTINGS['steps'])


def donor(rows, plan, fresh_reference):
    """Open only the ordinary baseline and its reference, after freezing the search winner."""
    ex = read(DONOR/'execution.json')
    run = digest(DONOR/'execution.json')
    old = read(DONOR/'completion.json')
    r32 = joint.BASE
    require(old['status'] == 'measured' and old['n'] == len(rows) == 400 and old['run'] == run and
            old['roles'] == ex['roles'] and old['roles'][r32] == r32, 'Unmeasured or mismatched ordinary R32 donor')
    arms = list(dict.fromkeys(old['roles'].values()))
    order = grid.orders(rows, arms, 'masked-kv/confirm')
    require(objhash(order) == old['order_sha256'], 'Changed ordinary donor generation order')
    receipt_hashes, pngs = [], []
    for row in rows:
        path = DONOR/'rows'/(row['filename']+'.json')
        entry = read(path)
        png = DONOR/'images'/r32/(row['filename']+'.png')
        require(entry['run'] == run and entry['id'] == row['id'] and entry['seed'] == row['seed'] and
                entry['order'] == order[row['id']] and set(entry['images']) == set(arms) and
                entry['images'][r32] == digest(png), 'Different ordinary R32 generation at '+row['id'])
        receipt_hashes.append(digest(path))
        pngs.append(png)
    receipts = objhash(receipt_hashes)
    require(receipts == old['ordered_receipts_sha256'], 'Different ordered donor receipts')
    banks = {}
    for key, paths in ((r32, pngs), ('reference', [Path(r['reference_image']) for r in rows])):
        cache = DONOR/'features'/(key+'.npz')
        require(digest(cache) == old['feature_sha256'][key] == REGISTERED[cache], 'Changed ordinary donor bank '+key)
        meta = dict(plan['scorer'], run=run, source=key, ordered_receipts_sha256=receipts)
        banks[key] = verified_bank(cache, rows, paths, meta)
    require(np.array_equal(banks['reference'], fresh_reference), 'Real feature rows differ between sessions')
    verify_numbers(joint.fid_terms(banks[r32], fresh_reference), old['scores'][r32])
    proof = dict(execution=run, ordinary=True, completion=digest(DONOR/'completion.json'), ordered_rows=receipts,
                 reference=joint.proof(DONOR/'features/reference.npz'), generated=joint.proof(DONOR/'features'/(r32+'.npz')))
    return banks[r32], proof


def measure(stage, rows, plan, state, *, selected=None, verify=False):
    folder = OUT/stage
    arms = list(ARMS) if stage == 'search' else confirmation_arms(selected)
    fresh = arms if stage == 'search' else [a for a in arms if a != 'r32']
    cohort = plan['panels'][stage]
    ex = folder/'execution.json'
    joint.bind(ex, dict(protocol=digest(OUT/'protocol.json'), weights=plan['weights'], cohort=cohort,
                        stage=stage, settings=SETTINGS, ordinary=True, scorer=plan['scorer'], fresh=fresh,
                        timing_arms=arms, selection=None if stage=='search' else digest(OUT/'search/selection.json'),
                        generation_order=objhash(grid.orders(rows,fresh,'masked-kv/'+stage)),
                        timing_order=objhash(grid.timing_order(rows,arms))), verify=verify)
    run = digest(ex)
    deploy = None
    if not verify:
        parent.runtime()
        deploy = Deployment(arms,state)
        joint.bind(folder/'native_readback.json', dict(run=run, arms=deploy.proofs))
    proof = read(folder/'native_readback.json')
    require(proof['run'] == run and set(proof['arms']) == set(arms), 'Wrong physical arm readback')
    for a in arms:
        weights.validate_readback(proof['arms'][a], a, state)
    banks, measurement = grid.measure(folder, rows, fresh, run, plan['scorer'], deploy)
    require(measurement['order_sha256'] == read(ex)['generation_order'], 'Mismatched generation order')
    latency_path = folder/'latency.json'
    require(not verify or latency_path.is_file(), 'Missing registered timing session')
    seconds = grid.benchmark(folder, deploy, rows, arms, run)
    require(objhash(read(latency_path)['order']) == read(ex)['timing_order'], 'Changed timing order')
    common = dict(**measurement, native_readback=digest(folder/'native_readback.json'),
                  state_fingerprints={a:plan['state_fingerprints'][a] for a in arms},
                  median_seconds=seconds, latency=digest(latency_path))
    if stage == 'search':
        result = dict(**common, selected=select(measurement['scores']), tie_order=list(ARMS))
        path = folder/'selection.json'
    else:
        real = banks.pop('reference')
        banks['r32'], provenance = donor(rows, plan, real)
        labels = joint.groups(rows)
        paired = {a:grid.paired_estimates(banks[selected], banks[a], real, labels) for a in ('r16','r32')}
        scores = {a:joint.fid_terms(banks[a],real) for a in arms}
        for a in fresh:
            verify_numbers(scores[a], measurement['scores'][a])
        result = common | dict(status='measured', selected=selected, scores=scores, paired=paired,
                               groups=cohort['groups'], donor=provenance, selection=digest(OUT/'search/selection.json'))
        path = OUT/'results.json'
    require(not verify or path.is_file(), 'Missing frozen stage result')
    joint.poll.store_result(path,result)
    return read(path)


def publish(result):
    from matplotlib import use
    use('Agg')
    from matplotlib import pyplot as plt
    winner = result['selected']
    previous = read(OUT/'search/selection.json')
    lines = ['# PixArt-Σ 的原生 NVFP4 秩配置直接 FID 搜索', '',
             '固定 3 个完整权重，以 100 张普通生成图对相同 MJHQ 真实图的最低 CleanFID2048 选择一组。'
             '400 张确认样本与搜索样本不重叠。已有研究使用过这批开发提示词，并已公布同协议的 R32 确认分数。', '',
             '| 配置 | FID100 | 搜索延迟（秒/图） | FID400 | 确认延迟（秒/图） |',
             '| --- | ---: | ---: | ---: | ---: |']
    fig,ax = plt.subplots(figsize=(6.2,3.9),layout='constrained')
    for a, marker in zip(ARMS, ('o','s','D'), strict=True):
        visible = a in result['scores']
        confirmation = f"{result['scores'][a]['fid']:.4f} | {result['median_seconds'][a]:.4f}" if visible else '— | —'
        lines.append(f"| {LABEL[a]} | {previous['scores'][a]['fid']:.4f} | {previous['median_seconds'][a]:.4f} | {confirmation} |")
        if visible:
            ax.scatter(result['median_seconds'][a],result['scores'][a]['fid'],marker=marker,s=65,
                       label=LABEL[a]+(' (FID100 winner)' if a==winner else ''))
    lines.extend(['',f"搜索选中 **{LABEL[winner]}**。400 张的比较保留两个统一秩对照。", '',
                  '| 确认对比 | ΔFID400 | 配对近似 95% 区间 |','| --- | ---: | ---: |'])
    for a in ('r16','r32'):
        paired = result['paired'][a]
        lo,hi = paired['intervals']['fid']['approximate_t95']
        lines.append(f"| 赢家 − {LABEL[a]} | {paired['full']['delta']['fid']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines.extend(['','相同权重只生成、计时一次。R32 确认质量复用逐张核验过的普通生成图。'
                  '两批面板均在 RTX 5090 上使用 1024×1024、20 步、单图推理，每组分别交错预热 3 次、同步计时 10 次，表中为中位数。'
                  '配对区间使用 10 个按类均衡的删除组。','',
                  '[搜索结果](search/selection.json) · [确认结果](results.json) · [FID–Latency 图](fid_latency.png)',''])
    atomic_write_text(OUT/'report.md', '\n'.join(lines))
    ax.set(xlabel='Median latency (s/image)',ylabel='FID400',title='PixArt-Σ · 1024 px, 20 steps, RTX 5090')
    ax.grid(alpha=.22)
    ax.legend(frameon=False,fontsize=8)
    with NamedTemporaryFile(dir=OUT,suffix='.png',delete=False) as f:
        scratch=Path(f.name)
    try:
        fig.savefig(scratch,dpi=180)
        scratch.replace(OUT/'fid_latency.png')
    finally:
        plt.close(fig)
        scratch.unlink(missing_ok=True)


def run(stage):
    completed = OUT/'completion.json'
    if stage == 'verify':
        require(completed.is_file(), 'No completed rank FID experiment to verify')
    plan, panels, state = register(verify=(stage != 'prepare'))
    if stage == 'prepare':
        return
    selection_path = OUT/'search/selection.json'
    if stage in ('confirm','verify'):
        require(selection_path.is_file(), 'Complete direct ordinary FID100 selection before confirmation')
    search = measure('search',panels['search'],plan,state,verify=selection_path.exists())
    if stage == 'search':
        return
    replay = completed.is_file()
    result = measure('confirm',panels['confirm'],plan,state,selected=search['selected'],verify=replay)
    if not replay:
        publish(result)
    joint.bind(completed,dict(status='measured',protocol=digest(OUT/'protocol.json'),selection=digest(selection_path),
              selected=search['selected'],results=digest(OUT/'results.json'),report=digest(OUT/'report.md'),
              figure=digest(OUT/'fid_latency.png'), confirmations=confirmation_arms(search['selected']),
              new_search_images=300, new_confirmation_images=400*(len(result['scores'])-1), reused_r32_images=400),
              verify=replay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','search','confirm','run','verify'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.rank_fid.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.stage)
