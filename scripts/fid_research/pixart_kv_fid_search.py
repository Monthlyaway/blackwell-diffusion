"""Choose static native text K/V corrections by measured FID200 and deploy on 800 fresh prompts."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.research.scope_control import install_scope, protected_text_kv
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, generate_one, load_pipeline
from confirm_pixart_terminal import policy
from pixart_bias_search import score_precision
from pixart_fid_kid_panel400 import orders
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, groups, objhash, paired_estimates
from pixart_scope_baselines400 import timing_order, validate_timing
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import pack_up
from promote_pixart import complete_references
from run_experiments import state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import atomic_save_png

OUT = ROOT / 'results/pixart/masked_kv_fid_v1'
BASE, MIXED = 'svd32', 'svd32_kv_bf16'
POINTS = {BASE:(0., 0.), 'keys':(1., 0.), 'values':(0., 1.), 'keys_values':(1., 1.), 'half_keys_values':(.5, .5)}
KV = [f'transformer_blocks.{i}.attn2.to_{kind}' for i in range(28) for kind in ('k', 'v')]


def bind(plan):
    from pixart_kv_fid_panel import __file__ as panel_file
    from pixart_text_kv_calibrate import OUT as fit_dir, __file__ as fit_file
    cfg = read(CONFIG)
    if (plan['candidates'] != [list(g) for g in POINTS.values()] or plan['scorer'] != policy()
            or plan['source_config_sha256'] != digest(CONFIG) or cfg['encoder_provenance'] != embedding_provenance('pixart')
            or (cfg['execution_kind'], cfg['backend'], cfg['batch_size'], cfg['resolution'], cfg['denoising_steps'])
                != ('native', 'native', 1, 1024, 20)
            or plan['settings'] != {'resolution':1024, 'steps':20, 'guidance':4.5, 'batch':1,
                                    'generation_matmul_tf32':False, 'generation_cudnn_tf32':True}
            or state_fingerprint(STATE) != cfg['state_fingerprint']
            or any(digest(ROOT/'src/blackwell_quant'/k) != v for k,v in cfg['runtime_sha256'].items())
            or any(digest(OUT/(stage+str(n)+'.json')) != plan[stage+'_manifest_sha256'] for stage,n in [('search',200),('confirm',800)])):
        raise ValueError('Native source, study settings or manifest changed')
    scripts = Path(__file__).resolve().parent
    paths = [Path(__file__).resolve(), Path(panel_file), Path(fit_file), CONFIG.with_name('layer_metadata.json'),
             *(scripts/k for k in ('pixart_terminal_up.py','pixart_fid_kid_panel400.py','pixart_last_step_paired2000.py',
               'pixart_scope_baselines400.py','pixart_bias_search.py','confirm_pixart_terminal.py','promote_pixart.py')),
             ROOT/'src/blackwell_quant/research/scope_control.py', ROOT/'scripts/search_fid_features.py',
             ROOT/'scripts/single_image_io.py', ROOT/'src/blackwell_quant/evaluation.py']
    fit_plan = read(fit_dir/'protocol.json')
    if (fit_plan['source_config_sha256'] != digest(CONFIG) or fit_plan['layer_names'] != KV
            or (fit_plan['fit_count'],fit_plan['diagnostic_count']) != (250,60)
            or any(digest(ROOT/k) != v for k,v in fit_plan['source'].items())):
        raise ValueError('Calibrator differs from the registered native K/V fit')
    model_files = read(OUT.parent/'fullpanel_up_fid400_v1/design.json')['design']['deployed_model_files']
    if any(digest(ROOT/'artifacts/models/pixart'/k) != v for k,v in model_files.items()):
        raise ValueError('Model, VAE or scheduler changed')
    path = OUT/'implementation.json'
    if not path.exists() and (OUT/'search/execution.json').exists():
        raise ValueError('Bind code before starting the search')
    record(path, dict(protocol_sha256=digest(OUT/'protocol.json'), sources={str(p.relative_to(ROOT)):digest(p) for p in paths},
                      model_files=model_files, calibration_protocol_sha256=digest(fit_dir/'protocol.json')), immutable=True)
    return digest(path)


def candidate_weights(original, proposed):
    if set(original) != set(KV) or set(proposed) != set(KV):
        raise ValueError('Expected 28 native keys and 28 native values')
    weights, ids, aliases = {}, {}, {}
    for label, gains in POINTS.items():
        packed = {}
        for name in KV:
            a, b = original[name], proposed[name]
            if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != (1152,32) or b.shape != a.shape:
                raise ValueError(f'Invalid calibrated up matrices at {name}')
            gain = gains[int(name.endswith('to_v'))]
            logical = (a.double() + gain*(b.double()-a.double())).bfloat16()
            packed[name] = pack_up(logical)
        signature = objhash({name:sha_tensor(x) for name,x in packed.items()})
        aliases[label] = ids.setdefault(signature, label)
        if label == aliases[label]:
            weights[label] = packed
    return weights, aliases, {arm:signature for signature,arm in ids.items()}


class Deployment:
    """Install all 56 physical matrices outside generation. Ordinary calls use the unmodified model forward."""
    def __init__(self, weights, mixed):
        self.native = load_pipeline('pixart')
        expected = read(CONFIG.with_name('layer_metadata.json'))
        actual = install_scope(self.native.transformer, STATE, 'pixart', 'all')
        if len(expected) != 280 or expected != actual or {n for n in actual if protected_text_kv(n)} != set(KV):
            raise ValueError('Unexpected native projection set')
        self.target = {k:self.native.transformer.get_submodule(k).native.proj_up for k in KV}
        if any(not torch.equal(weights[BASE][n], p.detach().cpu()) for n,p in self.target.items()):
            raise ValueError('Calibrated baseline differs from the deployed packed weights')
        self.weights = {k:{n:x.to(self.target[n].device) for n,x in bank.items()} for k,bank in weights.items()}
        self.current = None
        for arm,bank in weights.items():
            self.activate(arm)
            if any(not torch.equal(self.target[n].detach().cpu(), x) for n,x in bank.items()):
                raise ValueError(f'Packed readback failed for {arm}')
        self.native.transformer.eval().requires_grad_(False)
        self.native.vae.eval().requires_grad_(False)
        self.mixed = None
        if mixed:
            self.mixed = load_pipeline('pixart')
            t = self.mixed.transformer
            original_kv = {n:t.get_submodule(n) for n in KV}
            meta = install_scope(t, STATE, 'pixart', 'text_kv_bf16')
            if (set(meta) != set(expected) or any(meta[n] != expected[n] for n in meta if n not in original_kv)
                    or any(meta[n]['execution_kind'] != 'bf16_protected' or not meta[n]['original_module_restored']
                           or t.get_submodule(n) is not v or v.weight.dtype != torch.bfloat16 for n,v in original_kv.items())):
                raise ValueError('Protected K/V deployment differs from the matched 224-layer native baseline')
            t.eval().requires_grad_(False)
            self.mixed.vae.eval().requires_grad_(False)

    @torch.no_grad()
    def activate(self, arm):
        if arm != MIXED and self.current != arm:
            for name,p in self.target.items():
                p.copy_(self.weights[arm][name])
            self.current = arm

    def image(self, arm, row):
        if arm != MIXED and arm != self.current:
            raise ValueError('Arm is not installed')
        return generate_one(self.mixed if arm == MIXED else self.native, 'pixart', row, 1024, 20)


def row_images(folder, row, order, run, deployment=None):
    receipt = folder/'rows'/(row['filename']+'.json')
    paths = {a:folder/'images'/a/(row['filename']+'.png') for a in order}
    identity = dict(run=run, id=row['id'], seed=row['seed'], order=order)
    if receipt.is_file():
        prev = read(receipt)
        if {k:prev[k] for k in identity} != identity or set(prev['images']) != set(paths):
            raise ValueError('Row receipt belongs to another run')
        if all(p.is_file() and digest(p) == prev['images'][a] for a,p in paths.items()):
            return digest(receipt)
    if deployment is None:
        raise ValueError(f'Frozen search image or receipt changed at {receipt}')
    hashes = {}
    for a,p in paths.items():
        deployment.activate(a)
        image = deployment.image(a,row)
        if image.mode != 'RGB' or image.size != (1024,1024):
            raise ValueError('Unexpected image format')
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_save_png(image,p)
        hashes[a] = digest(p)
    record(receipt, dict(**identity, images=hashes))
    return digest(receipt)


def measure(folder, rows, arms, run, scorer, deployment=None):
    order = orders(rows, arms, 'masked-kv/'+folder.name)
    hashes = []
    for i,row in enumerate(rows):
        hashes.append(row_images(folder, row, order[row['id']], run, deployment))
        if deployment is not None and (i+1)%50 == 0:
            print('K/V', folder.name, i+1, '/', len(rows), flush=True)
    receipts = objhash(hashes)
    ev = ImageEvaluator(device='cuda', batch_size=8) if deployment is not None else None
    banks, sources = {}, {}
    for arm in ['reference', *arms]:
        paths = [Path(r['reference_image']) if arm == 'reference' else folder/'images'/arm/(r['filename']+'.png') for r in rows]
        path = folder/'features'/(arm+'.npz')
        meta = dict(run=run, source=arm, ordered_receipts_sha256=receipts)
        if ev is None:
            if not path.is_file():
                raise ValueError('Missing frozen search features')
            # Recompute only from the previously scored physical images and feature bytes.
            with np.load(path, allow_pickle=False) as f:
                bank = f['features']
                if (f['ids'].tolist() != [r['id'] for r in rows] or bank.shape != (len(rows),2048)
                        or bank.dtype != np.float32 or not np.isfinite(bank).all()
                        or json.loads(str(f['provenance'])) != dict(scorer, **meta, image_hashes=[digest(p) for p in paths])):
                    raise ValueError('Search features or references changed after freezing')
        else:
            with score_precision():
                bank = cache_features(path, ev, rows, paths, scorer, meta)
        banks[arm], sources[arm] = bank, digest(path)
    scores = {arm:fid_terms(banks[arm],banks['reference']) for arm in arms}
    return banks, dict(run=run, n=len(rows), ordered_receipts_sha256=receipts, feature_sha256=sources,
                       order_sha256=objhash(order), scores=scores)


def choice(report, aliases, physical):
    scores = [report['scores'][aliases[arm]]['fid'] for arm in POINTS]
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite search FID')
    selected = list(POINTS)[int(np.argmin(scores))]
    return dict(**report, selected=selected, gains=list(POINTS[selected]), winner=aliases[selected],
                physical_sha256=physical, aliases=aliases)


def benchmark(folder, deployment, rows, arms, run):
    schedule = timing_order(rows,arms)
    path = folder/'latency.json'
    if not path.exists():
        samples = {a:[] for a in arms}
        for i,r in enumerate(rows[:13]):
            for a in schedule[r['id']]:
                exclusive()
                deployment.activate(a)
                torch.cuda.synchronize()
                start = time.perf_counter()
                image = deployment.image(a,r)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                del image
                if i>=3:
                    samples[a].append(dict(id=r['id'], seed=r['seed'], seconds=elapsed))
        record(path, dict(run=run, warmup=3, timed=10, order=schedule, samples=samples,
               median_seconds={a:median(s['seconds'] for s in v) for a,v in samples.items()}), immutable=True)
    result = read(path)
    validate_timing(result, arms, rows, run, schedule)
    return result['median_seconds']


def execute(stage, plan, search, confirm, impl):
    from pixart_text_kv_calibrate import OUT as fit_dir, load_calibration
    if '5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (12,0):
        raise ValueError('Require the target RTX 5090')
    exclusive()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    fit = fit_dir/'completion.json'
    done = read(fit)
    if (done['status'] != 'measured' or done['native_layer_count'] != 56 or done['diagnostic_count'] != 60
            or any(done[k] != digest(fit_dir/f) for k,f in [('protocol_sha256','protocol.json'), ('fit_sha256','fit.json'),
                           ('checkpoint_sha256','weights.safetensors'), ('native_contract_sha256','native_contract.json')])):
        raise ValueError('Incomplete or changed K/V fit')
    calibrated = load_calibration()
    weights, aliases, physical = candidate_weights({k:v[0] for k,v in calibrated.items()},
                                                   {k:v[1] for k,v in calibrated.items()})
    identity = dict(implementation_sha256=impl, protocol_sha256=digest(OUT/'protocol.json'), fit_sha256=digest(fit),
                    gpu=torch.cuda.get_device_name(), native_config_sha256=digest(CONFIG), packed_weights=physical,
                    aliases=aliases, matmul_tf32=False, cudnn_tf32=True)
    rows = search if stage=='search' else confirm
    arms = list(weights)
    roles = None
    if stage=='confirm':
        sf = OUT/'search'
        search_run = read(sf/'execution.json')
        if any(search_run[k] != v for k,v in identity.items()):
            raise ValueError('Search weights or deployment changed')
        _, frozen = measure(sf, search, arms, digest(sf/'execution.json'), plan['scorer'])
        selection = choice(frozen,aliases,physical)
        if selection != read(OUT/'selection.json'):
            raise ValueError('Frozen selection differs from actual search FID')
        roles = {BASE:BASE,'fid':selection['winner'],MIXED:MIXED}
        arms = list(dict.fromkeys(roles.values()))
        identity['selection_sha256'] = digest(OUT/'selection.json')
    folder = OUT/stage
    archive = complete_references(rows)
    refs = objhash([digest(Path(r['reference_image'])) for r in rows])
    if archive != plan['archive_sha256'] or refs != plan[stage+'_reference_ordered_sha256']:
        raise ValueError('Reference images differ from the registered ordinary panel')
    cache = encode_manifest('pixart',rows,encoder_override=str(T5))
    deployment = Deployment({a:weights[a] for a in arms if a!=MIXED}, mixed=MIXED in arms)
    record(folder/'execution.json',dict(**identity, stage=stage, arms=arms, manifest_sha256=plan[stage+'_manifest_sha256'],
           archive_sha256=archive, embeddings_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows]),
           reference_sha256=refs),immutable=True)
    run = digest(folder/'execution.json')
    banks, report = measure(folder, rows, arms, run, plan['scorer'], deployment)
    if stage=='search':
        result = choice(report,aliases,physical)
        record(OUT/'selection.json',result,immutable=True)
        print('K/V search FID', {a:v['fid'] for a,v in report['scores'].items()}, 'selected',result['selected'],flush=True)
        return
    labels = groups(rows)
    if any(sorted(Counter(r['category'] for r,l in zip(rows,labels) if l==g).values()) != [8]*10 for g in range(10)):
        raise ValueError('Unbalanced confirmation delete groups')
    times = benchmark(OUT,deployment,rows,arms,run)
    contrasts = {f'{a}_minus_{b}':paired_estimates(banks[roles[a]],banks[roles[b]],banks['reference'],labels)
                 for a,b in [('fid',BASE),('fid',MIXED),(BASE,MIXED)]}
    record(OUT/'confirmation.json',dict(**report, roles=roles, contrasts=contrasts, delete_labels_sha256=objhash(labels.tolist()),
           median_seconds=times, selection_sha256=identity['selection_sha256'], latency_sha256=digest(OUT/'latency.json')),immutable=True)
    record(OUT/'completion.json',dict(status='measured', n=len(rows), run=run, selection_sha256=identity['selection_sha256'],
           confirmation_sha256=digest(OUT/'confirmation.json'), latency_sha256=digest(OUT/'latency.json'),
           unique_arms=len(arms), new_confirmation_images=len(arms)*len(rows)),immutable=True)


def main():
    from pixart_kv_fid_panel import register
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','search','confirm'])
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'.driver.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, search, confirm = register()
        if len(search) != 200 or len(confirm) != 800:
            raise ValueError('Changed panel count')
        impl = bind(plan)
        if args.stage != 'prepare':
            execute(args.stage,plan,search,confirm,impl)


if __name__=='__main__':
    main()
