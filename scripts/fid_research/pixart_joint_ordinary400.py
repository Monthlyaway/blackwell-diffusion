"""Reconcile eight frozen PixArt policies on their original FID400 and benchmark them together."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from statistics import median
import time

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.runtime import generate_one, load_pipeline, target_layers
from compare_flux_supervisors import read_feature
import pixart_search_reference_choice as choice
import pixart_physical_line_search as line
from pixart_gain_fid_context import array_sha
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record
from search_fid_features import fid_terms

parent, grid, fd, poll = choice.parent, choice.grid, choice.fd, choice.poll
ROOT = parent.ROOT
OUT = parent.OUT.parent / 'joint_ordinary400_v1'
DESIGN = '969da3867850aa63574e2d2d51cac06f7486a86553c6be8b98c0fb5f1fa17e4e'
BASE, CENTER, MIXED, BF16 = parent.BASE, parent.CENTER, grid.MIXED, 'bf16'
ROLES = (BASE, CENTER, 'full', 'terminal', MIXED, 'fixed_reference', 'physical_fd', 'poll')
STUDIES = {'trajectory':parent.OUT, 'fixed_reference':choice.OUT, 'physical_fd':fd.OUT, 'poll':poll.OUT}
read = parent.read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def proof(path):
    return {'path':str(path.relative_to(ROOT)), 'sha256':digest(path)}


def representatives(physical):
    seen = {}
    return {a:seen.setdefault(h, a) for a,h in physical.items()}


def bind(path, data, *, verify=False):
    if path.exists():
        require(data == read(path), f'Changed binding at {path}')
    elif verify:
        raise FileNotFoundError(path)
    else:
        record(path, data, immutable=True)


def register(*, verify=False):
    design = read(OUT/'design.json')
    require(digest(OUT/'design.json') == DESIGN and design['roles'] == list(ROLES)
            and all(digest(ROOT/k) == v for k,v in design['sources'].items()), 'Changed joint FID400 design or selections')
    spec, panels = parent.load()
    rows = panels['confirm']
    labels = groups(rows)
    require(spec['scorer'] == choice.policy() and len(rows) == 400 and len(set(labels)) == 10 and
            all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==j).values())==[4]*10
                for j in range(10)), 'Changed canonical scorer or deletion cohort')
    trajectories = read(parent.OUT/'search/selection.json')
    selected = read(choice.OUT/'selection.json')
    diff = read(fd.OUT/'search/selection.json')
    endpoint = read(poll.OUT/'search/selection.json')
    winners = trajectories['winners']
    require(winners == parent.choose(trajectories['points'],trajectories['aliases'],trajectories['scores'])
            and selected['winners'] == {k:choice.best(s) for k,s in selected['scores'].items()}
            and selected['points'] == trajectories['points'] and selected['physical'] == trajectories['physical']
            and diff['winner'] == fd.winner(diff['scores']) and endpoint['winner'] == poll.query_winner(endpoint['scores']),
            'Published policy search decisions changed')
    choices = {BASE:BASE, CENTER:CENTER, **winners, MIXED:MIXED, 'fixed_reference':selected['winners'][choice.LARGE],
               'physical_fd':diff['winner'], 'poll':endpoint['winner']}
    inputs = {k:trajectories for k in (BASE,CENTER,'full','terminal')} | {
        'fixed_reference':selected,'physical_fd':diff,'poll':endpoint}
    points = {a:inputs[a]['points'][choices[a]] for a in ROLES if a!=MIXED}
    bank, _, physical = parent.packed_weights(points)
    require(all(physical[a] == inputs[a]['physical'][choices[a]] for a in points), 'Freshly packed physical weights disagree')
    cfg = read(parent.CONFIG)
    native = read(parent.OUT/'implementation.json')
    metadata_path = parent.CONFIG.with_name('layer_metadata.json')
    target_names = sorted(read(metadata_path))
    model = read(grid.OUT/'implementation.json')['model_files']
    require(len(target_names)==280 and set(grid.KV)<=set(target_names) and native['protocol']==digest(parent.OUT/'protocol.json')
            and native['native_config']==digest(parent.CONFIG) and parent.state_fingerprint(parent.STATE)==native['state']
            and all(digest(ROOT/k)==v for k,v in native['sources'].items())
            and all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in cfg['runtime_sha256'].items())
            and all(digest(ROOT/'artifacts/models/pixart'/k)==v for k,v in model.items()),
            'Changed PixArt model, target layout, NVFP4 state or runtime')
    physical[MIXED] = objhash(dict(model=model,native_state=native['state'],bf16_protected=sorted(grid.KV)))
    physical = {a:physical[a] for a in ROLES}
    aliases = representatives(physical)
    arms = list(dict.fromkeys(aliases.values()))+[BF16]
    impl_sources = [Path(__file__).resolve(),Path(choice.__file__),Path(fd.__file__),Path(poll.__file__),Path(poll.ev.__file__),
                    Path(grid.__file__),Path(parent.__file__),Path(line.__file__),Path(__file__).with_name('pixart_scope_baselines400.py'),
                    ROOT/'scripts/search_fid_features.py',ROOT/'scripts/benchmark_frozen_runs.py',
                    ROOT/'src/blackwell_quant/research/scope_control.py',ROOT/'src/blackwell_quant/native.py',ROOT/'src/blackwell_quant/runtime.py']
    impl_sources.extend(Path(__file__).with_name(name+'.py') for name in (
        'pixart_last_step_paired2000','pixart_fid_kid_panel400','pixart_gain_fid_context','confirm_pixart_terminal','compare_flux_supervisors'))
    plan = dict(design=DESIGN, roles=list(ROLES), choices=choices, gains=points|{MIXED:None}, physical=physical,
                role_to_arm=aliases, timing_arms=arms, bf16_physical=objhash(dict(model=model,bf16_targets=target_names)),
                settings=spec['settings'], scorer=spec['scorer'], manifest=proof(parent.OUT/'confirm.json'),
                embeddings=line.embedding_receipt(rows), row_seed_sha256=objhash([[r['id'],r['seed']] for r in rows]),
                group_sha256=objhash(labels.tolist()), reference_jpegs=spec['panels']['confirm']['images'],
                timing_rows=[dict(id=r['id'],seed=r['seed']) for r in rows[:13]], timing_order=grid.timing_order(rows,arms),
                timing_scope='Synchronized ordinary generate_one, including embedding load/transfer, denoising, VAE and PIL conversion; preloaded models and static arm activation outside the clock',
                state=native['state'], model_files=model, layer_metadata=proof(metadata_path),sources={str(p.relative_to(ROOT)):digest(p) for p in impl_sources})
    bind(OUT/'protocol.json',plan,verify=verify)
    return plan, spec, rows, bank


def distributions(banks, real, labels):
    labels = np.asarray(labels)
    require(len(labels)==len(real) and set(labels.tolist())==set(range(10)) and all(len(x)==len(real) for x in banks.values()),
            'Paired deletion requires ten aligned groups')
    scores = {a:fid_terms(x,real) for a,x in banks.items()}
    drop = {a:np.asarray([fid_terms(x[labels!=g],real[labels!=g])['fid'] for g in range(10)]) for a,x in banks.items()}
    paired = {}
    for arm in banks:
        paired[arm] = {}
        for ctrl in (BASE,CENTER):
            diff = drop[arm]-drop[ctrl]
            delta = scores[arm]['fid']-scores[ctrl]['fid']
            se = float(np.sqrt(.9*np.square(diff-diff.mean()).sum()))
            margin = float(t.ppf(.975,9))*se
            paired[arm][ctrl] = dict(delta=delta,delete_group_deltas=diff.tolist(),se=se,approximate_t95=[delta-margin,delta+margin])
    return scores, paired


def check_fields(data, expected, where):
    require(all(data.get(k)==v for k,v in expected.items()), f'Changed {where} source receipt')


def checked_extra(root, spec, rows, plan, reference, catalog, available, kind, common_ref, peers):
    """Read-only verification of the fixed-reference and observed-endpoint confirmation sources."""
    folder = root/'confirm'
    done, path = folder/'completion.json', folder/'execution.json'
    result, ex = read(done), read(path)
    search = root/('selection.json' if kind=='fixed_reference' else 'search/selection.json')
    exkeys = dict(manifest=plan['manifest']['sha256'],embeddings=plan['embeddings'],reduction='ordinary',
                  selection=digest(search),impl=digest(root/'implementation.json'),reference_sha256=common_ref)
    shared = dict(n=400,status='measured',stage='confirm',run=digest(path),selection=digest(search),manifest=exkeys['manifest'],
                  impl=exkeys['impl'],reference_sha256=common_ref)
    if kind=='fixed_reference':
        selected = read(search)
        tags = {choice.LARGE:'fixed_reference',choice.MATCHED:'full',BASE:BASE,CENTER:CENTER}
        roles = {choice.LARGE:selected['winners'][choice.LARGE],choice.MATCHED:selected['winners'][choice.MATCHED],BASE:BASE,CENTER:CENTER}
        require(roles[choice.MATCHED]==plan['choices']['full'], 'Changed matched-100 incumbent')
        check_fields(ex,dict(roles=roles,scorer=spec['scorer'],parent=peers['parent'],
            parent_execution=digest(parent.OUT/'confirm/execution.json'),design=choice.DESIGN),'fixed-reference ordinary')
        check_fields(result,dict(roles=roles,real_n=len(reference),parent=peers['parent'],design=choice.DESIGN),'fixed-reference measured')
        fresh_field = 'new_arms'
    else:
        tags = {poll.POLL:'poll',CENTER:CENTER,poll.EXTRAPOLATED:'physical_fd'}
        points = {BASE:plan['gains'][BASE],**{label:plan['gains'][a] for label,a in tags.items()}}
        check_fields(ex,dict(peers=peers,stage='confirm',points=points,fit=digest(root/'fit.json')),'poll ordinary')
        check_fields(result,dict(peers=peers,points=points,selected_physical=plan['physical']['poll'],
            reduction='ordinary',fit=digest(root/'fit.json')),'poll measured')
        fresh_field = 'generated'
    hashes = {label:plan['physical'][arm] for label,arm in tags.items()}
    mapping, needed = fd.routing(list(tags),hashes,available)
    check_fields(ex,dict(**exkeys,physical=hashes,**{fresh_field:needed}),kind)
    check_fields(result,dict(**shared,physical=hashes,new_images=len(rows)*len(needed)),kind)
    require(set(result['scores'])==set(tags) and set(result['sources'])==set(tags), 'Changed extra scored labels')
    if kind=='fixed_reference':
        check_fields(ex,dict(mapping={k:list(v) for k,v in mapping.items()}),kind)
    if needed:
        fresh, report = grid.measure(folder,rows,needed,digest(path),spec['scorer'],deployment=None)
        for arm in needed:
            catalog[hashes[arm]] = (fresh[arm],folder,arm,report['feature_sha256'][arm])
    for label,h in hashes.items():
        matrix, source, arm, sha = catalog[h]
        f = source/'features'/(arm+'.npz')
        sr = result['sources'][label]
        expected = (dict(arm=arm,path=str(f.relative_to(ROOT)),sha256=sha) if kind=='fixed_reference'
                    else dict(features=str(f.relative_to(ROOT)),feature_sha256=sha))
        require(sr==dict(**expected,physical=h), 'Wrong generated archive for '+label)
        score = fid_terms(matrix,reference)
        published = result['scores'][label]
        require(published.keys()==score.keys() and all(abs(published[k]-v)<=1e-7 for k,v in score.items()),
                'Canonical FID differs from published '+label)
    timing = result['timing']
    path = ROOT/timing['path']
    raw = read(path)
    source_root = path.parent.parent
    require(source_root in (root,fd.OUT,parent.OUT) and path==source_root/'confirm/latency.json'
            and timing['sha256']==digest(path) and timing['session']==digest(path.parent/'execution.json'),
            'Changed source timing receipt')
    clock_arms = list(raw['samples'])
    grid.validate_timing(raw,clock_arms,rows,timing['session'],grid.timing_order(rows,clock_arms))
    require(set(timing['arm'])==set(tags) and timing['seconds']=={k:raw['median_seconds'][v] for k,v in timing['arm'].items()},
            'Published source latency changed')


def quality(plan,spec,rows):
    for root in STUDIES.values():
        if not (root/'confirm/completion.json').is_file():
            raise FileNotFoundError(root/'confirm/completion.json')
    catalog, real, refhash, controls, peers = poll.ev.peer_banks('confirm',spec,rows,plan['embeddings'])
    reference_path = parent.OUT/'confirm/features/reference.npz'
    base = read(parent.OUT/'confirm/completion.json')
    fd_result = read(fd.OUT/'confirm/completion.json')
    check_fields(fd_result,dict(status='measured',selection=digest(fd.OUT/'search/selection.json')),'FD ordinary')
    require(refhash==digest(reference_path) and controls['finite_difference']==plan['gains']['physical_fd'] and
            fd_result['physical']['secant']==plan['physical']['physical_fd'], 'Changed FD selection or canonical reference')
    main_hashes = {h:label for h,(_,folder,label,_) in catalog.items() if folder == parent.OUT/'confirm'}
    diff_hashes = {h:label for h,(_,_,label,_) in catalog.items()}
    # Verify the fresh sources independently. Their upstream protocols cannot borrow banks from one another.
    fixed_catalog = {h:catalog[h] for h in main_hashes}
    poll_catalog = dict(catalog)
    checked_extra(choice.OUT,spec,rows,plan,real,fixed_catalog,main_hashes,'fixed_reference',refhash,peers)
    checked_extra(poll.OUT,spec,rows,plan,real,poll_catalog,diff_hashes,'poll',refhash,peers)
    catalog = {**poll_catalog, **catalog, **fixed_catalog}
    for source in (fd.OUT,parent.OUT):
        poll.borrowed_clock(source,rows,{})
    mixed_path = parent.OUT/'confirm/features'/(MIXED+'.npz')
    mixed_hash = base['feature_sha256'][MIXED]
    mixed,_ = read_feature(mixed_path,rows,mixed_hash,spec['scorer'])
    catalog[plan['physical'][MIXED]] = (mixed,mixed_path.parent.parent,MIXED,mixed_hash)
    banks, sources = {}, {}
    for arm in dict.fromkeys(plan['role_to_arm'].values()):
        matrix, folder, a, h = catalog[plan['physical'][arm]]
        banks[arm] = matrix
        f = folder/'features'/(a+'.npz')
        sources[arm] = dict(path=str(f.relative_to(ROOT)),sha256=h)
    scores, paired = distributions(banks,real,groups(rows))
    for role,a in base['roles'].items():
        require(abs(scores[plan['role_to_arm'][role]]['fid']-base['scores'][a]['fid'])<1e-7,'Changed ordinary parent FID')
    upstream = {k:proof(v/'confirm/completion.json') for k,v in STUDIES.items()}
    return dict(reference=proof(reference_path),reference_array_sha256=array_sha(real),quality_sources=upstream,
                sources=sources,scores=scores,paired=paired)


def check_layout(proof, expected):
    all_names, protected = set(expected), set(grid.KV)
    require(len(all_names)==280 and len(protected)==56 and protected<=all_names, 'Unexpected PixArt target layout')
    target = dict(native=all_names, mixed_native=all_names-protected, mixed_bf16=protected, bf16=all_names)
    require(set(target)==set(proof) and all(proof[k]==sorted(v) for k,v in target.items()),
            'Changed full BF16, all-native or mixed native/BF16 target layout')


def device_layout(transformer, expected):
    native, raw = [], []
    for name in expected:
        layer = transformer.get_submodule(name)
        if isinstance(layer,NativeQuantLinear):
            m = layer.native
            require(isinstance(m,parent.SVDQW4A4Linear) and m.precision=='nvfp4' and m.rank==32 and
                    m.qweight.is_cuda and m.proj_up.is_cuda and m.proj_down.is_cuda and
                    m.proj_up.dtype==m.proj_down.dtype==torch.bfloat16,'Unexpected rank or precision at '+name)
            native.append(name)
        else:
            require(isinstance(layer,torch.nn.Linear) and layer.weight.dtype==torch.bfloat16 and layer.weight.is_cuda,
                    'Expected original CUDA BF16 projection at '+name)
            raw.append(name)
    native_modules = {k for k,v in transformer.named_modules() if isinstance(v,NativeQuantLinear)}
    require(native_modules==set(native), 'Unregistered native targets')
    return sorted(native),sorted(raw)


def timing_summary(raw, arms, rows, run):
    order = grid.timing_order(rows,arms)
    grid.validate_timing(raw,arms,rows,run,order)
    warmup = raw['warmup_samples']
    require(len(rows)>=13 and set(warmup)==set(arms) and BF16 in arms and
            all([(s['id'],s['seed']) for s in warmup[a]]==[(r['id'],r['seed']) for r in rows[:3]]
                and all(np.isfinite(s['seconds']) and s['seconds']>0 for s in warmup[a]) for a in arms),
            'Changed warmup rows, seeds or timings')
    result = {}
    for a in arms:
        seconds = sorted(s['seconds'] for s in raw['samples'][a])
        elapsed = raw['median_seconds'][a]
        result[a] = dict(median_seconds=elapsed,min_seconds=seconds[0],max_seconds=seconds[-1],
                         order_statistic_2_to_9_seconds=[seconds[1],seconds[-2]],
                         bf16_speedup=raw['median_seconds'][BF16]/elapsed)
    return result


def benchmark(plan, rows, bank, run):
    parent.runtime()
    expected = sorted(read(parent.CONFIG.with_name('layer_metadata.json')))
    core = grid.Deployment(bank,mixed=True)
    bf16 = load_pipeline('pixart',native_checkpoint=None)
    native, supposedly_raw = device_layout(core.native.transformer,expected)
    mixed_native,mixed_bf16 = device_layout(core.mixed.transformer,expected)
    supposedly_native,bf16_names = device_layout(bf16.transformer,expected)
    require(not supposedly_raw and not supposedly_native and set(target_layers(bf16.transformer))==set(expected),
            'Full-precision and native target sets differ from the registered deployment')
    layout = dict(native=native,mixed_native=mixed_native,mixed_bf16=mixed_bf16,bf16=bf16_names)
    check_layout(layout,expected)
    loaded = {}
    for arm in bank:
        core.activate(arm)
        loaded[arm] = objhash({k:parent.sha_tensor(x.detach().cpu()) for k,x in core.target.items()})
        require(loaded[arm]==plan['physical'][arm], 'Native device K/V readback differs for '+arm)
    arms, order = plan['timing_arms'], plan['timing_order']
    samples, warmup = ({a:[] for a in arms} for _ in range(2))
    device = dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                  cuda=torch.version.cuda,torch=str(torch.__version__),layout=layout,loaded=loaded,
                  exclusive_policy='nvidia-smi no other compute PID before every generation')
    start = time.perf_counter()
    for i,row in enumerate(rows[:13]):
        for arm in order[row['id']]:
            grid.exclusive()
            if arm!=BF16:
                core.activate(arm)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            image = generate_one(bf16,'pixart',row,1024,20) if arm==BF16 else core.image(arm,row)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t0
            require(image.mode=='RGB' and image.size==(1024,1024), 'Ordinary generation returned a bad image')
            del image
            (warmup if i<3 else samples)[arm].append(dict(id=row['id'],seed=row['seed'],seconds=elapsed))
        print('Joint timing row', i+1, '/ 13',flush=True)
    duration = time.perf_counter()-start
    raw = dict(run=run,warmup=3,timed=10,order=order,warmup_samples=warmup,samples=samples,device=device,
               median_seconds={a:median(x['seconds'] for x in v) for a,v in samples.items()},session_wall_seconds=duration)
    timing_summary(raw,arms,rows,run)
    record(OUT/'latency.json',raw,immutable=True)


def completed(plan, rows, measured, run):
    clock = OUT/'latency.json'
    raw = read(clock)
    arms = plan['timing_arms']
    times = timing_summary(raw,arms,rows,run)
    device = raw['device']
    expected = sorted(read(ROOT/plan['layer_metadata']['path']))
    check_layout(device['layout'],expected)
    native = {a:plan['physical'][a] for a in arms if a not in (BF16,MIXED)}
    require(device['loaded']==native and device['capability']==[12,0] and '5090' in device['gpu'] and
            device['exclusive_policy']=='nvidia-smi no other compute PID before every generation', 'Changed benchmark deployment')
    cost = sum(s['seconds'] for block in (raw['samples'],raw['warmup_samples']) for batch in block.values() for s in batch)
    duration = raw['session_wall_seconds']
    require(np.isfinite(duration) and duration>=cost and cost>0, 'Impossible joint timing duration')
    entries = {}
    for a in arms[:-1]:
        entries[a] = dict(aliases=[k for k,v in plan['role_to_arm'].items() if v==a],
                          gains=plan['gains'][a],physical=plan['physical'][a],
                          family=('NVFP4 + BF16 text K/V' if a==MIXED else 'NVFP4'),rank=32,
                          scores=measured['scores'][a],source=measured['sources'][a],paired=measured['paired'][a],**times[a])
    timing_only = {BF16:dict(family='bf16',rank=None,physical=plan['bf16_physical'],**times[BF16])}
    return dict(status='measured',model='pixart',n=len(rows),design=DESIGN,protocol=digest(OUT/'protocol.json'),
                run=run,settings=plan['settings'],scorer=plan['scorer'],manifest=plan['manifest'],reference=measured['reference'],
                timing_scope=plan['timing_scope'],
                row_seed_sha256=plan['row_seed_sha256'],group_sha256=plan['group_sha256'],quality_sources=measured['quality_sources'],
                role_to_arm=plan['role_to_arm'],arms=entries,timing_only=timing_only,timing=proof(clock),
                new_quality_images=0,reused_quality_images=len(entries)*len(rows),new_warmup_calls=3*len(arms),
                new_timed_calls=10*len(arms),generation_seconds=cost,session_wall_seconds=duration)


def markdown(result):
    text = ['# PixArt-Σ 实测 FID400 与联合延迟','',
            '使用原轨迹确认集的 400 个 MJHQ 提示词、同一种子和真实参考图复算 clean FID。'
            '表中每一行对应一套物理权重。Δ 是本行 FID 减对照 FID，括号为十个类别均衡删组的配对近似 95% 区间。','',
            '| 策略 | K / V | FID400 | Δ 对 SVD32 | Δ 对网格中心 | 秒/图中位数 [最小, 最大] | BF16 加速比 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    names={BASE:'SVD32',CENTER:'网格中心','full':'全 20 步 FID 梯度','terminal':'末步 FID 梯度',MIXED:'BF16 文本 K/V',
           'fixed_reference':'固定 2500 真实参考选参','physical_fd':'物理 FID 有限差分','poll':'实测端点择优'}
    def delta(entry,control):
        x=entry['paired'][control]
        lo,hi=x['approximate_t95']
        return f"{x['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    def elapsed(a):
        return f"{a['median_seconds']:.4f} [{a['min_seconds']:.4f}, {a['max_seconds']:.4f}]"
    for a in result['arms'].values():
        gains = '—' if a['gains'] is None else ' / '.join(f'{g:.5g}' for g in a['gains'])
        text.append(f"| {'、'.join(names[k] for k in a['aliases'])} | {gains} | {a['scores']['fid']:.4f} | "
                    f"{delta(a,BASE)} | {delta(a,CENTER)} | {elapsed(a)} | {a['bf16_speedup']:.3f}× |")
    a=result['timing_only'][BF16]
    text.extend((f"| 全 BF16（仅计时） | — | — | — | — | {elapsed(a)} | 1.000× |",'',
                 f"单张 RTX 5090，1024 像素，20 步，batch 1。每臂用同一批 3 个提示词预热、10 个提示词计时，"
                 f"交错顺序执行并同步 CUDA。合计 {result['new_warmup_calls']} 次预热，{result['new_timed_calls']} 次计时，"
                 f"联合计时会话耗时 {result['session_wall_seconds']:.1f} 秒。质量分数复用了 {result['reused_quality_images']} 张已归档 PNG。",'',
                 '[逐臂分数、配对删组结果与输入来源](completion.json) · [逐图计时和设备记录](latency.json)',''))
    return '\n'.join(text)


def execute(*, replay):
    if not (OUT/'protocol.json').is_file():
        raise FileNotFoundError(OUT/'protocol.json')
    done = OUT/'completion.json'
    if replay and not done.is_file():
        raise FileNotFoundError(done)
    replay = replay or done.exists()
    plan,spec,rows,bank = register(verify=True)
    measured = quality(plan,spec,rows)
    quality_path = OUT/'quality.json'
    if replay and not quality_path.is_file():
        raise FileNotFoundError(quality_path)
    poll.store_result(quality_path,measured)
    execution = OUT/'execution.json'
    bind(execution,dict(protocol=digest(OUT/'protocol.json'),quality=digest(quality_path),order=plan['timing_order'],
         device='RTX 5090',ordinary=True,quality_sources=measured['quality_sources']),verify=replay)
    run = digest(execution)
    if not replay and not (OUT/'latency.json').is_file():
        benchmark(plan,rows,bank,run)
    result = completed(plan,rows,measured,run)
    report = OUT/'README.md'
    rendered = markdown(read(done) if done.exists() else result)
    if replay:
        require(report.is_file() and report.read_text()==rendered,'Changed published 400-image comparison table')
    else:
        atomic_write_text(report,rendered)
    poll.store_result(done,result)
    return read(done)


def verify():
    return execute(replay=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','run','verify'))
    stage=p.parse_args().stage
    torch.set_num_threads(2)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='register':
            plan,_,rows,_=register()
            print('Registered',digest(OUT/'protocol.json'),len(rows),'rows',len(plan['timing_arms']),'timed arms',flush=True)
        else:
            result=execute(replay=stage=='verify')
            print(OUT/'completion.json',len(result['arms']),'quality arms',result['new_timed_calls'],'timed calls',flush=True)


if __name__=='__main__':
    main()
