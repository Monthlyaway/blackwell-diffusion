"""Validate the frozen four-band SANA line-search winners on 400 fresh ordinary GPU trajectories."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

import sana_depth_panel as panel
import sana_depth_weights as weights
import sana_masked_kv_fid as parent
from pixart_kv_fid_search import benchmark, measure
from pixart_last_step_paired2000 import groups, objhash
from pixart_scope_baselines400 import timing_order
from sana_masked_kv_panel import OUT as PARENT
from sana_masked_kv_proposal import load_proposals
from search_fid_features import digest, fid_terms
from search_gains import record

ROOT, OUT, read = parent.ROOT, panel.OUT, parent.read
BASE = (0., 0., 0., 0., 0.)
ORDER = ('baseline', 'anchor', 'uniform', 'grouped')
CONTRASTS = (('anchor','baseline'), ('uniform','baseline'), ('grouped','baseline'), ('uniform','anchor'),
             ('grouped','anchor'), ('grouped','uniform'), ('selected','baseline'), ('selected','anchor'))
TERMS = ('fid', 'mean_squared_distance', 'covariance_distance')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def register():
    _, _, rows, design = panel.load_panels()
    labels = groups(rows)
    require(len(rows)==400 and len({r['id'] for r in rows})==400
            and all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==i).values())==[4]*10
                    for i in range(10)), 'Expected ten omissions of four examples from each of ten categories')
    impl = read(PARENT/'fid_implementation.json')
    cfg = read(parent.CONFIG)
    refs = objhash([digest(Path(r['reference_image'])) for r in rows])
    require(refs==design['reference_hashes'][2] and impl['source_config_sha256']==digest(parent.CONFIG)==design['source_selection']
            and cfg['state_fingerprint']==impl['state_fingerprint']==parent.state_fingerprint(ROOT/cfg['state_dir'])
            and impl['scorer']==parent.policy() and all(digest(ROOT/k)==v for k,v in impl['sources'].items())
            and all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in cfg['runtime_sha256'].items())
            and all(digest(ROOT/'artifacts/models/sana'/k)==v for k,v in impl['model_files_sha256'].items()),
            'Study reference, native SANA model, encoder, runtime or Clean-FID implementation changed')
    sources = [Path(__file__).resolve(), Path(panel.__file__), Path(weights.__file__),
               Path(__file__).with_name('pixart_kv_fid_search.py'), Path(__file__).with_name('pixart_scope_baselines400.py'),
               Path(__file__).with_name('pixart_last_step_paired2000.py'), ROOT/'scripts/search_fid_features.py']
    spec = dict(n=400, design_sha256=digest(OUT/'design.json'), manifest_sha256=design['manifests'][2],
                ordered_rows_sha256=objhash(rows), references_sha256=refs, groups_sha256=objhash(labels.tolist()),
                parent_implementation_sha256=digest(PARENT/'fid_implementation.json'), source_config_sha256=digest(parent.CONFIG),
                baseline_sha256=impl['physical_sha256'][parent.label(parent.BASE)], state_fingerprint=cfg['state_fingerprint'],
                scorer=impl['scorer'], torch=str(torch.__version__), packages={k:version(k) for k in ('diffusers','nunchaku','clean-fid','pillow')},
                source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources}, logical_order=list(ORDER),
                contrasts=[list(p) for p in CONTRASTS],
                selection='Replay image-derived FID100 and FID160 under the registered stable-down optimizer before opening confirm400. The global FID160 winner is fixed.',
                generation='Ordinary pretrained SANA pipeline with 200 native NVFP4 rank32 projections. Use the original reduction, CFG 4.5, 20 steps, 1024 pixels, batch one. Identical row seeds across distinct packed checkpoints.',
                timing='Randomize ordinary arm order within the first 3 warmups and next 10 timed calls. Synchronize the GPU around each image call, excluding weight installation, PNG writing and scoring.',
                uncertainty='Matched clean FID400; delete four rows per category per group from each generated bank and its reference. Report paired t(9) sensitivity intervals conditional on the generation seeds.',
                promotion=design['confirm'])
    path = OUT/'confirmation_protocol.json'
    if not path.exists():
        require(not (OUT/'confirm400/execution.json').exists() and not (OUT/'confirmation.json').exists(),
                'Register the ordinary protocol before scoring the independent confirmation')
    record(path,spec,immutable=True)
    return rows,labels,spec


def roles_from_selection(selection, proposals, base_sha):
    wins,points,physical = selection['winners'],selection['points'],selection['physical']
    require(set(wins)=={'anchor','uniform','grouped','global'} and wins['anchor']=='anchor'
            and wins['global'] in {wins['anchor'],wins['uniform'],wins['grouped']}
            and set(points)==set(physical)==set(selection['fids']), 'Incomplete stable selection or global winner')
    require(all(n in points for n in wins.values()), 'Missing line-search coordinates')
    logical = {'baseline':None,'anchor':wins['anchor'],'uniform':wins['uniform'],'grouped':wins['grouped'],'selected':wins['global']}
    coordinates = {role:weights.coordinates(points[label]) if label is not None else BASE for role,label in logical.items()}
    require(all(coordinates[k][4]==coordinates['anchor'][4] for k in ('uniform','grouped','selected')),
            'A frozen depth candidate changed V')
    computed = {role:weights.physical_hash(proposals,p) for role,p in coordinates.items()}
    require(computed['baseline']==base_sha and all(computed[role]==physical[label] for role,label in logical.items() if label is not None),
            'Ordinary packed weight does not match SVD32 or the stable-search selection')
    first = {}
    aliases = {r:first.setdefault(computed[r],r) for r in (*ORDER,'selected')}
    unique = list(dict.fromkeys(aliases.values()))
    require('selected' not in unique, 'Global point was absent from the chosen physical arms')
    return dict(logical_winners=logical, points={r:list(p) for r,p in coordinates.items()}, physical= computed,
                roles=aliases, physical_arms=unique, line_fids={r:selection['fids'][n] for r,n in logical.items() if n is not None})


def advance(alias, physical, scores, times):
    require(set(alias)==set(physical)==set((*ORDER,'selected')) and
            set(alias.values())==set(scores)==set(times) and
            all(np.isfinite(scores[a]['fid']) and np.isfinite(times[a]) and times[a]>0 for a in times),
            'Invalid confirmation scores, timings or role labels')
    a,b,c = (alias[k] for k in ('selected','baseline','anchor'))
    return bool(physical['selected'] not in {physical['baseline'],physical['anchor']} and
                scores[a]['fid']<min(scores[b]['fid'],scores[c]['fid']) and times[a]<=1.05*times[b])


def differences(banks, reference, labels, aliases):
    require(reference.ndim==2 and set(banks)==set(aliases.values()) and
            len(reference)==len(labels) and Counter(labels.tolist())=={i:len(labels)//10 for i in range(10)}
            and np.isfinite(reference).all() and all(v.shape==reference.shape and np.isfinite(v).all() for v in banks.values()),
            'Incomplete matched feature banks or delete groups')
    estimates = [{a:fid_terms(x[keep],reference[keep]) for a,x in banks.items()}
                 for keep in [slice(None),*(labels!=i for i in range(10))]]
    result = {}
    for left,right in CONTRASTS:
        a,b=aliases[left],aliases[right]
        def delta(scores):
            return {k:scores[a][k]-scores[b][k] for k in TERMS}
        center=delta(estimates[0])
        deleted=[delta(s) for s in estimates[1:]]
        intervals={}
        for term in TERMS:
            d=np.asarray([s[term] for s in deleted])
            se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
            w=float(t.ppf(.975,9)*se)
            intervals[term]=dict(delete_group_se=se,approximate_t95=[center[term]-w,center[term]+w])
        result[left+'_minus_'+right]=dict(full=dict(delta=center),leave_group_out=deleted,intervals=intervals)
    return dict(scores=estimates[0],deleted_scores=estimates[1:],contrasts=result)


def verify_numbers(a,b):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b), 'Changed result fields')
        for k,v in a.items():
            verify_numbers(v,b[k])
    elif isinstance(a,list):
        require(isinstance(b,list) and len(a)==len(b),'Changed sample or group count')
        for p,q in zip(a,b,strict=True):
            verify_numbers(p,q)
    else:
        require(bool(np.isclose(a,b,rtol=1e-10,atol=1e-7)), 'FID or paired uncertainty failed to reproduce')


def execute(stage):
    rows,labels,spec=register()
    if stage=='prepare':
        return
    import sana_depth_search as search
    # load_line authenticates fit100, its stable repeat, all realized FID160 probes and their physical byte aliases.
    selection=search.load_line()
    require(selection==read(OUT/'line_selection.json'),'Line-search result does not match its completed receipt')
    proposals=load_proposals()
    assignment=roles_from_selection(selection,proposals,spec['baseline_sha256'])
    assignment.update(confirmation_protocol_sha256=digest(OUT/'confirmation_protocol.json'),
                      line_selection_sha256=digest(OUT/'line_selection.json'), fit_selection_sha256=digest(OUT/'fit_selection.json'),
                      search_implementation_sha256=digest(OUT/'search_implementation.json'), search_source_sha256=digest(Path(search.__file__)))
    folder=OUT/'confirm400'
    assignment_file=OUT/'confirmation_assignment.json'
    result_file=OUT/'confirmation.json'
    end_file=OUT/'completion.json'
    replay=stage=='verify' or result_file.is_file()
    if replay:
        require(assignment_file.is_file() and (folder/'execution.json').is_file() and (folder/'latency.json').is_file()
                and result_file.is_file() and (stage!='verify' or end_file.is_file()), 'Missing ordinary confirmation evidence')
    record(assignment_file,assignment,immutable=True)
    arms=assignment['physical_arms']
    if replay:
        gpu=read(folder/'execution.json')['gpu']
        cache=ROOT/'artifacts/embeddings/sana'
        deployment=None
    else:
        require(torch.cuda.get_device_capability()==(12,0),'Ordinary SANA requires SM120')
        gpu=torch.cuda.get_device_name()
        parent.exclusive()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        cache=parent.encode_manifest('sana',rows)
        deployment=weights.DepthDeployment(proposals,{a:assignment['points'][a] for a in arms},stable=False)
        require(not deployment.stable and deployment.physical=={a:assignment['physical'][a] for a in arms},
                'Ordinary confirmation installed different physical K/V weights')
    require('5090' in gpu, 'Confirmation requires the registered RTX 5090')
    ex=dict(stage=folder.name, n=len(rows), stable=False, gpu=gpu, matmul_tf32=False,cudnn_tf32=True,
            confirmation_assignment_sha256=digest(assignment_file), protocol_sha256=digest(OUT/'confirmation_protocol.json'),
            design_sha256=spec['design_sha256'], ordered_rows_sha256=spec['ordered_rows_sha256'],
            manifest_sha256=spec['manifest_sha256'], references_sha256=spec['references_sha256'],
            embeddings_sha256=objhash([digest(cache/(parent.encoder_cache_key(r)+'.pt')) for r in rows]),
            physical={a:assignment['physical'][a] for a in arms}, arms=arms,scorer=spec['scorer'])
    record(folder/'execution.json',ex,immutable=True)
    run=digest(folder/'execution.json')
    with deployment.enabled() if deployment is not None else nullcontext():
        banks,measured=measure(folder,rows,arms,run,spec['scorer'],deployment)
        seconds=benchmark(folder,deployment,rows,arms,run)
    real=banks.pop('reference')
    diagnostics=differences(banks,real,labels,assignment['roles'])
    verify_numbers(measured['scores'],diagnostics['scores'])
    promote=advance(assignment['roles'],assignment['physical'],measured['scores'],seconds)
    summary=dict(**measured,selected=assignment['logical_winners']['selected'],logical_winners=assignment['logical_winners'],
                 points=assignment['points'],physical=assignment['physical'],roles=assignment['roles'],advance=promote,
                 selection_sha256=assignment['line_selection_sha256'],assignment_sha256=digest(assignment_file),
                 groups_sha256=spec['groups_sha256'],median_seconds=seconds,latency_sha256=digest(folder/'latency.json'),
                 timing_order_sha256=objhash(timing_order(rows,arms)),latency_ratio=seconds[assignment['roles']['selected']]/seconds['baseline'],
                 deleted_scores=diagnostics['deleted_scores'],contrasts=diagnostics['contrasts'])
    if replay:
        archived=read(result_file)
        numeric={'scores','deleted_scores','contrasts'}
        require(set(archived)==set(summary) and all(archived[k]==v for k,v in summary.items() if k not in numeric),
                'Changed confirmation identity, timings, features or FID gate')
        for k in numeric:
            verify_numbers(summary[k],archived[k])
    else:
        record(result_file,summary,immutable=True)
    record(end_file,dict(status='measured',n=len(rows),advance=promote,selection_sha256=assignment['line_selection_sha256'],
                         assignment_sha256=digest(assignment_file),confirmation_sha256=digest(result_file),run=run,
                         latency_sha256=summary['latency_sha256']),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.confirmation.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)
