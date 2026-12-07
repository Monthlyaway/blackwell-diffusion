"""Optimize four native K-band gains by finite differences of actual terminal-image FID."""
import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import sana_depth_panel as panel
import sana_depth_weights as weights
import sana_masked_kv_fid as parent
import sana_masked_kv_final5000 as previous
from single_image_io import atomic_save_png

OUT, PARENT = panel.OUT, weights.PARENT
read, record, digest, objhash = parent.read, parent.record, parent.digest, parent.objhash
H = np.array([[1.,1.,1.,1.],[1.,-1.,1.,-1.],[1.,1.,-1.,-1.],[1.,-1.,-1.,1.]])
RADIUS = .25
STEPS = (('small',.125),('large',.25))
LAYOUT = PARENT.parent / 'deterministic_down_pilot16/layout_validation.json'


def prepare():
    fit, line, confirm, design = panel.load_panels()
    root, old_search, old_confirm, proposals, impl = parent.prepare()
    sources = [Path(__file__), Path(weights.__file__), Path(panel.__file__), Path(parent.__file__), Path(previous.__file__),
               Path(__file__).with_name('pixart_kv_fid_search.py'), parent.ROOT/'src/blackwell_quant/research/deterministic_down.py']
    if root != PARENT or design['previous']['search'] != digest(PARENT/'selection.json') or design['previous']['design'] != digest(PARENT/'design.json'):
        raise ValueError('Different initial SANA optimization')
    references = [objhash([digest(Path(r['reference_image'])) for r in rows]) for rows in (fit,line,confirm)]
    if references != design['reference_hashes']:
        raise ValueError('Depth FID panels no longer match the registered images')
    setup = dict(design_sha256=digest(OUT/'design.json'), parent_implementation=digest(PARENT/'fid_implementation.json'),
                 parent_final_implementation=digest(previous.OUT/'implementation.json'), parent_search=digest(PARENT/'selection.json'),
                 proposals_sha256=digest(PARENT/'proposals.safetensors'), old_layout_sha256=digest(LAYOUT),
                 layout=read(LAYOUT)['layout_sha256'], scoring=impl['scorer'], references=references,
                 H=H.tolist(), radius=RADIUS, steps=[a for _,a in STEPS],
                 sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in sources})
    path = OUT/'search_implementation.json'
    if not path.exists() and (OUT/'fit100/execution.json').exists():
        raise ValueError('Bind the FID search before measuring the first perturbation')
    record(path,setup,immutable=True)
    return fit,line,old_search,old_confirm,proposals,impl,setup


def initialization(old_search,old_confirm,impl,proposals):
    old = previous.freeze(old_search,old_confirm,impl)
    selected = old['roles']['selected'] if old['advance'] else old['roles']['baseline']
    k,v = old['gains'] if old['advance'] else (0.,0.)
    anchor = [k]*4 + [v]
    sha = weights.physical_hash(proposals,anchor)
    if sha != old['packed_sha256'][selected]:
        raise ValueError('Depth search does not start at the exact FID400-gated checkpoint')
    result = dict(anchor=anchor, physical_sha256=sha,parent_selected=selected,
                  parent_completion_sha256=old['parent_completion_sha256'],parent_receipts=old['parent_receipts'],
                  fid400=old['fid400'],seconds400=old['seconds400'],use_query_winner=old['advance'])
    record(OUT/'initialization.json',result,immutable=True)
    return result


def fit_points(anchor):
    a = np.array(weights.coordinates(anchor))
    points = {'anchor':a.tolist()}
    for i,direction in enumerate(H):
        for sign, scale in (('plus',1),('minus',-1)):
            points[f'h{i}_{sign}'] = [*(a[:4] + scale*RADIUS*direction).tolist(), float(a[4])]
    return points


def gradient(fids):
    expected = set(fit_points([0.]*5))
    if set(fids)!=expected or not np.isfinite(list(fids.values())).all():
        raise ValueError('Expected the center and eight measured finite FIDs')
    slopes = np.array([(fids[f'h{i}_plus'] - fids[f'h{i}_minus'])/(2*RADIUS) for i in range(4)])
    g = H.T @ slopes / 4
    magnitude = float(abs(g).max())
    mean = float(g.mean())
    directions = dict(uniform=(-np.sign(mean)*np.ones(4) if abs(mean)>1e-12 else np.zeros(4)).tolist(),
                      grouped=(-g/magnitude if magnitude>1e-12 else np.zeros(4)).tolist())
    return g.tolist(),directions


def line_points(anchor, directions):
    a = np.array(weights.coordinates(anchor))
    points = {'anchor':a.tolist()}
    for family in ('uniform','grouped'):
        d = np.asarray(directions[family])
        if d.shape!=(4,) or not np.isfinite(d).all() or abs(d).max()>1:
            raise ValueError('Malformed depth direction')
        for size,step in STEPS:
            points[family+'_'+size] = [*(a[:4]+step*d).tolist(),float(a[4])]
    return points


def winners(fids):
    keys=['anchor','uniform_small','uniform_large','grouped_small','grouped_large']
    if set(fids)!=set(keys) or not np.isfinite([fids[k] for k in keys]).all():
        raise ValueError('Five complete line scores required')
    return dict(anchor='anchor',uniform=min(keys[:3],key=fids.__getitem__),
                grouped=min([keys[0],*keys[3:]],key=fids.__getitem__),**{'global':min(keys,key=fids.__getitem__)})


def identities(points,proposals):
    seen, physical, aliases = {},{},{}
    for label,p in points.items():
        sha=weights.physical_hash(proposals,p)
        physical[label]=sha
        aliases[label]=seen.setdefault(sha,label)
    return physical,aliases,list(seen.values())


def stable_repeat(folder, row, run, deployment):
    path=folder/'repeat.json'
    files=[folder/(name+'.png') for name in ('first','duplicate')]
    if not path.exists():
        if deployment is None:
            raise ValueError('Missing deterministic full-image anchor replay')
        deployment.activate('anchor')
        for p in files:
            image=deployment.image('anchor',row)
            if image.size!=(1024,1024) or image.mode!='RGB':
                raise ValueError('Invalid SANA stable repeat image')
            p.parent.mkdir(exist_ok=True,parents=True)
            atomic_save_png(image,p)
    arrays=[]
    for p in files:
        with Image.open(p) as im:
            if im.size!=(1024,1024) or im.mode!='RGB':
                raise ValueError('Invalid anchor image')
            arrays.append(np.array(im))
    if not np.array_equal(*arrays):
        raise ValueError('Same-row fixed-reduction anchor images differ')
    evidence=dict(run=run,id=row['id'],seed=row['seed'],size=[1024,1024],bit_exact=True,png_sha256=[digest(f) for f in files])
    record(path,evidence,immutable=True)
    return digest(path)


def measured(stage, rows, points, proposals, impl, setup, parent_proof, generate):
    physical,aliases,arms = identities(points,proposals)
    folder = OUT/stage
    idx = 0 if stage=='fit100' else 1
    if generate:
        if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
            raise ValueError('Depth FID search requires an RTX 5090')
        parent.exclusive()
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        cache=parent.encode_manifest('sana',rows)
        gpu=torch.cuda.get_device_name()
        deployed=weights.DepthDeployment(proposals,{k:points[k] for k in arms},stable=True)
        validation=deployed.controller.validation
        if (validation['layout_sha256']!=setup['layout'] or deployed.physical!={k:physical[k] for k in arms}
                or validation['layers']!=200 or not validation['repeated_triton_bit_exact']):
            raise ValueError('Different native checkpoints or low-rank reduction layout')
        import triton
        triton_version=triton.__version__
        if triton_version!='3.4.0':
            raise ValueError('The fixed reduction requires the registered Triton 3.4.0')
    else:
        if not (folder/'execution.json').exists():
            raise ValueError('Missing original stable execution')
        prior=read(folder/'execution.json')
        gpu=prior['gpu']
        triton_version=prior['triton']
        if '5090' not in gpu or triton_version!='3.4.0':
            raise ValueError('Another device or fixed reduction was used')
        cache=parent.ROOT/'artifacts/embeddings/sana'
        deployed=None
    archived=dict(stage=stage,implementation_sha256=digest(OUT/'search_implementation.json'), parent_sha256=parent_proof,
                  ordered_rows_sha256=objhash(rows), manifest_sha256=digest(OUT/panel.FILES[idx]), arms=arms, points=points,
                  physical_sha256=physical, aliases=aliases, embeddings_sha256=objhash([digest(cache/(parent.encoder_cache_key(r)+'.pt')) for r in rows]),
                  references_sha256=setup['references'][idx], scorer=impl['scorer'], gpu=gpu,triton=triton_version, fixed_down=True,
                  lowrank_layout_sha256=setup['layout'], generation_matmul_tf32=False,generation_cudnn_tf32=True)
    record(folder/'execution.json',archived,immutable=True)
    run=digest(folder/'execution.json')
    with deployed.enabled() if deployed is not None else nullcontext():
        repeat=stable_repeat(folder/'anchor_repeat',rows[0],run,deployed)
        _,report=parent.measure(folder,rows,arms,run,impl['scorer'],deployed)
    with (Image.open(folder/'anchor_repeat/first.png') as first,
          Image.open(folder/'images/anchor'/(rows[0]['filename']+'.png')) as scheduled):
        if not np.array_equal(np.asarray(first),np.asarray(scheduled)):
            raise ValueError('Stable anchor changed after measuring other physical perturbations')
    return dict(points=points,physical=physical,aliases=aliases,fids={a:report['scores'][aliases[a]]['fid'] for a in points},
                evidence=report,repeat_sha256=repeat,parent_sha256=parent_proof,images=len(arms)*len(rows)+2)


def reliable_scores(result,path):
    # Preserve the physical line selected at the original floating-point precision after CPU rescoring.
    if path.exists():
        old=read(path)
        if (not previous.same_report(old['evidence'],result['evidence']) or old['aliases']!=result['aliases']
                or set(old['fids'])!=set(result['fids']) or any(not np.isclose(old['fids'][k],v,atol=1e-7,rtol=1e-10)
                                                               for k,v in result['fids'].items())
                or any(old['fids'][k]!=old['evidence']['scores'][a]['fid'] for k,a in result['aliases'].items())):
            raise ValueError('Archived depth FID differs from native feature bank')
        result.update(fids=old['fids'],evidence=old['evidence'])
    return result


def execute(stage):
    fit_rows,line_rows,old_search,old_confirm,proposals,impl,setup=prepare()
    if stage=='prepare':
        return
    init=initialization(old_search,old_confirm,impl,proposals)
    anchor=init['anchor']
    fit_path=OUT/'fit_selection.json'
    if stage!='fit' and not fit_path.is_file():
        raise ValueError('Measure and freeze the FID100 perturbations first')
    fit=measured('fit100',fit_rows,fit_points(anchor),proposals,impl,setup,digest(OUT/'initialization.json'),stage=='fit' and not fit_path.exists())
    reliable_scores(fit,fit_path)
    g,directions=gradient(fit['fids'])
    fit.update(n=len(fit_rows),gradient=g,directions=directions,anchor=anchor)
    record(fit_path,fit,immutable=True)
    if stage=='fit':
        return fit
    line_path=OUT/'line_selection.json'
    if stage=='replay' and not line_path.is_file():
        raise ValueError('No frozen FID160 line selection to replay')
    line=measured('line160',line_rows,line_points(anchor,directions),proposals,impl,setup,digest(fit_path),
                  stage=='line' and not line_path.exists())
    reliable_scores(line,line_path)
    choices=winners(line['fids'])
    line.update(n=len(line_rows),anchor=anchor,fit_sha256=digest(fit_path),winners=choices,winner=choices['global'],
                uniform_winner=choices['uniform'],grouped_winner=choices['grouped'])
    record(line_path,line,immutable=True)
    return line


def load_line():
    return execute('replay')


def replay_selection():
    sel=load_line()
    return sel,sel['points'],sel['physical']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit','line','replay'))
    stage=parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.search.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
