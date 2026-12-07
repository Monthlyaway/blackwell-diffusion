"""Measure native repeat and generated-companion sensitivity of exact FID on PixArt training images."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from audit_next_round_data import lexical
from pixart_fid_context import agreement
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import CACHE, MATCHED, OUT as FIT_FID, PARENT, REAL, real_bank
from pixart_large_real_kid_fit import OUT as FIT_KID, baseline_receipts, physical_bank
from pixart_last_step_fit import ANCHOR, BANK, CONFIG, draw, read
from pixart_terminal_gradient import digest, record
from pixart_up_fit import PARENT as PREFIX_PROTOCOL
from search_fid_features import fid_terms

OUT = PARENT.parent / 'generated_context_v1'
REPEAT = BANK / 'anchor/bias_+0.0000'
METHODS = {'plain_matched_FID':PARENT, 'shrunk_matched_FID':MATCHED, 'large_FID':FIT_FID, 'large_KID':FIT_KID}
SEED = 20261207 + 1709
REPETITIONS = 8


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def selected_features(path, chosen, all_ids):
    """Read only selected feature rows from a stored NPY member, in the requested order."""
    if len(set(chosen)) != len(chosen) or min(chosen)<0 or max(chosen)>=len(all_ids):
        raise ValueError('Invalid or duplicate anchor indices')
    with np.load(path, allow_pickle=False) as data:
        if data['ids'].tolist() != all_ids:
            raise ValueError('Native repeat bank prompt order changed')
        meta = json.loads(str(data['provenance']))
    with zipfile.ZipFile(path) as archive, archive.open('features.npy') as f:
        if np.lib.format.read_magic(f) != (1,0):
            raise ValueError('Expected NPY version 1')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (len(all_ids),2048) or fortran or dtype != np.float32:
            raise ValueError('Unexpected native repeat bank dtype or shape')
        start, width = f.tell(), shape[1] * dtype.itemsize
        selected = []
        for i in chosen:
            f.seek(start+i*width)
            selected.append(np.frombuffer(f.read(width),dtype=dtype,count=shape[1]))
    matrix = np.stack(selected)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite native repeat feature')
    return matrix, meta


def data():
    rows, panel, dev, refs = (read(p) for p in (ANCHOR, PARENT/'fit_manifest.json', PARENT/'rerank_manifest.json', REAL/'manifest.json'))
    parent = read(PARENT/'design.json')['design']
    old = read(PREFIX_PROTOCOL/'design.json')
    fit_ids, dev_ids, ref_ids = [{r['id'] for r in s} for s in (panel, dev, refs)]
    lookup = {r['id']:i for i,r in enumerate(rows)}
    train = [lookup[r['id']] for r in panel]
    texts = {lexical(r['prompt']) for r in panel+dev+refs}
    excluded = {r['id'] for r in rows if r['id'] in fit_ids|dev_ids|ref_ids or lexical(r['prompt']) in texts}
    extra = draw(rows,'generated-context-v1/extra',40,excluded)
    anchors = [rows[i] for i in extra]
    if (len(lookup)!=1000 or list(map(len,(fit_ids,dev_ids,ref_ids)))!=[400,160,2500] or fit_ids&dev_ids
            or ref_ids&set(lookup) or [rows[i] for i in train]!=panel or [len(set(lexical(r['prompt']) for r in s)) for s in (panel,anchors)]!=[400,400]
            or any(len(c)!=10 or set(c.values())!={40} for c in [Counter(r['category'] for r in s) for s in (panel,anchors)])
            or parent['fit_manifest_sha256']!=digest(PARENT/'fit_manifest.json') or parent['rerank_manifest_sha256']!=digest(PARENT/'rerank_manifest.json')
            or digest(ANCHOR)!=old['anchor_manifest_sha256'] or read(REPEAT/'manifest.json')!=rows):
        raise ValueError('Training pool, disjoint generated anchors or held-out manifest changed')
    cache_sha = digest(REPEAT/'features.npz')
    config = read(REPEAT/'config.json')
    if (parent['parent_sha256']!=digest(PREFIX_PROTOCOL/'design.json') or old['base_bank_sha256']!=cache_sha
            or old['source_sha256']!=digest(CONFIG) or config['strength']!=0 or config['design_sha256']!=old['prior_scalar_design_sha256']
            or config['design_sha256']!=digest(BANK/'design.json')):
        raise ValueError('Native repeat bank identity or baseline configuration changed')
    selected = train+extra
    matrix, meta = selected_features(REPEAT/'features.npz',selected,[r['id'] for r in rows])
    expected = dict(source='pixart native',config_sha256=digest(REPEAT/'config.json'),mode='clean',tf32=False,device='cuda',batch_size=8)
    if any(meta[k]!=v for k,v in expected.items()) or len(meta['image_hashes'])!=len(rows):
        raise ValueError('Wrong native repeat extraction settings')
    for i in selected:
        if digest(REPEAT/'images'/(rows[i]['filename']+'.png')) != meta['image_hashes'][i]:
            raise ValueError('Native repeat image changed')
    receipts = baseline_receipts(panel)
    base = np.stack([r['feature'].numpy().reshape(-1) for r in receipts])
    large = real_bank(refs)
    if large.shape!=(2500,2048) or [v.shape for v in [matrix,base]]!=[(800,2048),(400,2048)]:
        raise ValueError('Unexpected actual bank shape')
    source = dict(training_protocol=digest(PARENT/'design.json'), training_manifest=digest(PARENT/'fit_manifest.json'),
          dev_exclusion_manifest=digest(PARENT/'rerank_manifest.json'), rerun_manifest=digest(REPEAT/'manifest.json'),
          rerun_archive=cache_sha, original_fit_features=sha(base), repeated_fit_features=sha(matrix[:400]),
          extra_features=sha(matrix[400:]), real_archive=digest(CACHE), real_receipt=digest(REAL/'real_fit2500.json'),
          native_source=digest(CONFIG), repeated_config=digest(REPEAT/'config.json'),
          source_receipts=sha(np.array([digest(PARENT/'capture'/(r['filename']+'.baseline.pt')) for r in panel],dtype='S64')),
          extra_anchor_ids=[r['id'] for r in anchors], fit_locks={name:digest(path/'fit_selection.json') for name,path in METHODS.items()})
    return panel, anchors, receipts, base, matrix[:400], matrix[400:], large, source


def endpoint_curves(panel, receipts, base, extra, real):
    direct, g = fid_cotangent(base,real)
    mixed, gm_all = fid_cotangent(np.vstack((base,extra)),real)
    gm = gm_all[:len(base)]
    proportion = len(base) / (len(base)+len(extra))
    curves = {}
    for name,folder in METHODS.items():
        lock = read(folder/'fit_selection.json')
        if lock['design_sha256']!=digest(folder/'design.json') or lock['training'][0]['fraction']!=0:
            raise ValueError('Physical endpoint registration changed')
        steps=[]
        for trial in lock['training']:
            x = physical_bank(folder,trial['weight'],panel,receipts)
            h = x.astype(np.float64)-base
            v, z = fid_terms(x,real)['fid'], fid_terms(np.vstack((x,extra)),real)['fid']
            if name=='large_FID' and abs(v-trial['fid'])>1e-7 or name=='large_KID' and abs(v-trial['descriptive_large_fid'])>1e-7:
                raise ValueError('Training curve no longer reproduces the previous large-real measurement')
            lin, mixlin = float(np.vdot(g,h)), float(np.vdot(gm,h))
            steps.append(dict(fraction=trial['fraction'],weight=trial['weight'],physical_feature_sha256=sha(x),
                         direct_fid=v,direct_delta=v-direct,direct_linear=lin,direct_nonlinear_remainder=v-direct-lin,
                         mixed_fid=z,mixed_delta=z-mixed,mixed_linear=mixlin,mixed_nonlinear_remainder=z-mixed-mixlin,
                         mixed_delta_per_mutable_fraction=(z-mixed)/proportion))
            if name=='large_FID' and trial==lock['training'][lock['fit_winner_index']]:
                displacement = h
        curves[name] = dict(steps=steps,original_training_fraction=lock['fraction'],
                            direct_FID_choice=min(steps,key=lambda s:s['direct_fid'])['fraction'],
                            mixed_FID_choice=min(steps,key=lambda s:s['mixed_fid'])['fraction'])
    if abs(curves['large_FID']['steps'][0]['direct_delta'])>1e-7 or abs(curves['large_FID']['steps'][0]['mixed_delta'])>1e-7:
        raise ValueError('Full derivative and independent SVD disagree on baseline')
    probe = 1e-4*displacement
    v1 = fid_terms(np.vstack((base+probe,extra)),real)['fid']
    v0 = fid_terms(np.vstack((base-probe,extra)),real)['fid']
    fd = (v1-v0)/(2e-4)
    if abs(fd - np.vdot(gm,displacement))>1e-6:
        raise ArithmeticError('Partial mixed gradient failed independent central difference')
    stats=dict(direct_fid=direct,mixed_fid=mixed,mutable_fraction=proportion,
               partial_mixed_vs_direct_raw_norm=float(np.linalg.norm(gm)/np.linalg.norm(g)),
               scaled_partial_mixed_vs_direct=agreement(gm/proportion,g,displacement),
               directional_derivatives=dict(direct=float(np.vdot(g,displacement)),mixed=float(np.vdot(gm,displacement)),mixed_fd=fd))
    return curves,stats,displacement


def context_trials(panel,anchors,base,rerun,extra,real,h):
    query = np.array(draw(panel,'generated-context-v1/query',2))
    cats = sorted({r['category'] for r in panel})
    gen_groups = [[i for i,r in enumerate(panel) if i not in query and r['category']==c] for c in cats]
    extra_groups = [[i for i,r in enumerate(anchors) if r['category']==c] for c in cats]
    rng = np.random.default_rng(SEED)
    trials = []
    for rep in range(REPETITIONS):
        shuffled, shuffled_extra = [np.stack([rng.permutation(idx) for idx in groups]) for groups in (gen_groups,extra_groups)]
        if shuffled.shape!=(10,38) or shuffled_extra.shape!=(10,40):
            raise ValueError('Context pairs must be category balanced and disjoint')
        for n in (210,410):
            gradients = {}
            for side in range(2):
                which = shuffled[:,side*19:(side+1)*19].ravel()
                added = shuffled_extra[:,side*20:(side+1)*20].ravel()
                for qname,qbank in [('cap',base),('rep',rerun)]:
                    for cname,cbank in [('cap',base),('rep',rerun)]:
                        arrays = [qbank[query],cbank[which]]
                        if n==410:
                            arrays.append(extra[added])
                        x = np.vstack(arrays)
                        if len(x)!=n:
                            raise ValueError('Wrong generated context size')
                        gradients[side,qname,cname] = n*fid_cotangent(x,real)[1][:len(query)]
            pairs = {name:[] for name in ('repeat_query_only','repeat_companions_same_ids','repeat_query_and_companions','change_companion_ids')}
            for side in (0,1):
                a = (side,'cap','cap')
                pairs['repeat_query_only'].append((a,(side,'rep','cap')))
                pairs['repeat_companions_same_ids'].append((a,(side,'cap','rep')))
                pairs['repeat_query_and_companions'].append((a,(side,'rep','rep')))
            for q,c in [('cap','cap'),('rep','rep')]:
                pairs['change_companion_ids'].append(((0,q,c),(1,q,c)))
            for kind,edges in pairs.items():
                vals = [agreement(gradients[i],gradients[j],h[query]) for i,j in edges]
                trials.append(dict(rep=rep,n=n,change=kind,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
        print('Generated-context split', rep+1, '/', REPETITIONS, flush=True)
    summary={}
    for kind in sorted({v['change'] for v in trials}):
        summary[kind]={}
        for n in (210,410):
            s=[v for v in trials if v['change']==kind and v['n']==n]
            summary[kind][str(n)]={k:np.quantile([r[k] for r in s],[.1,.5,.9]).tolist() for k in
                ('cosine','endpoint_slope_cosine','row_slope_sign_agreement','relative_rms_squared')}
    return query,summary,trials


def run():
    panel,anchors,receipts,base,rerun,extra,real,source=data()
    curves,stats,displacement=endpoint_curves(panel,receipts,base,extra,real)
    query,summary,trials=context_trials(panel,anchors,base,rerun,extra,real,displacement)
    image_mae=[]
    for i in query:
        n=panel[i]['filename']+'.png'
        with Image.open(PARENT/'capture'/n) as f, Image.open(REPEAT/'images'/n) as g:
            a,b=(np.asarray(img.convert('RGB'),dtype=np.int16) for img in (f,g))
            if a.shape!=(1024,1024,3) or a.shape!=b.shape:
                raise ValueError('Invalid native repeat image dimensions')
            image_mae.append(float(np.abs(a-b).mean()))
    row_rms = np.sqrt(np.mean((rerun.astype(np.float64)-base)**2,axis=1))
    record(OUT/'study.json',dict(source_sha256={**source,'program':digest(Path(__file__))},seed=SEED,
       sample_counts=dict(capture=400,independent_repeat=400,extra=400,real=2500,development_excluded=160),
       fixed_queries=[panel[i]['id'] for i in query],feature_repeat_rms_q10_q50_q90=np.quantile(row_rms,[.1,.5,.9]).tolist(),
       repeat_query_rgb_mae_255=image_mae,curves=curves,mixed_partial_derivative=stats,context_quantiles_p10_p50_p90=summary,
       repetitions=trials,scope='Fit data only. Same prompt, seed and native SVD32 weights, independently generated native trajectories. '
       'The capture extraction was PNG batch 1 and the earlier ordinary-native extraction was PNG batch 8. The observed repeat effect includes '
       'both differences. In context comparisons 20 queries stay fixed across all draws. '
       'Two disjoint category-balanced groups of 190 companions each, plus 200 distinct extra frozen native images per side at N410. '
       'Extra anchors are held constant across same-ID trajectory contrasts within a side; changing companion IDs at N410 changes both components. '
       'Eight overlapping resamples describe sensitivity, not uncertainty over new queries. All endpoint curves use 400 mutable images. '
       'Mixed FID concatenates 400 frozen generated anchors to these images. Its partial derivative is on the first 400 only. Nonlinear '
       'remainders are along realized feature chords, not parameter Hessians. No evaluation of a new fitted direction or independent image quality.'),immutable=True)
    print('Generated context written',OUT/'study.json',flush=True)


if __name__=='__main__':
    run()
