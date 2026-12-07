"""Post-hoc 2×2 analysis of the four measured SANA V deployments on the shared FID128 cohort."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from pixart_fid_kid_panel400 import orders
import sana_null_value_fid as fid
from sana_depth_confirm import require, verify_numbers

ROOT, OUT = fid.ROOT, fid.OUT/'factorial'
ROLES = fid.ROLES  # parent (0,0), null (1,0), positive (0,1), both (1,1)
TERMS = ('fid','mean_squared_distance','covariance_distance')
CONTRASTS = {
    'null_at_positive_0': (-1,1,0,0), 'null_at_positive_1': (0,0,-1,1),
    'positive_at_null_0': (-1,0,1,0), 'positive_at_null_1': (0,-1,0,1),
    'null_marginal': (-.5,.5,-.5,.5), 'positive_marginal': (-.5,-.5,.5,.5),
    'interaction': (1,-1,-1,1), 'both_minus_parent': (-1,0,0,1),
}
GROUPS = 8
SALT = 'sana-null-value-factorial128-v1/'


def balanced(rows, count=GROUPS):
    require(len({r['id'] for r in rows}) == len(rows) and len(rows) % count == 0 and count >= 2,
            'Need unique rows and equal-size delete groups')
    labels = np.full(len(rows), -1, dtype=int)
    offset = 0
    for cat in sorted({r['category'] for r in rows}):
        ix = [i for i,r in enumerate(rows) if r['category']==cat]
        ix.sort(key=lambda i: sha256((SALT+rows[i]['id']).encode()).digest())
        assigned = (offset + np.arange(len(ix))) % count
        labels[ix] = assigned
        require(np.ptp(np.bincount(assigned,minlength=count)) <= 1, 'Unbalanced category')
        offset += len(ix)
    require(np.array_equal(np.bincount(labels), np.full(count,len(rows)//count)), 'Unequal delete groups')
    return labels


def parent_features(rows, spec, sel, reference):
    source = spec['parent_search_source']
    proof = sel['parent_source']
    file = ROOT/proof['feature']
    folder = fid.panels.OUT/'probes128'
    arm = 'k4_v0'
    require(proof == source['feature'] and file == folder/'features'/(arm+'.npz') and
            fid.digest(file) == proof['sha256'] and fid.digest(folder/'execution.json') == proof['run'],
            'Wrong inherited feature bank')
    ex = fid.read(folder/'execution.json')
    require(ex['ordered_rows_sha256'] == spec['rows_sha256']['search'] and
            ex['physical'][arm] == spec['physical_sha256']['parent'] == source['physical'] and
            ex['implementation_sha256'] == spec['parent_implementation_sha256'] and
            {k:ex[k] for k in source['binding']} == source['binding'], 'Changed parent deployment or images')
    hashes, refs, receipts = [], [], []
    schedule = orders(rows, ex['arms'], 'masked-kv/'+folder.name)
    for row in rows:
        name = row['filename']
        require(Path(name).name == name,'Expected a filename stem')
        receipt = folder/'rows'/(name+'.json')
        r = fid.read(receipt)
        h = fid.digest(folder/'images'/arm/(name+'.png'))
        require((r['id'],r['seed'],r['order'],r['run'],r['images'][arm]) ==
                (row['id'],row['seed'],schedule[row['id']],proof['run'],h), 'Mismatched parent image or row')
        receipts.append(fid.digest(receipt))
        hashes.append(h)
        refs.append(fid.digest(Path(row['reference_image'])))
    require(fid.objhash(refs) == ex['references_sha256'], 'Mismatched real JPEGs')
    def bank(name, images):
        with np.load(folder/'features'/(name+'.npz'),allow_pickle=False) as f:
            a = f['features']
            require(f['ids'].tolist() == [r['id'] for r in rows] and a.shape == (len(rows),2048)
                    and a.dtype == np.float32 and np.isfinite(a).all() and json.loads(str(f['provenance'])) ==
                    dict(spec['scorer'],source=name,run=proof['run'],ordered_receipts_sha256=fid.objhash(receipts),
                         image_hashes=images), 'Invalid inherited feature provenance')
            return a
    require(np.array_equal(bank('reference',refs),reference), 'Different real-image feature rows')
    return bank(arm,hashes)


def inputs():
    protocol = fid.OUT/'fid_protocol.json'
    selection = fid.OUT/'selection.json'
    spec,sel = fid.read(protocol),fid.read(selection)
    rows_file = fid.panels.OUT/'search128.json'
    rows = fid.read(rows_file)
    require(len(rows) == sel['n'] == 128 and len({r['id'] for r in rows}) == 128 and
            fid.digest(rows_file) == spec['manifest_sha256']['search'] and fid.objhash(rows) == spec['rows_sha256']['search']
            and fid.digest(protocol) == sel['protocol_sha256'] and sel['selected'] == fid.choose(sel['scores'])
            and sel['physical'] == spec['physical_sha256'] and len(set(sel['physical'].values())) == 4
            and spec['roles'] == list(ROLES) and (sel['new_quality_images'],sel['reused_quality_images']) == (384,128),
            'Wrong FID128 cohort, candidate order or frozen selection')
    require(all(fid.digest(Path(fid.__file__).with_name(k))==v for k,v in spec['implementation'].items())
            and fid.digest(fid.OUT/'fit_receipt.json') == spec['fit_sha256']
            and fid.digest(fid.panels.OUT/'fid_implementation.json') == spec['parent_implementation_sha256'],
            'Changed fitter, source or evaluation implementation')
    directions = fid.fit.load_directions()
    packed = fid.weights(fid.fit.parent.load_proposals(),directions)
    require({r:fid.packed._hash_bank(packed[r]) for r in ROLES} == sel['physical'], 'Packed V parent or arm differs')
    packer = fid.packed.NunchakuWeightPacker(4)
    for name,values in directions.items():
        for role in ROLES:
            logical = packer.unpack_lowrank_weight(packed[role][name], down=False)
            require(not logical[2240:].count_nonzero() and torch.equal(
                logical[:2240].view(torch.int16), values['original' if role=='parent' else role].view(torch.int16)),
                'Packed NVFP4 low-rank bytes disagree with logical BF16 factor at '+name)
    features,measured = fid.evaluate('search',rows,list(ROLES[1:]),None,None,None,spec,True)
    fid.inherited.matches(measured,sel['report'])
    real = features.pop('reference')
    features['parent'] = parent_features(rows,spec,sel,real)
    verify_numbers({r:fid.parent.fid_terms(features[r],real) for r in ROLES},sel['scores'])
    paths = [Path(__file__), protocol, selection, rows_file, fid.OUT/'fit_design.json', fid.OUT/'fit_receipt.json',
             fid.OUT/'values.safetensors', fid.OUT/'search128/execution.json', Path(fid.parent.__file__).with_name('pixart_kv_fid_search.py')]
    binding = dict(files={str(p.resolve().relative_to(ROOT)):fid.digest(p) for p in paths},packed_kv_sha256=sel['physical'],
                   feature_sha256=measured['feature_sha256']|{'parent':sel['parent_source']['sha256']},
                   parent_source=sel['parent_source'], row_receipts_sha256=measured['ordered_receipts_sha256'],
                   reference_jpegs_sha256=spec['references_sha256']['search'], ordered_rows_sha256=fid.objhash(rows))
    return rows,directions,features,real,binding


def geometry(arrays):
    """All subtraction is in float64 after BF16/float32 decoding; reductions use true input entries."""
    parent,null,positive,both = (np.asarray(arrays[r],dtype=np.float64) for r in ROLES)
    require(parent.shape==null.shape==positive.shape==both.shape and parent.size>0,'Misaligned feature/weight vectors')
    n,p,b = null-parent, positive-parent, both-parent
    residual = b-n-p
    return dict(size=residual.size,nonzero=int(np.count_nonzero(residual)),max_abs=float(np.abs(residual).max()),
                squared_norm={k:float(np.vdot(v,v)) for k,v in [('null_update',n),('positive_update',p),
                                                                  ('both_update',b),('interaction',residual)]})


def normalized(item):
    sq = item['squared_norm']
    ratio = lambda x: float(np.sqrt(sq['interaction']/x)) if x>0 else None
    return dict(**item,nonzero_fraction=item['nonzero']/item['size'],l2={k:np.sqrt(s) for k,s in sq.items()},
                interaction_rms=np.sqrt(sq['interaction']/item['size']),relative_to_both=ratio(sq['both_update']),
                relative_to_separate_rss=ratio(sq['null_update']+sq['positive_update']))


def summarize(parts):
    items = list(parts.values())
    return normalized(dict(size=sum(v['size'] for v in items),nonzero=sum(v['nonzero'] for v in items),
                           max_abs=max(v['max_abs'] for v in items),
                           squared_norm={k:sum(v['squared_norm'][k] for v in items) for k in items[0]['squared_norm']}))


def contrasts(values):
    return {key:{term:float(sum(c*values[r][term] for c,r in zip(coefficients,ROLES,strict=True))) for term in TERMS}
            for key,coefficients in CONTRASTS.items()}


def panel(features, real, labels):
    labels = np.asarray(labels)
    require(len(labels)==len(real) and set(labels)==set(range(GROUPS)) and np.ptp(np.bincount(labels))==0,
            'Changed paired deletion layout')
    def score(keep):
        return {r:fid.parent.fid_terms(features[r][keep],real[keep]) for r in ROLES}
    scores = score(slice(None))
    full = contrasts(scores)
    deleted = [contrasts(score(labels!=k)) for k in range(GROUPS)]
    results = {}
    for key, terms in full.items():
        result = {}
        for term, center in terms.items():
            leave = np.array([contrast[key][term] for contrast in deleted])
            se = np.sqrt((GROUPS-1)/GROUPS*sum((leave-leave.mean())**2))
            half = t.ppf(.975,GROUPS-1)*se
            result[term] = dict(value=center,delete_group=leave.tolist(),se=se,t95=[center-half,center+half])
        require(abs(terms['fid']-terms['mean_squared_distance']-terms['covariance_distance'])<1e-8,'Nonadditive FID terms')
        results[key] = result
    return scores,results


def run():
    rows,weights,features,real,binding = inputs()
    layers = {}
    for name in fid.fit.NAMES:
        arrays = {r:weights[name]['original' if r=='parent' else r].float().numpy() for r in ROLES}
        layers[name] = normalized(geometry(arrays))
    prompts = {row['id']:normalized(geometry({r:features[r][i] for r in ROLES})) for i,row in enumerate(rows)}
    ratio = np.array([p['relative_to_both'] for p in prompts.values()])
    groups = balanced(rows)
    scores,effects = panel(features,real,groups)
    result = dict(scope='Post-hoc analysis of the measured four SANA V search arms. Same fixed seeds, rows, real images and parent K. '
                        'Native repeat variability can contribute to terminal feature residuals. No independent confirmation.',
                  ordered_arms=list(ROLES), n=128, sources=binding, fid128=scores, contrasts=effects,
                  contrast_coefficients={k:list(v) for k,v in CONTRASTS.items()}, weights=dict(global_total=summarize(layers),layers=layers),
                  features=dict(global_total=summarize(prompts), prompts=prompts, relative_to_both_quantiles=dict(
                      zip(('min','q25','median','q75','max'),np.quantile(ratio,[0,.25,.5,.75,1]).tolist(),strict=True))),
                  deletion=dict(groups=GROUPS,rows_per_group=len(rows)//GROUPS,salt=SALT,
                      categories=[dict(Counter(r['category'] for r,g in zip(rows,groups,strict=True) if g==i)) for i in range(GROUPS)],
                      id_to_group={r['id']:int(g) for r,g in zip(rows,groups,strict=True)}),
                  new_images=0)
    fid.record(OUT/'results.json',result,immutable=True)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run()
