"""Select a physical FLUX decoder convolution by image FID and test its precision interaction."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


FIT = {'stock':'stock','teacher':'teacher','real':'real_corrected'}
HOLD = ('native_stock','native_selected','bf16_stock','bf16_selected')
SEED = 20261206


def winner(scores, alpha):
    require(set(scores) == set(alpha) == set(FIT) and alpha['stock'] == 0
            and np.isfinite(list(scores.values())+list(alpha.values())).all(), 'Invalid physical fit scores or alphas')
    return min(scores,key=lambda a:(scores[a],a != 'stock',abs(alpha[a]),a))


def checked_images(root, rows, records, roles):
    ids = [r['id'] for r in rows]
    require(len(ids) == len(set(ids)) and ids == [r['id'] for r in records], 'Unpaired image source rows')
    paths, references = set(), []
    for row, rec in zip(rows,records,strict=True):
        require(row['seed'] == rec['seed'] and set(rec['images']) == {'real',*roles}, 'Different seed or physical source arms')
        for arm, img in rec['images'].items():
            rel = Path(img['path'])
            require(not rel.is_absolute() and '..' not in rel.parts, 'Expected repository-relative image path')
            path = (root/rel).resolve()
            require(digest(path) == img['sha256'], 'Physical image differs from registered SHA')
            if arm == 'real':
                require(path == (root/row['reference_image']).resolve(), 'Mismatched real reference JPEG')
                references.append(img['sha256'])
            else:
                require(path.suffix.lower() == '.png' and path not in paths, 'Duplicated or non-PNG generated source')
                paths.add(path)
    return references


def checked_generation(d, stage, proto, spec, src, rows, selection):
    precisions = ['native'] if stage == 'fit' else ['native','bf16']
    require(set(src['generated']) == set(precisions), 'Missing native/BF16 generation receipt')
    for precision in precisions:
        folder = d.OUT/stage/precision
        labels = FIT if stage == 'fit' else {'stock':precision+'_stock',read(d.OUT/'selection.json')['winner']:precision+'_selected'}
        ex = folder/'execution.json'
        physical = {k:spec['physics'][k]['identity'] for k in labels}
        require(read(ex) == dict(protocol=proto,stage=stage,precision=precision,selection=selection,physical=physical),
                'Different decoder words or denoiser precision')
        path = folder/'generated.json'
        done = read(path)
        run = digest(ex)
        require(digest(path) == src['generated'][precision] and done['protocol'] == proto and done['run'] == run
                and done['n'] == len(rows) == len(done['rows']), 'Wrong physical generation receipt')
        for session,signature in done['sessions'].items():
            p = folder/'sessions'/(session+'.json')
            require(digest(p) == signature and read(p)['run'] == run, 'Different rendering session')
        for i,(row,rec,cond) in enumerate(zip(rows,src['rows'],spec['conditions'][stage],strict=True)):
            marker = folder/'rows'/(row['filename']+'.json')
            item = read(marker)
            require(digest(marker) == done['rows'][i] and item['run'] == run and item['id'] == row['id']
                    and item['seed'] == row['seed'] and item['embedding'] == cond['embedding'] and item['session'] in done['sessions']
                    and item['images'] == {k:rec['images'][k] for k in labels.values()}, 'Generated row, image or condition changed')
            if stage == 'fit':
                require(item['stock_rgb'] == item['replayed_stock_rgb'] and len(item['stock_rgb']) == 64,
                        'Stock VAE replay differs from ordinary image')


def archive(d, stage, protocol, rows, selection=None):
    folder = d.OUT/stage
    files = [folder/k for k in ('sources.json','banks.json','banks.npz')]
    src,receipt = read(files[0]),read(files[1])
    hashes = dict(sources=digest(files[0]),banks=digest(files[1]),archive=digest(files[2]))
    ids = [r['id'] for r in rows]
    roles = tuple(FIT.values()) if stage == 'fit' else HOLD
    require(src['protocol'] == receipt['protocol'] == protocol and receipt['source_sha256'] == hashes['sources']
            and receipt['archive_sha256'] == hashes['archive'] and receipt['ids'] == ids and receipt['n'] == len(ids)
            and len(rows) == (128 if stage=='fit' else 256),'Feature bank, sources, protocol, count or order changed')
    if stage == 'holdout':
        require(selection is not None and src.get('selection') == selection
                and receipt.get('selection') == selection, 'Holdout belongs to another selection')
    refs = checked_images(d.ROOT,rows,src['rows'],roles)
    spec = read(d.OUT/'protocol.json')
    require([(r['id'],r['seed'],v) for r,v in zip(rows,refs,strict=True)] ==
            [(r['id'],r['seed'],r['reference']) for r in spec['conditions'][stage]],'Different registered physical prompt or reference')
    checked_generation(d,stage,protocol,spec,src,rows,selection)
    with np.load(files[2],allow_pickle=False) as packed:
        require(set(packed.files) == {'ids','real',*roles} and packed['ids'].tolist() == ids,
                'Wrong archive arm mapping or row order')
        data = {k:packed[k] for k in ('real',*roles)}
    require(all(x.shape == (len(rows),2048) and x.dtype == np.float32 and np.isfinite(x).all()
                for x in data.values()),'Invalid clean Inception data')
    require(set(receipt['arm_files']) == set(data),'Incomplete arm-level Inception provenance')
    for role,x in data.items():
        path = folder/'features'/(role+'.npz')
        require(digest(path) == receipt['arm_files'][role], 'Changed arm-level Inception features')
        image_hashes = [r['images'][role]['sha256'] for r in src['rows']]
        expected = dict(spec['scorer'],protocol=protocol,sources=hashes['sources'],arm=role,image_hashes=image_hashes,
                        manifest_sha256=digest(d.PANELS[stage]),real2500_manifest_sha256=spec['scorer']['manifest_sha256'])
        with np.load(path,allow_pickle=False) as arm:
            require(arm['ids'].tolist() == ids and np.array_equal(x,arm['features'])
                    and json.loads(arm['provenance'].item()) == expected,'Wrong Inception extractor, images or physical arm')
    return data, hashes, refs


def large_reference(d, spec, rows, references):
    folder = d.ROOT/'results/fid_protocol/real_fit2500'
    panel, matrix = folder/'manifest.json',folder/'features.npz'
    for path in (panel,matrix):
        require(spec['sources'][str(path.relative_to(d.ROOT))] == digest(path), 'Large FID training reference changed')
    refrows = read(panel)
    ids = [r['id'] for r in refrows]
    images = [digest(d.ROOT/r['reference_image']) for r in refrows]
    require(len(set(ids)) == len(ids) == len(set(images)) == 2500 and set(ids).isdisjoint(r['id'] for r in rows)
            and set(images).isdisjoint(references), 'Real2500 overlaps the fit prompts or matched reference JPEGs')
    with np.load(matrix,allow_pickle=False) as source:
        real = source['features']
        if 'ids' in source.files:
            require(source['ids'].tolist() == ids,'Different portable real2500 order')
        if 'provenance' in source.files:
            meta = json.loads(source['provenance'].item())
            if 'image_hashes' in meta:
                require(meta['image_hashes'] == images,'Real2500 feature provenance differs from actual JPEGs')
    plan_path = folder/'protocol.json'
    plan = read(plan_path)
    require(spec['sources'][str(plan_path.relative_to(d.ROOT))] == digest(plan_path)
            and plan['manifest_sha256'] == digest(panel) and plan['scoring'] == spec['scorer']
            and plan['ordered_image_hashes_sha256'] == sha256('\n'.join(images).encode()).hexdigest(),
            'Wrong ordered real2500 JPEG bytes or Inception policy')
    require(real.shape == (2500,2048) and real.dtype in (np.float32,np.float64) and np.isfinite(real).all(),
            'Invalid real2500 features')
    return real


def image_fids(arms, real):
    reference = FixedReference(real)
    scores = {}
    for name,features in arms.items():
        empirical = gaussian_fid(features,real)
        gram = reference.bind(features).fid(np.arange(len(features)))
        require(np.isfinite(empirical) and abs(empirical-gram) < 1e-7, 'Independent Gaussian and Gram FIDs disagree')
        scores[name] = empirical
    return scores


def fit_result(d, proto):
    spec = read(d.OUT/'protocol.json')
    alphas = spec['alpha']
    physical = {k:spec['physics'][k]['identity'] for k in FIT}
    require(len(set(physical.values())) == len(FIT), 'Unexpected aliased physical decoder endpoints')
    rows = d.rows('fit')
    bank, receipt, refs = archive(d,'fit',proto,rows)
    large = large_reference(d,spec,rows,refs)
    arms = {k:bank[v] for k,v in FIT.items()}
    primary,secondary = image_fids(arms,large),image_fids(arms,bank['real'])
    chosen = winner(primary,alphas)
    return dict(protocol=proto,winner=chosen,alpha=alphas[chosen],physical=physical[chosen],fit_archive=receipt['archive'],
                fit_sources=receipt['sources'],fit_receipt=receipt['banks'],primary_fid=primary,secondary_fid=secondary,
                n=len(rows),primary_real_n=len(large),secondary_real_n=len(bank['real'])), rows, refs


def select(d):
    proto = d.register()
    selection, _, _ = fit_result(d,proto)
    store_result(d.OUT/'selection.json',selection)
    if selection['winner'] == 'stock':
        close_stock(d,selection)
    return selection


def close_stock(d,selection):
    store_result(d.OUT/'completion.json',dict(protocol=selection['protocol'],selection=digest(d.OUT/'selection.json'),
                 winner='stock',alpha=selection['alpha'],new_holdout_images=0,latency=None))


def factorial(arms, real):
    n = len(real)
    require(set(arms) == set(HOLD) and n >= 16 and n%8 == 0 and all(x.shape == real.shape for x in arms.values()),
            'Expected four aligned physical image banks for a paired eight-group contrast')
    omitted = np.random.Generator(np.random.PCG64(SEED)).permutation(n).reshape(8,-1)
    table = [image_fids(arms,real)]
    for group in omitted:
        keep = np.ones(n,dtype=bool)
        keep[group] = False
        table.append(image_fids({k:x[keep] for k,x in arms.items()},real[keep]))
    native = np.array([s['native_selected']-s['native_stock'] for s in table])
    bf16 = np.array([s['bf16_selected']-s['bf16_stock'] for s in table])
    contrasts = {}
    for label, values in [('native',native),('bf16',bf16),('interaction',native-bf16)]:
        deleted = values[1:]
        se = float(np.sqrt(7/8*np.sum((deleted-deleted.mean())**2)))
        width = float(t.ppf(.975,7))*se
        contrasts[label] = dict(delta=float(values[0]),deleted=deleted.tolist(),se=se,t95=[values[0]-width,values[0]+width])
    return dict(scores=table[0],deleted_scores=table[1:],contrasts=contrasts,seed=SEED,omitted_indices=omitted.tolist(),
                orientation='Selected minus stock within precision; interaction is native change minus BF16 change. '
                            'Delete groups jointly omit each prompt from its matched real JPEG and all four generated banks.')


def holdout(d):
    path = d.OUT/'selection.json'
    require(path.is_file(),'Freeze a physical fit winner before holdout')
    proto = d.register()
    expected, fit_rows, fit_refs = fit_result(d,proto)
    store_result(path,expected)
    if expected['winner'] == 'stock':
        close_stock(d,expected)
        return
    rows = d.rows('holdout')
    data, receipt, refs = archive(d,'holdout',proto,rows,digest(path))
    require({r['id'] for r in rows}.isdisjoint(r['id'] for r in fit_rows) and set(refs).isdisjoint(fit_refs),
            'Training overlaps historical holdout prompts or reference images')
    real = data.pop('real')
    summary = dict(protocol=proto,selection=digest(path),winner=expected['winner'],alpha=expected['alpha'],
                   physical=expected['physical'],n=len(rows),ids=[r['id'] for r in rows],holdout=receipt,**factorial(data,real))
    store_result(d.OUT/'holdout_fid.json',summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('select','holdout'))
    args = parser.parse_args()
    import flux_vae_contrast as driver
    with (driver.OUT/'.score.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        {'select':select,'holdout':holdout}[args.stage](driver)
