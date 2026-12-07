"""Measure the same native attention-gain perturbation on the two archived FLUX search protocols."""
from pathlib import Path

import numpy as np

from compare_flux_supervisors import SEARCH, label, read, read_feature, load_manifest
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import save


def score(directory, checkpoint, rows):
    design = read(directory/'design.json')
    if digest(SEARCH) != design['search']['sha256'] or len(rows)!=128:
        raise ValueError('Different search rows')
    realpath=directory/'search/real.npz'
    base=(1.,1.)
    candidate=(.9375,1.)
    x=[]
    measured=[]
    receipt=[]
    for p in (base,candidate):
        folder = directory/checkpoint/'search'/label(p)
        record = read(folder/'fid.json')
        cfg = read(folder/'config.json')
        if (read(folder/'manifest.json')!=rows or cfg['design_sha256']!=digest(directory/'design.json')
                or tuple(cfg['gains'])!=p or record['count']!=len(rows) or record['ref_features_sha256']!=digest(realpath)):
            raise ValueError('Wrong search deployment')
        data,meta=read_feature(folder/'features.npz',rows,record['features_sha256'],
                               dict(design['feature_policy'],config_sha256=digest(folder/'config.json')))
        if meta['image_hashes'] != [digest(folder/'images'/(r['filename']+'.png')) for r in rows]:
            raise ValueError('Search images changed')
        x.append(data)
        measured.append(record)
        receipt.append(digest(folder/'fid.json'))
    real,meta=read_feature(realpath,rows,digest(realpath), dict(design['feature_policy'],source='real MJHQ'))
    if meta['image_hashes']!=[digest(Path(r['reference_image'])) for r in rows]:
        raise ValueError('Real images changed')
    raw=[fid_terms(a,real) for a in x]
    if any(abs(v-measured[i][k])>1e-7 for i,arm in enumerate(raw) for k,v in arm.items()):
        raise ValueError('Published search FID changed')
    diff=paired_sensitivity(x[1],x[0],real,8,20261207)
    diff.pop('omitted_indices')
    return dict(control=checkpoint,steps=design['steps'],scores=raw,difference=diff,
                terms={k:raw[1][k]-raw[0][k] for k in raw[0]},receipts=receipt,
                median_feature_displacement_l2=float(np.median(np.linalg.norm(x[1].astype(float)-x[0],axis=1))),
                real_sha256=digest(realpath),design_sha256=digest(directory/'design.json'))


if __name__=='__main__':
    rows=load_manifest(SEARCH)
    variants={name:score(ROOT/f'results/{name}/direct_fid_gains_v1',control,rows)
              for name,control in [('flux','custom'),('flux_dev','official')]}
    if len({v['real_sha256'] for v in variants.values()})!=1:
        raise ValueError('Reference features differ between protocols')
    report=dict(gains=[[1.,1.],[.9375,1.]],variants=variants,source_sha256=digest(Path(__file__)),
                scope='Matched original search prompts and real features across two deployment protocols. The generator, '
                      'weights, step count, CFG and text conditioning differ. Search data only. Intervals use eight paired '
                      'prompt delete groups and are conditional on the realized outputs. The remaining gains are not selected here.')
    save(ROOT/'results/flux_dev/attention_probe_transfer128.json',report,immutable=True)
    for name,v in variants.items():
        print(name,v['difference']['full'],v['difference']['approximate_t95'],flush=True)
