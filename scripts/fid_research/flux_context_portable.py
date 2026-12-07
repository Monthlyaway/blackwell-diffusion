"""Export compact, lossless text inputs and replay trained FLUX policies without checkpoints or PNGs."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from flux_context_gain import (DONOR, OUT, PANELS, REAL, TRAIN, array_hash, dev_bank, digest,
                               gather, policy, read, read_weights, require, save, schnell_bank)
from flux_schnell_prompt_verify import fit_check
from verify_deployment_table import gaussian_fid


def conditions(model, split, selection):
    if split == 'train':
        return selection['models'][model]['train_conditions']
    return read(OUT/f'routes_{model}.json')['conditions']


def export(model,split,selection):
    train = split == 'train'
    field = 'projected' if train else 'mean'
    p = OUT/f'{model}_{split}_{field}.npz'
    rows = read(TRAIN if train else PANELS[model])
    w,b,info = read_weights(model,full=False)
    require(info == selection['models'][model]['checkpoint'],'Checkpoint binding mismatch')
    m,h,_,_ = gather(model,rows,w,b,info)
    x = h if train else m
    ids = np.array([r['id'] for r in rows])
    require(array_hash(x) == conditions(model,split,selection)[field+'_sha256'],'Different moment bytes')
    if p.exists():
        with np.load(p,allow_pickle=False) as f:
            require(np.array_equal(ids,f['ids']) and np.array_equal(x,f[field]),'Changed portable bank')
    else:
        with NamedTemporaryFile(dir=OUT,delete=False) as f:
            np.savez_compressed(f,ids=ids,**{field:x})
        Path(f.name).replace(p)


def verify(model,split,selection):
    train = split == 'train'
    field = 'projected' if train else 'mean'
    p = OUT/f'{model}_{split}_{field}.npz'
    with np.load(p,allow_pickle=False) as f:
        ids,x = f['ids'].tolist(),f[field]
    proof = conditions(model,split,selection)
    require([r['id'] for r in proof['rows']] == ids and array_hash(x) == proof[field+'_sha256'],
            'Portable text matrix no longer matches frozen native moment hashes')
    d = DONOR[model]
    if train:
        old = read(d/'selection.json')
        source = old['training_sources' if model == 'schnell' else 'sources']
    else:
        source = read(d/'outcome.json')['sources']
    bank_ids,image_bank = (schnell_bank(split,source,len(ids)) if model == 'schnell' else dev_bank(split,source))
    require(ids == bank_ids,'Different portable text/image order')
    if train:
        require(digest(REAL) == read(OUT/'protocol.json')['real2500_sha256'],'Different fixed reference')
        with np.load(REAL,allow_pickle=False) as f:
            audit = fit_check(selection['models'][model]['fit'],ids,{**image_bank,'pooled_clip':x},f['features'])
    else:
        frozen = read(OUT/f'routes_{model}.json')
        params = selection['models'][model]
        predicted = policy.response(x,params['folded'])
        mask = predicted < 0
        require(np.array_equal(mask,frozen['adaptive']) and
                np.allclose(predicted,frozen['predicted_cost'],atol=1e-8,rtol=0),'Portable routing mismatch')
        routed = np.where(mask[:,None],image_bank['challenger'],image_bank['unit'])
        fid = gaussian_fid(routed,image_bank['reference'])
        require(abs(fid-read(OUT/f'outcome_{model}.json')['scores']['adaptive'])<1e-7,'Portable image FID differs')
        audit = dict(adaptive_fid=fid,challenger=int(mask.sum()))
    return dict(matrix_sha256=digest(p),image_bank_sources=source,verification=audit)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('export','verify'))
    cli.add_argument('model',choices=('dev','schnell'))
    cli.add_argument('split',choices=('train','holdout'))
    args = cli.parse_args()
    selection = read(OUT/'selection.json')
    if args.stage == 'export':
        export(args.model,args.split,selection)
    result = verify(args.model,args.split,selection)
    receipt = OUT/f'portable_{args.model}_{args.split}.json'
    signature = digest(OUT/'selection.json')
    if args.stage == 'export':
        save(receipt,dict(selection=signature,implementation=digest(Path(__file__)),**result))
    else:
        frozen = read(receipt)
        require(frozen['selection'] == signature and frozen['implementation'] == digest(Path(__file__))
                and frozen['image_bank_sources'] == result['image_bank_sources']
                and frozen['matrix_sha256'] == result['matrix_sha256'], 'Different signed portable evidence')
    print(json.dumps(result['verification'],indent=2))
