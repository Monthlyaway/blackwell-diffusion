"""Archive per-PNG features and independently reconstruct the measured terminal blend image distances."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_poll_winner import store_result
from sana_terminal_blend_register import OUT, ROOT, SOURCE, read, require, sha
from verify_deployment_table import gaussian_fid


def replay():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Verify image features on CPU')
    fit, test = read(OUT/'fit.json'),read(OUT/'result.json')
    impl = read(OUT/'implementation.json')
    require(test['fit'] == sha(OUT/'fit.json') and fit['implementation'] == sha(OUT/'implementation.json')
            and test['design'] == fit['design'] == impl['design_sha256'] == sha(OUT/'design.json'), 'Unbound source measurements')
    plan = read(OUT/'design.json')['design']
    ref = read(SOURCE/'scoring_inputs.json')
    def verified_matrix(key, expected, manifest):
        path = ROOT/ref[key]
        require(sha(path) == ref[expected] == plan['sources'][ref[key]], 'Different anchor or real reference features')
        with np.load(path,allow_pickle=False) as data:
            require(data['ids'].tolist() == [r['id'] for r in read(manifest)], 'Changed row ordering')
            return data['features']
    anchor = verified_matrix('anchor_features','anchor_features_sha256',ROOT/ref['anchor_manifest'])
    real = verified_matrix('real_fit_features','real_fit_sha256',ROOT/'results/fid_protocol/real_fit2500/manifest.json')
    scorer = ImageEvaluator(device='cpu',batch_size=1)
    arrays,errors = {},{}
    for split,run,record in [('fit','native',fit['fit']), *[('heldout',r,x) for r,x in test['image'].items()]]:
        require(len(plan[split]) == 8, 'Different held-out population')
        arrays[split+'_ids'] = np.array(plan[split])
        for arm,entries in record['rows'].items():
            label = split+'_'+run+'_'+arm
            require([e['id'] for e in entries] == plan[split] and all(e['generation']==run for e in entries), 'Wrong FID cohort')
            matrix = []
            for rec in entries:
                path = ROOT/rec['image']
                require(sha(path)==rec['png_sha256'], 'PNG mismatch')
                v = scorer.fid_features([path])[0]
                require(sha256(v.tobytes()).hexdigest()==rec['feature_sha256'], 'Decoded feature differs')
                matrix.append(v)
            arrays[label] = np.stack(matrix)
            actual = gaussian_fid(np.concatenate([anchor,arrays[label]]),real)
            errors[label] = abs(actual-record['fd'][arm])
    require(max(errors.values()) < 1e-7, 'Independent anchored image FD differs')
    path = OUT/'features.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as old:
            require(set(old.files) == set(arrays) and all(np.array_equal(old[k],v) for k,v in arrays.items()), 'Changed feature archive')
    else:
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez_compressed(f,**arrays)
                f.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    store_result(OUT/'feature_verification.json',dict(source=sha(OUT/'result.json'),fitted=sha(OUT/'fit.json'),
                 verifier=sha(Path(__file__)),feature_archive=sha(path),independent_fid=sha(Path(gaussian_fid.__code__.co_filename)),
                 max_abs_fd_difference=max(errors.values()),absolute_errors=errors,
                 anchors=ref['anchor_features_sha256'],training_reference=ref['real_fit_sha256']))


if __name__ == '__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        replay()
