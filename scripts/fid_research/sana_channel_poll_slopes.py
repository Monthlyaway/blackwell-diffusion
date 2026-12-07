"""Compare decoded Walsh secants to velocity MSE, endpoint-feature FD and the separate adjoint."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
import sana_terminal_channel_poll as study
from verify_sana_channel_poll import basis

OUT, ROOT = study.OUT, study.ROOT
read, require, sha = study.read, study.require, study.sha


def agreement(first,second):
    first,second = np.asarray(first,np.float64),np.asarray(second,np.float64)
    require(first.shape == second.shape == (4,) and np.isfinite([first,second]).all(), 'Expected four finite directions')
    lengths = np.linalg.norm(first)*np.linalg.norm(second)
    return dict(cosine=float(first@second/lengths) if lengths else None,
                sign_agreement=int((np.sign(first)==np.sign(second)).sum()),
                mean_absolute_difference=float(np.abs(first-second).mean()))


def base_slopes():
    design, h = study.bind()
    supplement = read(OUT/'slope_protocol.json')
    require(supplement['parent'] == sha(OUT/'protocol.json'), 'Supplement has a different parent')
    poll = read(OUT/'poll.json')
    fit = read(OUT/'fit.json')
    result = read(OUT/'result.json')
    check = read(OUT/'verification.json')
    require(result['fit_sha256'] == check['fit'] == sha(OUT/'fit.json') and check['result'] == sha(OUT/'result.json')
            and check['poll'] == fit['poll_sha256'] == sha(OUT/'poll.json')
            and poll['features_sha256'] == sha(OUT/'poll_features.npz'), 'Incomplete poll measurement')
    h = basis(read(OUT/'protocol.json'))
    measured=np.asarray(poll['slopes'])
    anchor,real = study.scalar.reference_banks()
    with np.load(OUT/'fit_features.npz',allow_pickle=False) as ctl, np.load(OUT/'poll_features.npz',allow_pickle=False) as probes:
        require(ctl['ids'].tolist() == probes['ids'].tolist() == design['fit'],'Different slope fit panel')
        fd,cot = fid_cotangent(np.concatenate([anchor,ctl['stock']]),real)
        require(abs(fd-fit['scores']['stock']) < 1e-7,'Wrong feature tangent origin')
        cot = cot[-8:]
        first_order = []
        nonlinear = []
        for j in range(4):
            diff = probes[f'h{j}_plus'].astype(np.float64)-probes[f'h{j}_minus'].astype(np.float64)
            predicted = float(np.vdot(cot,diff/.5))
            first_order.append(predicted)
            nonlinear.append(float(measured[j]-predicted))
    local_rows=[]
    for i,row,data in study.scalar.load_split(design,'fit'):
        g = study.source.guided
        v,t = g(data['native'][-1],4.5).double(),g(data['teacher'][-1],4.5).double()
        diff = g(data['native'][-2],4.5).double()-v
        per_channel = (2.*(v-t)*diff).mean((1,2))/v.shape[0]
        local_rows.append((h@per_channel.numpy()).tolist())
    local=np.mean(local_rows,axis=0)
    local_comparison=agreement(measured,local)
    del local_comparison['mean_absolute_difference']  # Velocity MSE and image FD have different units.
    return dict(implementation=sha(Path(__file__)),protocol=sha(OUT/'slope_protocol.json'),verified=sha(OUT/'verification.json'),
                fit_ids=design['fit'],directions=h.tolist(),measured_image_fd=measured.tolist(),
                first_order_feature_fd=first_order,nonlinear_fd_remainder=nonlinear,
                feature_tangent_agreement=agreement(measured,first_order),
                teacher_mse_first_draw=local.tolist(),teacher_mse_per_prompt=local_rows,
                teacher_mse_agreement=local_comparison)


def compare_adjoint():
    info=read(OUT/'slope_diagnostics.json')
    root=OUT.parent/'terminal_channel_fid_v1'
    gradient=read(root/'gradient.json')
    require(gradient['binding']==sha(root/'binding.json') and [r['id'] for r in gradient['diagnostics']]==info['fit_ids'],
            'Different VJP or training panel')
    fit=read(OUT/'fit.json')
    require(abs(gradient['base']-fit['scores']['stock'])<1e-7,'Different image-FD value at stock')
    vector=np.asarray(gradient['per_prompt']).sum(0)
    require(np.array_equal(vector,gradient['gradient']),'Different per-prompt VJPs')
    projection=np.asarray(info['directions'])@vector
    store_result(OUT/'adjoint_comparison.json',dict(slope_diagnostics=sha(OUT/'slope_diagnostics.json'),
                 gradient_sha256=sha(root/'gradient.json'),adjoint_protocol=sha(root/'protocol.json'),
                 adjoint_slopes=projection.tolist(),measured_image_fd=info['measured_image_fd'],
                 decoded_secant_agreement=agreement(projection,info['measured_image_fd']),
                 feature_tangent_agreement=agreement(projection,info['first_order_feature_fd'])))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('measure','adjoint'))
    mode=cli.parse_args().mode
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if mode=='measure':
            store_result(OUT/'slope_diagnostics.json',base_slopes())
        else:
            compare_adjoint()
