"""Compare image FD, teacher fidelity and native repeat gradients for the same 32 solver gains."""
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from pixart_poll_winner import store_result
import sana_terminal_channel_fid as channel
from sana_terminal_blend_register import read, require, sha


def alignment(rows):
    n, width = rows.shape
    require(n == 8 and width == 32 and np.isfinite(rows).all(), 'Expected eight 32-channel calibration gradients')
    gram = rows @ rows.T
    cross = float((gram.sum()-gram.trace())/(n*(n-1)))
    noise = float(rows.var(axis=0,ddof=1).sum()/n)
    require(abs(cross+noise-np.square(rows.mean(0)).sum())<1e-12, 'Prompt averaging identity failed')
    fractions, cosines = [], []
    indices = np.arange(n)
    for other in itertools.combinations(range(1,n),3):
        half = [0, *other]
        a = rows[half].sum(0)
        b = rows[~np.isin(indices,half)].sum(0)
        fractions.append(float(np.mean(np.sign(a)==np.sign(b))))
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        if denom > 0:
            cosines.append(float(a@b/denom))
    return dict(cross_prompt_dot=cross, trace_variance_of_mean=noise, splits=len(fractions),
                average_split_sign_agreement=float(np.mean(fractions)), average_split_cosine=float(np.mean(cosines)),
                min_split_cosine=min(cosines), max_split_cosine=max(cosines))


def compare(a,b):
    return dict(same_sign=int(np.sum(np.sign(a)==np.sign(b))),
                cosine=float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                rank_correlation=float(spearmanr(a,b).statistic))


def run():
    g_record = read(channel.out/'gradient.json')
    require(g_record['binding']==sha(channel.out/'binding.json'), 'Different image-gradient calibration')
    g = np.asarray(g_record['per_prompt'],dtype=np.float64)
    design = read(channel.parent/'design.json')['design']
    rows = channel.scalar.load_split(design,'fit')
    require([r['id'] for _,r,_ in rows] == [d['id'] for d in g_record['diagnostics']], 'Wrong row order')
    mse, repeat, energy, teacher_error = [], [], [], []
    for _,_,data in rows:
        def velocity(name,j):
            return channel.source.guided(data[name][j],4.5).double().numpy()
        now = velocity('native',-1)
        trend = velocity('native',-2)-now
        e = now-velocity('teacher',-1)
        rep = velocity('native_repeat',-1)
        rep_trend = velocity('native_repeat',-2)-rep
        # L is mean over all latent elements, with one independent gain per channel.
        mse.append(2*(e*trend).mean(axis=(1,2))/len(e))
        repeat.append(((now-rep)*(trend-rep_trend)).mean(axis=(1,2))/len(e))
        energy.append(np.square(trend).mean(axis=(1,2)))
        teacher_error.append(np.square(e).mean(axis=(1,2)))
    local = np.stack(mse)
    stochastic = np.stack(repeat)
    image = g.sum(0)
    contrast = g-g.mean(axis=1,keepdims=True)
    dirs = np.sign(g.sum(axis=1))
    scalars = dict(positive_prompt_sum=int((dirs>0).sum()), negative_prompt_sum=int((dirs<0).sum()),
                   prompt_sum=g.sum(axis=1).tolist())
    c = alignment(contrast)
    projection = max(0.,c['cross_prompt_dot'])
    shrink = projection/(projection+c['trace_variance_of_mean'])
    average = g.mean(axis=0)
    pooled = average.mean()+shrink*(average-average.mean())
    detail = dict(source_gradient=sha(channel.out/'gradient.json'),protocol=sha(channel.out/'protocol.json'),
                  source_capture_sha256=sha(channel.scalar.CAPTURE/'capture.json'),script_sha256=sha(Path(__file__)),
                  fit_ids=design['fit'],image_negative_channels=int((image<0).sum()),image_positive_channels=int((image>0).sum()),
                  scalar=scalars,full_fd_gradient=alignment(g),channel_contrasts=c,
                  teacher_mse_gradient=alignment(local),repeat_half_mse_gradient=alignment(stochastic),
                  image_vs_teacher=compare(image,local.mean(0)),image_vs_repeat=compare(image,stochastic.mean(0)),
                  teacher_vs_repeat=compare(local.mean(0),stochastic.mean(0)),negative_teacher_channels=int((local.mean(0)<0).sum()),
                  negative_repeat_channels=int((stochastic.mean(0)<0).sum()),positive_part_shrinkage=shrink,
                  resulting_box_step=(-.5*np.sign(pooled)).tolist(),
                  abs_image_gradient_vs_native_trend_power_spearman=float(spearmanr(abs(image),np.mean(energy,axis=0)).statistic),
                  abs_image_gradient_vs_native_teacher_mse_spearman=float(spearmanr(abs(image),np.mean(teacher_error,axis=0)).statistic),
                  per_prompt_teacher_mse_gradients=local.tolist(),per_prompt_repeat_gradients=stochastic.tolist())
    store_result(channel.out/'gradient_agreement.json',detail)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.no_grad():
        run()
