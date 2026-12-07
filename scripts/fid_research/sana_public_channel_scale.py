"""Measure which public SANA native query errors can be corrected by its existing wcscales alone."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from torch.nn import functional as F
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.quantizer import round_e2m1
from flux_dev_packed_weight_audit import packed_vector
import sana_public_bias_response as response
import sana_public_channel_scale_pack as pack
from sana_masked_attention_replay import branch_rows, captions, sdpa
from sana_masked_kv_proposal import cache_path

ROOT, WIDTH, require, digest = response.ROOT, response.WIDTH, response.require, response.digest
OUT = ROOT/'results/sana/public_channel_scale_v1'
SOURCE = response.OUT/'result.json'
SOURCE_SHA = '614d59cdc7528f80365f840048c18c596d133ac8d6b061829dc26e5a3283aa33'
SPLITS = ('fit', 'heldout')


def read(path):
    return json.loads(path.read_text())


def load_sets(teacher, source, bound):
    gate, receipt = response.read_gate_module()
    coverage_path = ROOT/'results/sana/text_kv_mask_diagnostic_v1/coverage.json'
    bound(coverage_path)
    coverage = read(coverage_path)
    sets = []
    for dirname, offset in [('activations',0),('heldout_activations',8)]:
        files = {}
        folder, archive, rows = gate.capture_inputs(dirname,offset,files)
        for p,h in files.items():
            require(h == source['source_sha256'][p], 'Changed capture manifest')
        witnesses = coverage['results'][dirname]['rows']
        require([w['id'] for w in witnesses] == [r['id'] for r in rows], 'Caption row order differs')
        for row in rows:
            bound(cache_path(row))
        cap, spans = captions(teacher,rows,archive['metadata'],witnesses)
        sets.append((folder,archive,rows,cap,spans))
    ids = [r['id'] for _,_,rows,_,_ in sets for r in rows]
    require(len(set(ids)) == 16 and ids == source['prompt_ids'] == receipt['captures']['prompt_ids'], 'Changed fit or holdout rows')
    return sets


def load_capture(data, name, bound):
    folder, archive, _, _, _ = data
    path = folder/(name+'.pt')
    bound(path)
    obj = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    info = obj['token_info']
    require(obj['metadata'] == archive['metadata'] and name in archive['layers'] and info['shapes'] == [(2,1024,WIDTH)]
            and info['calls'] == 160 and info['steps'] == 20 and info['sampling'] == 'uniform rows per full denoising call'
            and obj['x'].dtype == torch.bfloat16 and obj['x'].shape == (2080,WIDTH), 'Unexpected capture at '+name)
    return obj


def channel_moments(main, err, branches):
    """Main and signed teacher-minus-stock error have shape prompt, step, row, channel."""
    m = {}
    for ix in branches:
        x = main[:,:,ix,:].double().flatten(0,2)
        e = err[:,:,ix,:].double().flatten(0,2)
        for k,z in [('x',x),('e',e),('xx',x.square()),('ee',e.square()),('xe',x*e)]:
            m[k] = m.get(k,0.) + z.mean(0)/len(branches)
    m['slope'] = torch.where(m['xx']>0, m['xe']/m['xx'].clamp_min(1e-300), 0.)
    m['parallel'] = m['slope']*m['xe']
    m['orthogonal'] = m['ee']-m['parallel']
    m['cov_xe'] = m['xe']-m['x']*m['e']
    require(m['orthogonal'].min() > -1e-9 and all(v.isfinite().all() for v in m.values()), 'Invalid projection moments')
    return m


def output_for_scale(proj, terms, scale):
    main, rank, shape = terms
    base = (main.double()*scale.double()+proj.bias.double()).bfloat16().float()
    return torch.addmm(base,rank,proj.up.T).bfloat16().reshape(shape)


def fit_scale(outer, stats):
    # Parameterized as an absolute addition to each stock scale; equivalent relative gains = addition / outer.
    # Clamp a nonpositive unconstrained endpoint to the smallest positive normal BF16.
    continuous = (outer.double()+stats['slope']).clamp_min(torch.finfo(torch.bfloat16).tiny)
    require(continuous.isfinite().all(), 'Invalid channelwise LS endpoint')
    delta = torch.maximum((continuous-outer.double()).float(), torch.nextafter(-outer.float(),torch.zeros_like(outer.float())))
    # Float32 delta may not encode an endpoint many orders smaller than its parent at gain 1.
    require(((outer.float()+delta)>0).all(), 'Nonpositive scale after float32 direction serialization')
    return delta.contiguous()


def moments_of_input(x, proj, branches):
    z = (x.float()/proj.smooth).bfloat16().float()
    groups = z.view(*z.shape[:-1], WIDTH//16,16)
    scale = (groups.abs().amax(-1,keepdim=True)*(1./6.)).clamp_max(448.)
    codes = round_e2m1(groups * torch.where(scale>0,scale.reciprocal(),0.))
    encoded = (codes*scale.to(torch.float8_e4m3fn).float()).reshape_as(z)
    return {'hidden':response.error_cells(x,0,branches), 'smooth_hidden':response.error_cells(z,0,branches),
            'act_nvfp4_error':response.error_cells(encoded,z,branches)}


def local_attention(q, k, v, spans, branches):
    out = torch.empty_like(q)
    for p,loc in enumerate(spans):
        for ix,span in zip(branches,loc,strict=True):
            out[p,:,ix] = sdpa(q[p,:,ix],k[span],v[span],20).bfloat16()
    return out


def describe(x):
    x = x.detach().double().flatten()
    return dict(mean=x.mean().item(),min=x.min().item(),median=torch.quantile(x,.5).item(),
                q05=torch.quantile(x,.05).item(),q95=torch.quantile(x,.95).item(),max=x.max().item())


def file_arrays(path, arrays, check=False):
    arrays = {k:np.stack(v) for k,v in arrays.items()}
    if path.is_file() or check:
        with np.load(path,allow_pickle=False) as old:
            require(set(old)==set(arrays) and all(np.array_equal(v,old[k]) for k,v in arrays.items()), 'Different numeric archive '+str(path))
    else:
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp)/path.name
            np.savez_compressed(staged,**arrays)
            staged.replace(path)


def summarize(banks):
    info = {}
    for metric,blocks in banks.items():
        v = torch.stack(blocks)
        require(v.shape == (20,8,20,2) and torch.isfinite(v).all(), 'Missing local metric '+metric)
        info[metric] = dict(mse=v.mean().item(),rms=v.mean().sqrt().item(),branch_mse=v.mean((0,1,2)).tolist(),
                    prompt_mse=v.mean((0,2,3)).tolist(),block_mse=v.mean((1,2,3)).tolist(),step_mse=v.mean((0,1,3)).tolist())
    for name in ('query','attn_teacher','attn_recorded','out','post'):
        stock,fit = [torch.stack(banks[name+'_'+suffix]) for suffix in ('stock','fit')]
        gains = {}
        for role,axes in [('prompt',(0,2,3)),('block',(1,2,3)),('step',(0,1,3)),('block_step',(1,3))]:
            d = (fit-stock).mean(axes)
            gains[role] = dict(improved=int((d<0).sum()),equal=int((d==0).sum()),total=d.numel())
        info[name+'_comparison'] = dict(mse_ratio=(fit.mean()/stock.mean()).item(),by_axis=gains,
                    positive_branch_mse_ratio=(fit[...,1].mean()/stock[...,1].mean()).item())
    return info


def audit(check):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and digest(SOURCE) == SOURCE_SHA, 'Use CPU and original authenticated public response study')
    source = read(SOURCE)
    require(digest(Path(response.__file__)) == 'bf502e4ff22df6e41a4f12bc9768ea6d14e5220c794e58c766506125cecd8458',
            'Changed native response emulator')
    files = {}
    def bound(path):
        name = str(path.relative_to(ROOT))
        h = digest(path)
        require(source['source_sha256'][name] == h, 'Changed archived input '+name)
        files[name] = h
    public_path = response.MODELDIR/'transformer_blocks.safetensors'
    for p in [response.LOCAL_MODEL,public_path,Path(response.__file__),Path(sdpa.__code__.co_filename),
              Path(packed_vector.__code__.co_filename),Path(round_e2m1.__code__.co_filename)]:
        bound(p.resolve())
    branches = branch_rows()[1]
    cells = {s:defaultdict(list) for s in SPLITS}
    channels, diagnostics, directions = defaultdict(list),[],{}
    with safe_open(response.LOCAL_MODEL,framework='pt',device='cpu') as teacher, safe_open(public_path,framework='pt',device='cpu') as public:
        sets = load_sets(teacher,source,bound)
        for block,key in enumerate(pack.KEYS):
            stem = f'transformer_blocks.{block}.'
            q = response.PackedProjection(public,key.rsplit('.',1)[0])
            o = response.PackedProjection(public,stem+'cross_attn.out_proj')
            raw = public.get_tensor(key)
            qweight = teacher.get_tensor(stem+'attn2.to_q.weight')
            qbias = teacher.get_tensor(stem+'attn2.to_q.bias')
            oweight = teacher.get_tensor(stem+'attn2.to_out.0.weight')
            obias = teacher.get_tensor(stem+'attn2.to_out.0.bias')
            kw = public.get_tensor(stem+'cross_attn.kv_linear.weight')
            kb = public.get_tensor(stem+'cross_attn.kv_linear.bias')
            require(torch.equal(qbias,q.bias) and torch.equal(obias,o.bias) and all(
                    torch.equal(chunk,teacher.get_tensor(stem+'attn2.to_'+kv+'.'+tag)) for src,tag in [(kw,'weight'),(kb,'bias')]
                    for chunk,kv in zip(src.chunk(2),'kv',strict=True)), 'Changed public bias or caption K/V')
            main_w = q.main_weight.float()/q.smooth[None,:]
            eff = q.outer[:,None]*main_w + q.up@q.down.float()
            layer, slopes = {},[]
            for split, data in zip(SPLITS,sets,strict=True):
                _,_,_,cap,spans = data
                obj = load_capture(data,stem+'attn2.to_q',bound)
                require(torch.equal(qweight,obj['weight']) and torch.equal(qbias,obj['bias']), 'Changed captured BF16 teacher')
                h = obj['x'].reshape(8,20,13,WIDTH)
                tgt = F.linear(h,qweight,qbias)
                terms = q.terms(h)
                stock = q.output(terms)
                require(torch.equal(stock,output_for_scale(q,terms,q.outer)), 'Zero overlay changed BF16 query')
                main = terms[0].reshape_as(h)
                err = tgt.float()-stock.float()
                m = channel_moments(main,err,branches)
                slopes.append(m['slope'])
                if split == 'fit':
                    directions[key] = fit_scale(q.outer,m)
                packed = pack.change_scale(raw,directions[key],1.)
                scale = packed_vector(packed)[:WIDTH].float()
                candidate = output_for_scale(q,terms,scale)
                c = cells[split]
                def save(metric,a,b=0):
                    c[metric].append(response.error_cells(a,b,branches))
                for metric,v in moments_of_input(h,q,branches).items():
                    c[metric].append(v)
                save('pre_wcscale_main',main)
                save('scaled_main',main*q.outer)
                save('low_rank',(terms[1]@q.up.T).reshape_as(h))
                save('query_target',tgt)
                save('query_stock',stock,tgt)
                save('query_fit',candidate,tgt)
                static = F.linear(h.float(),eff,qbias.float())
                save('query_weight_only',static,tgt)
                save('query_input_and_rounding',stock,static)
                save('query_linearization_error',candidate.float()-stock.float(),main*(scale-q.outer))
                k,v = F.linear(cap,kw,kb).chunk(2,dim=-1)
                recorded = load_capture(data,stem+'attn2.to_out.0',bound)['x'].reshape_as(h)
                correct,orig,new = [local_attention(x,k,v,spans,branches) for x in (tgt,stock,candidate)]
                require(torch.equal(orig[:,:,branches[0]],new[:,:,branches[0]]) and
                        torch.equal(orig[:,:,branches[0]],correct[:,:,branches[0]]), 'Single-token CFG query sensitivity')
                teacher_out = F.linear(correct,oweight,obias)
                stock_out,fit_out = o(orig),o(new)
                for name,a,b in [('attn_reference',recorded,0),('attn_cpu_gpu_replay',correct,recorded),
                    ('attn_teacher_stock',orig,correct),('attn_teacher_fit',new,correct),('attn_recorded_stock',orig,recorded),
                    ('attn_recorded_fit',new,recorded),('out_stock',stock_out,teacher_out),('out_fit',fit_out,teacher_out),
                    ('post_stock',h+stock_out,h+teacher_out),('post_fit',h+fit_out,h+teacher_out)]:
                    save(name,a,b)
                new_mean = channel_moments(main,tgt.float()-candidate.float(),branches)['e']
                for k2,val in m.items():
                    channels[split+'_'+k2].append(val.numpy())
                channels[split+'_candidate_mean_error'].append(new_mean.numpy())
                layer[split] = dict(parallel_error_share=(m['parallel'].sum()/m['ee'].sum()).item(),
                                stock_mean_bias_mse=m['e'].square().mean().item(), candidate_mean_bias_mse=new_mean.square().mean().item(),
                                stock_centered_error_mse=(m['ee']-m['e'].square()).mean().item(),
                                mean_product_magnitude=(m['x']*m['e']).abs().mean().item(), centered_covariance_magnitude=m['cov_xe'].abs().mean().item())
            diff = scale-q.outer
            channels['outer'].append(q.outer.numpy())
            channels['physical_delta'].append(diff.numpy())
            we = qweight.float()-eff
            weight_row_err = we.square().mean(1)
            static_after_err = (we-diff[:,None]*main_w).square().mean(1)
            channels['weight_stock_mse'].append(weight_row_err.numpy())
            channels['weight_fit_mse'].append(static_after_err.numpy())
            cosine = F.cosine_similarity(slopes[0],slopes[1],dim=0).item()
            layer.update(block=block,changed_channels=int(diff.count_nonzero()),relative_update=describe(diff/q.outer),
                      fit_holdout_slope_cosine=cosine, slope_sign_agreement=float(((slopes[0]*slopes[1])>0).double().mean()),
                      weight_mse_before=weight_row_err.mean().item(),weight_mse_after=static_after_err.mean().item())
            diagnostics.append(layer)
            print(block,'heldout parallel',layer['heldout']['parallel_error_share'],'query, attention MSE ratios',
                  *[(cells['heldout'][n+'_fit'][-1].mean()/cells['heldout'][n+'_stock'][-1].mean()).item()
                    for n in ('query','attn_teacher')],flush=True)
    allcells = {split+'_'+k:[x.numpy() for x in arr] for split,metrics in cells.items() for k,arr in metrics.items()}
    numeric = OUT/'measurements.npz'
    file_arrays(numeric,channels|allcells,check)
    delta_path, overlay_path = OUT/'scale_delta.safetensors', OUT/'gain1_wcscales.safetensors'
    if check:
        require(delta_path.exists() and overlay_path.exists(),'Missing frozen scale direction')
    ds = pack.save_deltas(delta_path,directions)
    packed = pack.materialize(pack.load_deltas(delta_path,ds),1.)
    overlay_sha = pack.save_overlay(overlay_path,packed)
    result = dict(status='measured_cpu_replay', prior_study=SOURCE_SHA, design_sha256=digest(OUT/'design.json'),
              source_files=files, code={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),Path(pack.__file__).resolve())},
              npz_sha256=digest(numeric), delta_sha256=ds, overlay_gain_1_sha256=overlay_sha,
              splits={s:[r['id'] for r in data[2]] for s,data in zip(SPLITS,sets,strict=True)}, timesteps=source['ts'],
              dimensions=dict(query_width=WIDTH,heads=20,blocks=20,steps=20,rows_per_prompt_step=13,cfg_order=['negative','positive'],
                              rows_per_branch=[len(b) for b in branches], archive_cell_axes=['block','prompt','step','CFG']),
              statistics={s:summarize(cells[s]) for s in SPLITS},block_diagnostics=diagnostics)
    payload = json.dumps(result, sort_keys=True,indent=2,allow_nan=False)+'\n'
    path = OUT/'result.json'
    if path.exists() or check:
        require(path.read_text()==payload,'Different frozen numeric experiment')
    else:
        atomic_write_text(path,payload)
    print(digest(path),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        audit(args.check)
