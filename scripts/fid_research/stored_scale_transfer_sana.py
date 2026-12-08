"""Replay the stored-E4M3 activation encoding rule on real SANA cross-attention rows."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

from atomic_metadata import atomic_write_text
from blackwell_quant.quantizer import round_e2m1
import sana_public_bias_response as release
from sana_masked_attention_replay import branch_rows


ROOT = release.ROOT
OUT = ROOT / 'results/reports/stored_scale_transfer_v1/sana.json'
WIDTH = release.WIDTH
BLOCKS = (0, 9, 19)
CASES = {'query': ('attn2.to_q', 'cross_attn.q_linear'),
         'attention_output': ('attn2.to_out.0', 'cross_attn.out_proj')}
STEPS = (0, 6, 13, 19)
POSITIONS = (2, 5, 8, 11)
MIDPOINTS = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
MAGNITUDES = (0., .5, 1., 1.5, 2., 3., 4., 6.)
RECEIPT = release.OUT/'result.json'
RECEIPT_SHA = '614d59cdc7528f80365f840048c18c596d133ac8d6b061829dc26e5a3283aa33'
require = release.require


def sha_words(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def code_indices(x, scale):
    # A product of an E4M3 scale and an E2M1 midpoint is exactly representable in FP32.
    absolute = x.abs()
    indices = torch.zeros_like(x, dtype=torch.uint8)
    for i, midpoint in enumerate(MIDPOINTS):
        cut = midpoint * scale
        indices += absolute.ge(cut) if i % 2 else absolute.gt(cut)
    return indices + 8 * x.signbit().to(torch.uint8)


def encode(x, smooth):
    raw = x.float()
    # quantize(x, false), zero shift, native BF16 smoothing before group maxima.
    z = (torch.where(raw == 0, 0., raw) / smooth).bfloat16().float().reshape(-1, WIDTH // 16, 16)
    maxima = z.abs().amax(-1, keepdim=True)
    raw_scale = (maxima * (1. / 6.)).clamp_max(448.)
    old_scale = raw_scale.to(torch.float8_e4m3fn)
    inv = torch.where(raw_scale > 0, raw_scale.reciprocal(), 0.)
    old_code = code_indices(z * inv, 1.)
    # Recompute the physical scale independently in FP64. BF16 maxima and this
    # group scale have the same E4M3 tie direction under both routes.
    new_scale = (maxima.double() / 6.).clamp_max(448.).float().to(torch.float8_e4m3fn)
    scale_mismatches = int((old_scale.view(torch.uint8) != new_scale.view(torch.uint8)).sum())
    require(scale_mismatches == 0, 'Recode changed stored E4M3 bytes')
    new_code = torch.where(new_scale.float() == 0., 0, code_indices(z, new_scale.float()))
    def values(codes, scale):
        lookup = z.new_tensor(MAGNITUDES)
        mag = lookup[(codes & 7).long()]
        return torch.where((codes & 8) != 0, -mag, mag) * scale.float()
    old = values(old_code, old_scale)
    new = values(new_code, new_scale)
    require(torch.equal(old, round_e2m1(z * inv) * old_scale.float()), 'Stock public replay diverged')
    require(((new-z).abs() <= (old-z).abs()).all(), 'Non-nearest recoded value')
    for v in (old, new):
        require(torch.equal(v.bfloat16().float(), v), 'Inexact BF16 dequantization')
    # Bound the stock normalization approximation relative to exact rational nearest.
    exact_stock = code_indices(z.double()*6., maxima.double().clamp_max(2688.))
    ties = torch.zeros_like(z, dtype=torch.bool)
    for cutoff in MIDPOINTS:
        ties |= z.double().abs()*6. == maxima.double().clamp_max(2688.) * cutoff
    valid = maxima > 0.
    require((((old_code != exact_stock) & valid) <= ties).all(), 'Stock differs off a midpoint')
    counts = dict(activation_elements=z.numel(), scale_groups=old_scale.numel(), scale_byte_changes=scale_mismatches,
                  zero_input_groups=int((maxima==0.).sum()), underflow_groups=int(((maxima>0.) & (new_scale.float()==0.)).sum()),
                  saturated_scale_groups=int((maxima > 2688.).sum()), changed_codes=int((old_code!=new_code).sum()),
                  stock_exact_nearest_ties=int((ties & valid).sum()), stock_codes_differing_from_exact_stock=int(((old_code!=exact_stock)&valid).sum()))
    hashes = {k:sha_words(v) for k,v in [('input',x),('smoothed_bf16',z.bfloat16()),('stock_codes_u8',old_code),
              ('recoded_codes_u8',new_code),('stock_scales',old_scale),('recoded_scales',new_scale)]}
    return z.reshape_as(raw), old.reshape_as(raw), new.reshape_as(raw), counts, hashes


def replay(x, proj, weight, bias):
    smoothed, old, new, counts, hashes = encode(x, proj.smooth)
    rank = F.linear(x, proj.down).float()
    teacher = F.linear(x, weight, bias)
    stock_main, stock_rank, shape = proj.terms(x)
    require(torch.equal(rank, stock_rank) and shape == x.shape, 'Stock rank differs')
    sums = {}
    for code, decoded in [('stock', old), ('recoded', new)]:
        error = decoded - smoothed
        # Propagate through the physical E2M1 x E4M3 residual and the BF16
        # wcscales. This diagnostic is linear, independent of bias and rank.
        projected = F.linear(error, proj.main_weight.float()) * proj.outer
        main = F.linear(decoded.bfloat16(), proj.main_weight).float()
        if code == 'stock':
            require(torch.equal(main, stock_main), 'Stock public main mismatch')
        pred = proj.output((main, rank, shape))
        if code == 'stock':
            require(torch.equal(pred, proj.output((stock_main, stock_rank, shape))), 'Stock output mismatch')
        hashes[code+'_bf16_output'] = sha_words(pred)
        for measure, tensor in [('activation',error),('projected',projected),('output',pred.float()-teacher.float())]:
            sums[measure+'_'+code] = tensor.double().square().reshape(8,-1).sum(-1).tolist()
    hashes['bf16_target'] = sha_words(teacher)
    counts['output_elements'] = teacher.numel()
    return dict(counts=counts, sha256=hashes, prompt_sse=sums)


def aggregate(cells):
    counts = {k:sum(c['counts'][k] for c in cells) for k in cells[0]['counts']}
    metrics = {}
    for measure in ('activation','projected','output'):
        old, new = (torch.tensor([c['prompt_sse'][measure+'_'+suffix] for c in cells], dtype=torch.float64).sum(0)
                    for suffix in ('stock','recoded'))
        den = counts['activation_elements' if measure=='activation' else 'output_elements']
        metrics[measure] = dict(stock_mse=float(old.sum()/den), recoded_mse=float(new.sum()/den),
                                mse_ratio=float(new.sum()/old.sum()), improved_prompts=int((new<old).sum()),
                                measured_prompts=8)
    return dict(counts=counts, changed_code_fraction=counts['changed_codes']/counts['activation_elements'], errors=metrics)


def measure():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only replay requires hidden CUDA devices')
    require(release.digest(RECEIPT)==RECEIPT_SHA, 'Different public reference implementation receipt')
    baseline = json.loads(RECEIPT.read_text())
    gate, prior = release.read_gate_module()
    public_path = release.MODELDIR / 'transformer_blocks.safetensors'
    previous = baseline['source_sha256']
    files = {relative(RECEIPT):RECEIPT_SHA}
    for path in (Path(release.__file__), release.BASE/'weights.json', Path(gate.__file__), release.BASE/'bias_gate_audit.json',
                 Path(round_e2m1.__code__.co_filename), Path(release.packed_rows.__code__.co_filename),
                 ROOT/'vendor/nunchaku/src/SanaModel.cpp', ROOT/'vendor/nunchaku/src/Linear.cpp',
                 ROOT/'vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh', ROOT/'vendor/nunchaku/src/kernels/zgemm/lora.cuh'):
        digest = release.digest(path)
        key = relative(path)
        require(previous[key]==digest, 'Changed prior source '+key)
        files[key]=digest
    files[relative(Path(__file__))]=release.digest(Path(__file__))
    files[relative(Path(branch_rows.__code__.co_filename))]=release.digest(Path(branch_rows.__code__.co_filename))
    archive = json.loads((release.BASE/'weights.json').read_text())
    # Prior receipts authenticate the full shards; this experiment fingerprints only the actual tensor payloads read.
    require(previous[relative(public_path)] == archive['files'][public_path.name]['sha256'] and
            previous[relative(release.LOCAL_MODEL)] == archive['local_reference']['weights_sha256'], 'Checkpoint receipt mismatch')
    sets = {}
    spatial_rows, branches = branch_rows()
    require([sum(i in b.tolist() for i in POSITIONS) for b in branches]==[2,2], 'Unequal CFG')
    splits = {}
    for split, dirname, offset in [('train','activations',0),('heldout','heldout_activations',8)]:
        checked = {}
        folder, meta, rows = gate.capture_inputs(dirname, offset, checked)
        require(all(previous[k]==v for k,v in checked.items()), 'Changed source inputs')
        files.update(checked)
        sets[split] = (folder,meta)
        splits[split] = [r['id'] for r in rows]
    ids = splits['train'] + splits['heldout']
    require(len(set(ids)) == 16 and ids == prior['captures']['prompt_ids'] == baseline['prompt_ids'], 'Different calibration IDs')
    measures = {split:{} for split in splits}
    tensor_sources = {}
    with safe_open(public_path,framework='pt',device='cpu') as public, safe_open(release.LOCAL_MODEL,framework='pt',device='cpu') as teacher:
        for block in BLOCKS:
            for kind, (dense_layer, packed_layer) in CASES.items():
                name = f'transformer_blocks.{block}.{dense_layer}'
                packed_name = f'transformer_blocks.{block}.{packed_layer}'
                proj = release.PackedProjection(public, packed_name)
                w, b = [teacher.get_tensor(name+'.'+k) for k in ('weight','bias')]
                require(w.dtype==b.dtype==proj.down.dtype==torch.bfloat16 and proj.down.shape==(32,WIDTH) and
                        torch.equal(b,proj.bias), 'Wrong teacher or low-rank words')
                raw_params = {k:public.get_tensor(packed_name+'.'+k) for k in
                              ('qweight','wscales','wcscales','smooth','bias','lora_down','lora_up')}
                require(all(t.dtype==torch.bfloat16 for k,t in raw_params.items() if k not in ('qweight','wscales')),
                        'Unexpected precision in release')
                tensor_sources[packed_name] = dict(packed_words={k:sha_words(v) for k,v in raw_params.items()},
                    teacher_name=name, dense_bf16_words={k:sha_words(v) for k,v in [('weight',w),('bias',b)]},
                    wcscale_range=[float(proj.outer.min()),float(proj.outer.max())],
                    smooth_range=[float(proj.smooth.min()),float(proj.smooth.max())])
                for split,(folder,meta) in sets.items():
                    path = folder / (name+'.pt')
                    key = relative(path)
                    files[key] = release.digest(path)
                    require(files[key] == previous[key], 'Changed archived activation source '+name)
                    data = torch.load(path,mmap=True,map_location='cpu',weights_only=True)
                    info = data['token_info']
                    require(data['metadata']==meta['metadata'] and info['shapes']==[(2,1024,WIDTH)] and
                            info['steps']==20 and info['calls']==160 and info['sampling']=='uniform rows per full denoising call' and
                            data['x'].shape==(2080,WIDTH) and data['x'].dtype==torch.bfloat16 and
                            torch.equal(w,data['weight']) and torch.equal(b,data['bias']), 'Teacher or captured input mismatch')
                    x = data['x'].reshape(8,20,13,WIDTH)[:,STEPS][:,:,POSITIONS].reshape(-1,WIDTH).contiguous()
                    measures[split][name] = replay(x,proj,w,b)
    summaries = {}
    for split,group in measures.items():
        summaries[split] = {'pooled':aggregate(list(group.values()))}
        for kind, (suffix, _) in CASES.items():
            summaries[split][kind]=aggregate([v for k,v in group.items() if k.endswith('.'+suffix)])
    return dict(model='SANA-1.6B',status='measured_cpu_replay', checkpoint=dict(repo=archive['repo'],revision=archive['revision'],
                file=relative(public_path),prior_full_file_sha256=previous[relative(public_path)]),
                target=archive['local_reference'],scope=dict(blocks=BLOCKS, families=CASES, width=WIDTH, physical_width=2304,rank=32,
                denoising_steps_zero_based=STEPS,capture_rows_of_13=POSITIONS, flattened_cfg_positions=spatial_rows[list(POSITIONS)].tolist(),
                trajectory_inputs='BF16 1024px teacher calibration runs, 20 calls, four fixed sampled calls with two rows for each CFG branch.',
                deployment='Public SANA cross-attention Q and attention-output GEMM_W4A4 with signed E2M1/UE4M3 group16, '
                'BF16 smooth divisors, scalar weight multiplier 1, positive per-output BF16 wcscales, BF16 bias/down/up. '
                'Q and output call forward(x), no fused nonlinearity, unsigned shift, or input offset. Full logical input and output dimensions.'),
                measured=dict(activation='Dynamic group16 amax/6 clamped to 448, rounded to stored E4M3 in both arms. '
                'Stock uses FP32 reciprocal of unrounded scale; recode uses exact midpoint comparisons under stored scale, ties to even. '
                'Counts reflect distinct signed nibbles. Padding is excluded.',
                projected='Float32 linear projection of decoded-minus-smoothed activation through physical residual weights and wcscales.',
                output='Same-input dense BF16 F.linear target. BF16 main projection, shared BF16-rounded rank-down, BF16 scale/bias '
                'fused rounding, float32 rank-up addition and final BF16 rounding. Control equals the prior public stock emulator word-for-word on these rows.',
                limitations='CPU arithmetic models the native boundaries. GPU approximate reciprocal/division, MMA accumulation and rank-down atomic '
                'ordering can differ. This is a local same-input comparison on BF16 trajectories using a third-party NVFP4 release. Image quality, '
                'closed-loop states and runtime were not measured.'),splits=splits,source_sha256=files, tensors=tensor_sources,
                per_site=measures,summaries=summaries)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        report=measure()
    content=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.check or OUT.exists():
        require(OUT.read_text()==content,'Frozen SANA measurement differs')
    else:
        OUT.parent.mkdir(exist_ok=True,parents=True)
        atomic_write_text(OUT,content)
    for split,s in report['summaries'].items():
        print(split,{g:(v['changed_code_fraction'],{k:m['mse_ratio'] for k,m in v['errors'].items()})
                     for g,v in s.items()})
