"""Compare two native NVFP4 activation code assignments on cached FLUX.1-dev text FF inputs."""
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

import flux_dev_packed_weight_audit as packed
import flux_dev_text_ff_inputs as capture
from blackwell_quant.research import flux_dev
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = ROOT / 'results/reports/stored_scale_transfer_v1/dev.json'
FLOOR = capture.OUT.parent / 'text_ff_smooth_floor_v1'
require, read, word_hash = packed.require, capture.read, capture.tensor_hash


def fingerprints(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def teacher_rows(name, rows, sources):
    base = flux_dev.BASE / 'transformer'
    index_file = base / 'diffusion_pytorch_model.safetensors.index.json'
    index = read(index_file)['weight_map']
    receipts = read(capture.OUT.parent / 'checkpoints_bf16.json')['files']
    tensors = []
    for suffix in ('weight', 'bias'):
        key = name + '.' + suffix
        path = base / index[key]
        receipt = receipts[str(path.relative_to(flux_dev.BASE))]
        require(path.stat().st_size == receipt['bytes'] and path.stat().st_mtime_ns == receipt['mtime_ns'],
                'Teacher shard changed after full-file verification')
        with safe_open(str(path), framework='pt', device='cpu') as file:
            view = file.get_slice(key)
            data = torch.stack([view[i:i+1].squeeze(0) for i in rows.tolist()])
        require(data.dtype == torch.bfloat16, 'Teacher checkpoint is not BF16')
        sources[key] = dict(shard=str(path.relative_to(ROOT)), shard_sha256_from_receipt=receipt['sha256'],
                            selected_word_sha256=word_hash(data))
        tensors.append(data)
    return tensors


def weights(name, rows, old_physical):
    checkpoint = flux_dev.NATIVE_FILE
    receipt = read(checkpoint.with_name('verified.json'))
    require(receipt['verified'] and receipt['sha256'] == flux_dev.NATIVE_SHA256 and
            checkpoint.stat().st_size == receipt['bytes'] and checkpoint.stat().st_mtime_ns == receipt['mtime_ns'],
            'Wrong official dev checkpoint')
    with safe_open(str(checkpoint), framework='pt', device='cpu') as file:
        meta = json.loads(file.metadata()['quantization_config'])
        require(meta == json.loads(receipt['metadata']['quantization_config']) and meta['method'] == 'svdquant' and
                meta['activation'] == dict(dtype='fp4_e2m1_all', scale_dtype='fp8_e4m3_nan', group_size=16) and
                meta['weight'] == dict(dtype='fp4_e2m1_all', scale_dtype=[None, 'fp8_e4m3_nan'], group_size=16),
                'The official model must be E2M1/E4M3 block16 on both matrices')
        index = packed.convert_flux_state_dict({k:k for k in file.keys()})
        prefix = name + '.'
        fields = {'qweight', 'wscales', 'wtscale', 'bias', 'proj_down', 'proj_up', 'smooth_factor', 'smooth_factor_orig'}
        require({k[len(prefix):] for k in index if k.startswith(prefix)} == fields,
                'Unexpected offset, channel outer scale, or fused tensor field')
        state = {field:file.get_tensor(index[prefix+field]) for field in sorted(fields)}
        physical_hash = {k:word_hash(v.reshape(-1)) for k,v in state.items()}
        require(physical_hash == dict(**old_physical['fixed'], smooth_factor=old_physical['variants']['unit']['active_packed_sha256']),
                'Official tensor content differs from previous complete-tensor hash')
        require(state['qweight'].shape == (3072,6144) and state['wscales'].shape == (768,3072)
                and state['wscales'].dtype == torch.float8_e4m3fn and state['wtscale'].dtype == torch.bfloat16
                and state['wtscale'].numel() == 1 and state['wtscale'].item() > 0, 'Incorrect FP4 physical geometry')
        codes, micros = packed.packed_rows(state['qweight'], state['wscales'], rows)
        residual = torch.tensor(packed.E2M1, dtype=torch.float32)[codes.long()].reshape(*micros.shape,16)
        residual = (residual * micros.float()[:,:,None]).flatten(1)
        scalar = float(state['wtscale'])
        smooth = packed.packed_vector(state['smooth_factor'])
        require(torch.equal(state['smooth_factor'], state['smooth_factor_orig']) and (smooth > 0).all(),
                'Unresolved upstream smoothing')
        bias = packed.packed_vector(state['bias'])[rows]
        down = packed.PACK.unpack_lowrank_weight(state['proj_down'], down=True).contiguous()
        full_up = packed.PACK.unpack_lowrank_weight(state['proj_up'], down=False).contiguous()
        require(tuple(down.shape) == (32, 12288) and tuple(full_up.shape) == (3072,32)
                and down.dtype == full_up.dtype == torch.bfloat16
                and torch.equal(packed.PACK.pack_lowrank_weight(down,down=True),state['proj_down'])
                and torch.equal(packed.PACK.pack_lowrank_weight(full_up,down=False),state['proj_up']),
                'Incorrect deployed LoRA words or orientation')
        up = full_up[rows].contiguous()
    teacher_source = {}
    teacher, teacher_bias = teacher_rows(name, rows, teacher_source)
    require(torch.equal(bias,teacher_bias), 'Official biases differ from matched teacher')
    proof = dict(native_checkpoint_sha256_from_receipt=receipt['sha256'], revision=receipt['revision'],
                 weight_and_activation_dtypes=meta, physical_fields_sha256=physical_hash,
                 scalar_weight_outer=scalar, packed_tensor_prefix=index[prefix+'qweight'].removesuffix('.qweight'),
                 sampled_teacher=teacher_source, full_shape=[3072,12288], rank=32,
                 active_smooth_range=[float(smooth.min()), float(smooth.max())], activation_shift=0,
                 selected_output_rows=rows.tolist())
    return (teacher, residual, scalar, bias, down, up, smooth), proof


def captures():
    doc = read(capture.OUT / 'capture.json')
    protocol = read(capture.OUT / 'capture_protocol.json')
    require(doc['layers'] == capture.LAYERS and doc['tokens_per_layer'] == 2048 and
            protocol['rows'] == [r['id'] for r in doc['rows']] and
            protocol['source'] == digest(Path(capture.__file__)), 'Different input capture')
    data = []
    for i,r in enumerate(doc['rows']):
        path = capture.OUT / f'input_{i}.pt'
        require(r == read(path.with_suffix('.json')) and r['sha256'] == digest(path) and
                r['capture_protocol'] == digest(capture.OUT / 'capture_protocol.json'), 'Changed prompt receipt')
        tensor = torch.load(path,map_location='cpu',weights_only=True)
        require(set(tensor) == set(capture.LAYERS) and all(v.shape == (512,12288) and v.dtype == torch.bfloat16 and
                word_hash(v) == r['activation'][k] for k,v in tensor.items()), 'Different post-GELU activation words')
        data.append(tensor)
    return doc['rows'],data


def audit_baseline(inputs, params, prior):
    """Cross-check the earlier FP64 pre-bias linear audit with newly decoded checkpoint rows."""
    from blackwell_quant.quantizer import nvfp4, round_e2m1
    teacher, residual, scalar, _, down, up, smooth = params
    w = residual.double() * scalar
    teacher_sse = baseline_sse = 0.
    saturated_groups = decoded_changes = 0
    outside_sse = [0., 0.]
    inside_sse = [0., 0.]
    for x in inputs.split(32):
        xf = x.double()
        activation = ((x + 0.) / smooth).float()
        ref = xf @ teacher.double().T
        lowrank = (xf @ down.double().T).bfloat16().double() @ up.double().T
        banks = [nvfp4(activation, outer='unit', round_scale_first=rounded,
                       return_metadata=True) for rounded in (False, True)]
        pred = banks[0].values.double() @ w.T + lowrank
        teacher_sse += float(ref.square().sum())
        baseline_sse += float((ref-pred).square().sum())
        groups = activation.reshape(len(x), -1, 16)
        saturated = groups.abs().amax(-1) > 448 * 6
        saturated_groups += int(saturated.sum())
        pre_round_scale = (groups.abs().amax(-1, keepdim=True)*(1./6.)).clamp_max(448.)
        inv = torch.where(pre_round_scale > 0, pre_round_scale.reciprocal(), 0.)
        primary = round_e2m1(groups*inv) * banks[0].block_scale.float()
        recoded = banks[1].codes*banks[1].block_scale.float()
        decoded_changes += int((primary != recoded).sum())
        for i, decoded in enumerate((primary, recoded)):
            # At scale zero the representable value is exactly zero.
            err = (decoded.double()-groups.double()).square().sum(-1)
            outside_sse[i] += float(err[saturated].sum())
            inside_sse[i] += float(err[~saturated].sum())
    for a,b in [(teacher_sse, prior['teacher_sse']), (baseline_sse, prior['qdq_sse'])]:
        require(np.isclose(a,b,rtol=1e-9,atol=1e-7),'Independent archived weight/activation baseline disagrees')
    return dict(archived_prebias_model_stock_sse=prior['qdq_sse'], replay_prebias_model_stock_sse=baseline_sse,
                replay_prebias_teacher_sse=teacher_sse, clipped_groups=saturated_groups, changed_decoded_values=decoded_changes,
                activation_sse_clipped_groups=outside_sse, activation_sse_other_groups=inside_sse)


def main():
    import os
    import stored_scale_transfer_schnell as scalar
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run this replay in a CPU-only process')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rows, inputs = captures()
    floor_protocol = read(FLOOR / 'protocol.json')
    floor_data = read(FLOOR / 'results.json')
    require(floor_data['protocol_sha256'] == digest(FLOOR / 'protocol.json') and
            all(digest(ROOT/k) == h for k,h in floor_protocol['kernel']['checked_files'].items()) and
            all(digest(ROOT/k) == h for k,h in floor_protocol['inputs'].items()),
            'Previous numerical and dispatch evidence changed')
    samples = packed.OUT / 'sampled_rows.npz'
    old = read(packed.OUT / 'measurements.json')
    earlier = read(capture.OUT / 'errors.json')
    require(digest(samples) == old['sampled_rows_sha256'] and len(set(r['id'] for r in rows)) == 4
            and [r['id'] for r in rows] == floor_protocol['prompts']
            and floor_protocol['fit_positions'] == [0,1] and floor_protocol['diagnostic_positions'] == [2,3],
            'Changed four-prompt fit/held split or output row sample')
    splits = {'train': [0,1], 'heldout': [2,3]}
    layers, raw = {}, {}
    with np.load(samples,allow_pickle=False) as sample:
        for name in capture.LAYERS:
            g = next(i for i,v in enumerate(old['groups']) if v['name'] == name)
            indices = torch.from_numpy(sample['row'][sample['group']==g])
            require(len(indices) == 64 and indices.tolist() == earlier['results'][name]['sampled_rows'],
                    'Output coordinates differ from the physical audit')
            params, proof = weights(name, indices, floor_data['results'][name]['physical'])
            weight, residual, alpha, bias, down, up, smooth = params
            physical = smooth, residual, alpha, down, up
            groups, details = [], []
            for i,r in enumerate(rows):
                x = inputs[i][name]
                check = audit_baseline(x, params, earlier['results'][name]['per_prompt'][i])
                chunks = [scalar.sums(a + 0.,weight,bias,physical) for a in x.split(32)]
                summary = scalar.pool(chunks)
                counts = summary['counts']
                require(counts['elements'] == 512*12288 and counts['outputs'] == 512*64 and
                        counts['scale_bytes_changed'] == 0 and counts['clipped_groups'] == check['clipped_groups']
                        and counts['changed_decoded_elements'] == check['changed_decoded_values'],
                        'Incomplete group or output coverage')
                for idx,arm in enumerate(('stock','recoded')):
                    total = check['activation_sse_clipped_groups'][idx] + check['activation_sse_other_groups'][idx]
                    require(np.isclose(total/counts['elements'], summary['mse']['activation'][arm],rtol=1e-10),
                            'Independent full activation norm mismatch')
                details.append(dict(id=r['id'],seed=r['seed'],bf16_input_sha256=r['activation'][name],
                                    encoded_words_sha256_per_32_tokens=[v['encoded_words_sha256'] for v in chunks],
                                    numerical_cross_checks=check, measured=summary))
                groups.append(chunks)
            raw[name] = groups
            layers[name] = dict(provenance=proof,prompts=details)
    summaries = {}
    for split,positions in splits.items():
        summaries[split] = {}
        for label in ['all', *capture.LAYERS]:
            cells = [c for n in capture.LAYERS if label=='all' or n==label for i in positions for c in raw[n][i]]
            summaries[split][label] = scalar.pool(cells)
    parent = capture.OUT.parent
    kernel = ROOT / 'vendor/nunchaku/src/kernels/zgemm'
    paths = [Path(__file__), Path(scalar.__file__), Path(packed.__file__), Path(capture.__file__), ROOT/'src/blackwell_quant/quantizer.py',
             capture.OUT/'capture.json', capture.OUT/'capture_protocol.json',capture.OUT/'errors.json', samples,packed.OUT/'measurements.json',
             FLOOR/'protocol.json',FLOOR/'results.json', parent/'checkpoints_bf16.json',
             flux_dev.NATIVE_FILE.with_name('verified.json'),flux_dev.BASE/'transformer/diffusion_pytorch_model.safetensors.index.json',
             kernel/'gemm_w4a4.cuh',kernel/'gemm_w4a4_launch_impl.cuh',kernel/'gemm_base.cuh',kernel/'lora.cuh']
    result = dict(model='FLUX.1-dev', checkpoint='nunchaku-tech/nunchaku-flux.1-dev, released SVDQuant FP4 rank32',
                  scope='BF16 teacher GELU text-FF outputs in dual blocks 0 and 1, first step of a 50-step dev trajectory. '
                        'Four MJHQ search prompts, first two calibration and last two disjoint diagnostics. All 512 text positions; '
                        'all 12,288 input channels and 64 fixed output coordinates per projection. This intervention acts inside the '
                        'preceding fused FF epilogue which emits packed FP4 and E4M3 for the second projection.',
                  method='Both weight and activation metadata confirm E2M1 / E4M3, group size 16. Signed BF16 post-GELU inputs '
                         'receive zero unsigned shift and are divided by the active BF16 smooth vector for the main path; the '
                         'deployed rank32 down branch uses unsmoothed input. Fixed scalar outer, unit channel epilogue scale, '
                         'BF16 projection bias equals teacher bias. '
                         'Stock code assignment multiplies by the FP32 RN reciprocal of capped maxabs/6; recode uses exact midpoints '
                         'at the same E4M3 byte. BF16 addition of zero shift canonicalizes input signed zero before smoothing. A zero stored scale yields canonical recoded zero. Changed signed-nibble '
                         'fraction is over all elements in nonzero input groups. Reductions share the scalar-outer Schnell '
                         'CPU replay: FP32 residual product then scalar then BF16, BF16 bias, add BF16-rounded low-rank hidden times '
                         'BF16 up with FP32 accumulation, BF16 output. Same-input target uses BF16 dense linear including bias; '
                         'projected error is pre-epilogue F.linear(decoded-smoothed, residual) * alpha.',
                  split_prompt_positions=splits, input_receipts=rows, layers=layers, summaries=summaries,
                  numerical_checks='Each native tensor hashed and matched independently archived content. Full model shard hashes '
                       'are quoted from verified receipts with current size and mtime checked. Teacher row slice hashes recomputed. '
                       'All eight layer/prompt cases independently reproduce the prior FP64 pre-bias linear audit under its division-based stock sensitivity and the '
                       'full activation SSE partition. Vendor source and prior CPU meta-dispatch proofs bind signed, zero-shift fused encoding.',
                  limitations='Fixed inputs from a BF16 prefix. CPU RN reciprocal/matmul approximate the stock GPU approximate reciprocal at ties and '
                              'the GPU accumulator order. The official fused GELU input encoder would require its own kernel patch '
                              'to deploy this change. No quantitative conclusion for other blocks, steps, quantized feedback or image FID.',
                  software=dict(torch=str(torch.__version__),threads=torch.get_num_threads()),
                  files_sha256=fingerprints(paths))
    save(OUT,result,immutable=True)
    for split,val in summaries.items():
        print(split,val['all'],flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
