"""Fit a rank-one correction to SANA's final packed FF up matrix on historical teacher GLU inputs."""
from pathlib import Path
import hashlib

import torch
from safetensors import safe_open

from blackwell_quant.artifacts import load_state
from blackwell_quant.quantizer import round_e2m1
from download_sana_public_nvfp4 import MODELDIR, ROOT, digest, verify
from flux_dev_packed_weight_audit import PACK, check_tile, packed_vector
from pixart_poll_winner import store_result
from pixart_terminal_scale import unpack_weight, unpack_scales
from sana_public_channel_scale_pack import save_exact
from sana_public_velocity_fit import round_bf16
from verify_flux_prompt_gain import read, require
from verify_sana_public_nvfp4 import LOCAL_MODEL

OUT = ROOT/'results/sana/ff_up_fid_v1'
CAL = ROOT/'artifacts/calibration/sana'
BLOCKS = MODELDIR/'transformer_blocks.safetensors'
PREFIX = 'transformer_blocks.19.ff.point_conv'
KEY = PREFIX+'.lora_up'
TEACHER = 'transformer_blocks.19.ff.conv_point'
WEIGHTS = ROOT/'results/sana/public_nvfp4_baseline_v1/weights.json'
N, PAD, K, RANK = 2240, 2304, 5632, 32


def unpack_up(packed):
    require(packed.device.type == 'cpu' and packed.dtype == torch.bfloat16 and packed.shape == (PAD, RANK),
            'Expected a CPU packed BF16 final SANA FF up weight')
    logical = PACK.unpack_lowrank_weight(packed, down=False).contiguous()
    require(torch.equal(PACK.pack_lowrank_weight(logical, down=False).view(torch.int16), packed.view(torch.int16)),
            'Public low-rank UP layout did not round-trip')
    return logical


def pack_up(original, delta):
    require(delta.device.type == 'cpu' and delta.shape == (N, RANK) and delta.isfinite().all(), 'Wrong active UP delta')
    raw = unpack_up(original)
    changed = raw.clone()
    changed[:N] = round_bf16(raw[:N].double()+delta.double())
    packed = PACK.pack_lowrank_weight(changed, down=False).contiguous()
    require(torch.equal(unpack_up(packed).view(torch.int16), changed.view(torch.int16)), 'Updated UP packing mismatch')
    return packed


def line_weights(stock, candidate, gain):
    """Materialize the signed line between the released weight and its rounded BF16 endpoint."""
    require(-1 <= gain <= 1, 'Requested gain outside the bounded segment')
    change = unpack_up(candidate)[:N].double()-unpack_up(stock)[:N].double()
    return {KEY: pack_up(stock, float(gain)*change)}


def rank_one_update(z, error):
    """Minimize ||E - Z delta^T||_F over rank-one delta for fixed rank activations Z."""
    require(z.ndim == error.ndim == 2 and len(z) == len(error) and z.isfinite().all() and error.isfinite().all(),
            'Incompatible fit rows')
    z = z.double()
    # The GEMM surrogate uses FP32 throughout. Solve the 32-dimensional normal equations in double precision.
    gram = z.T@z
    s, v = torch.linalg.eigh(gram)
    keep = s > torch.finfo(s.dtype).eps * max(z.shape)*s[-1]
    require(keep.any(), 'No input signal in the public low-rank branch')
    transform = v[:, keep]/s[keep].sqrt()
    orth = z@transform
    projected = error.double().T@orth
    u, sigma, vh = torch.linalg.svd(projected, full_matrices=False)
    delta = sigma[0]*u[:, :1]@(transform@vh[0, :, None]).T
    return delta, dict(gram_spectrum=s.tolist(), projected_singular=sigma.tolist(), rank=int(keep.sum()),
                       projection_energy=float(sigma.square().sum()), rank1_energy=float(sigma[0].square()))


def activation_fp4(x, smooth):
    require(x.shape[-1] % 16 == 0 and smooth.shape == x.shape[-1:] and (smooth > 0).all(), 'Bad activation groups')
    value = (x.float()/smooth.float()).bfloat16().float().reshape(len(x), -1, 16)
    scale = (value.abs().amax(-1, keepdim=True)*(1./6.)).clamp(max=448.)
    inv = torch.where(scale == 0, 0., scale.reciprocal())
    quantized = round_e2m1(value*inv)*scale.to(torch.float8_e4m3fn).float()
    return quantized.flatten(1)


def rms(a):
    return float(a.double().square().mean().sqrt())


def words(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def layers():
    verify(BLOCKS)
    audited = read(WEIGHTS)
    require(digest(LOCAL_MODEL) == audited['local_reference']['weights_sha256'], 'Wrong certified BF16 teacher')
    with safe_open(LOCAL_MODEL, framework='pt', device='cpu') as src:
        teacher = src.get_tensor(TEACHER+'.weight')[:, :, 0, 0].contiguous()
    with safe_open(BLOCKS, framework='pt', device='cpu') as src:
        sub = {k.removeprefix(PREFIX+'.'): src.get_tensor(k) for k in src.keys() if k.startswith(PREFIX+'.')}
    require(set(sub) == {'qweight','wscales','wcscales','smooth','bias','lora_up','lora_down'} and
            teacher.dtype == torch.bfloat16 and teacher.shape == (N, K) and teacher[:, 5600:].count_nonzero() == 0,
            'Wrong public state layout or BF16 teacher')
    check_tile(sub['qweight'], sub['wscales'], 19)
    q = unpack_weight(sub['qweight'])[:N].reshape(N, -1, 16)
    micro = unpack_scales(sub['wscales'])[:N].float()
    main = (q*micro[:, :, None]).reshape(N, K)
    outer = packed_vector(sub['wcscales'])[:N].float()
    smooth = packed_vector(sub['smooth']).float()
    down = PACK.unpack_lowrank_weight(sub['lora_down'], down=True).contiguous()
    require(torch.equal(PACK.pack_lowrank_weight(down, down=True).view(torch.int16), sub['lora_down'].view(torch.int16))
            and down.shape == (RANK, K) and down[:, 5600:].count_nonzero() == 0 and main[:, 5600:].count_nonzero() == 0
            and sub['bias'].count_nonzero() == 0 and (outer > 0).all() and (smooth > 0).all(),
            'Unexpected DOWN, padding, channel scale or bias')
    up = unpack_up(sub['lora_up'])[:N].float()
    return teacher, sub, main, outer, smooth, down.float(), up


def cache(split, teacher):
    path = CAL/split/(TEACHER+'.pt')
    record = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    info, meta = record['token_info'], record['metadata']
    offset = 0 if split == 'activations' else 8
    require(meta['model'] == 'sana' and meta['offset'] == offset and meta['limit'] == 8 and meta['resolution'] == 1024
            and meta['manifest'] == 'artifacts/data/calibration.json' and info['calls'] == 160 and info['steps'] == 20
            and info['shapes'] == [(2,1024,K)] and torch.equal(teacher, record['weight']) and record['bias'] is None,
            'Unexpected historical BF16 calibration source')
    x = record['x']
    require(x.dtype == torch.bfloat16 and x.shape == (2080, K) and x.isfinite().all()
            and x[:, 5600:].count_nonzero() == 0, 'Unexpected post-GLU input tensor')
    return x


def replay(x, w, main, outer, smooth, down, up):
    rank = (x.float()@down.T).bfloat16().float()
    xq = activation_fp4(x, smooth)
    residual = ((xq@main.T).bfloat16()*outer.bfloat16()).float()
    low = rank@up.T
    teacher = (x.float()@w.float().T).bfloat16().float()
    pre = residual+low
    bflow = pre.bfloat16().float()
    info = dict(n_tokens=len(x), input_rms=rms(x), input_abs_max=float(x.abs().max()), teacher_output_rms=rms(teacher),
                lowrank_rms=rms(low), main_rms=rms(residual), stock_output_mse=rms(teacher-bflow)**2,
                stock_output_rms=rms(bflow), fp4_input_relative_l2=rms(xq*smooth-x)/rms(x),
                output_rounding_rms=rms(pre-bflow), rank_rms=rms(rank))
    return rank, teacher, pre, info


def compare(x, data, delta):
    rank, teacher, pre, info = data
    adjustment = rank@delta.float().T
    old = pre.bfloat16().float()-teacher
    new = (pre+adjustment).bfloat16().float()-teacher
    # 8 prompts, 20 steps, 13 uniform CFG/spatial rows in each denoiser call.
    need = (8,20,13,N)
    old_steps = old.reshape(need).double().square().mean((0,2,3))
    new_steps = new.reshape(need).double().square().mean((0,2,3))
    return dict(info, candidate_output_mse=rms(new)**2, candidate_output_mse_ratio=rms(new)**2/rms(old)**2,
                predicted_change_rms=rms(adjustment), stock_mse_by_denoise_step=old_steps.tolist(),
                candidate_mse_by_denoise_step=new_steps.tolist(), input_rms_by_step=x.reshape(8,20,13,K).float().square().mean((0,2,3)).sqrt().tolist())


def svd32_comparison(w, effective_main, down, up):
    saved = load_state(CAL/'svd_iter_r32'/(TEACHER+'.pt'))
    require(saved['method'] == 'svd_iter_r32' and saved['permutation'] is None and saved['model'] == 'sana'
            and saved['layer'] == TEACHER, 'Not the historical SVD32 pointwise baseline')
    d = saved['down']/saved['smooth']
    u = saved['up']
    local_main = saved['residual']/saved['smooth']
    active = w.float()
    pub_residual = active-up@down
    custom_residual = active-u@d
    cu = torch.linalg.qr(d.T, mode='reduced')[0]
    pu = torch.linalg.qr(down.T, mode='reduced')[0]
    cosines = torch.linalg.svdvals(cu.T@pu)
    return dict(public_weight_rmse=rms(pub_residual-effective_main), public_residual_rms=rms(pub_residual),
                custom_weight_rmse=rms(custom_residual-local_main), custom_residual_rms=rms(custom_residual),
                public_effective_lowrank_rms=rms(up@down), custom_effective_lowrank_rms=rms(u@d),
                down_subspace_principal_cosines=cosines.tolist(),
                scope='Weight-domain comparison. Historical custom source stores rank/residual in smoothed coordinates; '
                      'both branches divided by its input smoother. Public rank DOWN acts before smoothing.')


def build():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    w, sub, main, outer, smooth, down, up = layers()
    train = cache('activations', w)
    tr = replay(train, w, main, outer, smooth, down, up)
    delta, metrics = rank_one_update(tr[0], tr[1]-tr[2])
    packed = pack_up(sub['lora_up'], delta)
    rounded = unpack_up(packed)[:N].double()-up.double()
    require(rounded.any() and torch.equal(unpack_up(packed)[N:], unpack_up(sub['lora_up'])[N:]),
            'A candidate must change active BF16 words and preserve output padding')
    OUT.mkdir(parents=True, exist_ok=True)
    signatures = {}
    for name, matrix in [('stock', sub['lora_up']), ('candidate', packed)]:
        signatures[name] = save_exact(OUT/(name+'_up.safetensors'), {KEY: matrix})
    local = compare(train, tr, rounded)
    alternate = cache('heldout_activations', w)
    hold = compare(alternate, replay(alternate, w, main, outer, smooth, down, up), rounded)
    effective = main*outer[:,None]/smooth
    source = [BLOCKS, LOCAL_MODEL, WEIGHTS, Path(__file__), ROOT/'artifacts/data/calibration.json',
              *(CAL/s/(TEACHER+'.pt') for s in ['activations','heldout_activations','svd_iter_r32']),
              ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py',
              ROOT/'vendor/nunchaku/src/SanaModel.cpp', ROOT/'vendor/nunchaku/src/Linear.cpp',
              *(ROOT/'vendor/nunchaku/src/kernels/zgemm'/n for n in ['lora.cuh','gemm_base.cuh','gemm_w4a4.cuh','gemm_w4a4_launch_impl.cuh']),
              ROOT/'src/blackwell_quant/runtime.py', ROOT/'src/blackwell_quant/quantizer.py', ROOT/'src/blackwell_quant/artifacts.py',
              Path(round_bf16.__code__.co_filename), Path(packed_vector.__code__.co_filename), Path(unpack_weight.__code__.co_filename)]
    out = dict(key=KEY, overlays=signatures, sources={str(p.resolve().relative_to(ROOT)): digest(p) for p in source},
               parameter_words={k:words(v) for k,v in sub.items()}, physical_shapes={k:list(v.shape) for k,v in sub.items()},
               active_inputs=5600, logical_inputs=K, output_rows=N, padded_outputs=PAD, physical_rank=RANK,
               changed_active_words=int(rounded.ne(0).sum()), input_smooth_range=[float(smooth.min()),float(smooth.max())],
               channel_scale_range=[float(outer.min()),float(outer.max())], public_teacher_weight_rms=rms(w),
               effective_weight_mse_after=rms(w.float()-effective-(up+rounded.float())@down)**2,
               comparison=svd32_comparison(w,effective,down,up), fit=local, heldout=hold, normal_equations=metrics,
               continuous_correction_rms=rms(tr[0].double()@delta.T), rounded_up_frobenius=float(rounded.norm()),
               design='On the historical first eight BF16 calibration prompts use all 20 timesteps and 13 regularly '
                      'sampled post-GLU tokens per call. Receiver is the exact packed public rank32 DOWN and input smoother. '
                      'Minimize teacher BF16 output error with one rank-one change to physical UP in the column space '
                      'of the observed rank activations. The unique full least-squares amplitude is the trust scale. '
                      'The rounded +1 endpoint defines the scale for bounded, signed image-FID optimization. '
                      'Calibration prompts 8–15 are reserved for a local output-error check.',
               limitations='Analytic CPU local replay uses teacher post-GLU rows, BF16 casts, unclipped unrounded-scale '
                           'reciprocal except for native scale cap, independent FP32 GEMMs and FP64 reduced regression. '
                           'Both the local teacher and native C++ FF pointwise projection are bias free. '
                           'Native FP4 accumulation, SiLU/GLU differences, atomic ordering, earlier-block quantization and '
                           'trajectory feedback can change the hardware realization. Only ordinary generated-image FID selects a deployment.')
    store_result(OUT/'geometry.json', out)
    print({k:out[k] for k in ('overlays','changed_active_words','continuous_correction_rms')},
          {k:out[k]['candidate_output_mse_ratio'] for k in ('fit','heldout')},flush=True)


if __name__ == '__main__':
    build()
