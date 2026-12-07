"""Image-side endpoint of full-trajectory FID optimization on PixArt-Σ, at 1024 px.

The forward loss uses ordinary GPU clean Inception PNG features and all 2,500
registered real training features. Image backward uses the existing RGB-rounding
STE, differentiable antialiased resize, CPU Inception VJP and BF16 decoder.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from audit_next_round_data import lexical
from pixart_bias_search import score_precision
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_large_real_fit import REAL, real_bank
from pixart_last_step_fit import read
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
from pixart_terminal_packed import decode
from search_fid_features import digest, fid_terms


def training_reference(rows):
    """Load the frozen independent real [2500,2048] matrix; check separation from row IDs and text."""
    plan = read(REAL/'protocol.json')
    manifest = REAL/'manifest.json'
    real_rows = read(manifest)
    if (len(real_rows) != 2500 or digest(manifest) != plan['manifest_sha256']
            or len(plan['category_counts']) != 10 or set(plan['category_counts'].values()) != {250}):
        raise ValueError('Independent real training manifest differs from its frozen design')
    if ({r['id'] for r in rows} & {r['id'] for r in real_rows}
            or {lexical(r['prompt']) for r in rows} & {lexical(r['prompt']) for r in real_rows}):
        raise ValueError('A generated prompt overlaps the independent real training reference')
    result = real_bank(real_rows)
    if result.shape != (2500,2048) or result.dtype != np.float32:
        raise ValueError('Expected the complete frozen real Inception reference')
    return result


def generated_features(gpu_evaluator, png_paths):
    """Extract ordinary batch-eight GPU features from the cached PNGs, preserving supplied row order."""
    files = [Path(p) for p in png_paths]
    if (not files or len(set(files)) != len(files) or torch.device(gpu_evaluator.device).type != 'cuda'
            or gpu_evaluator.batch_size != 8):
        raise ValueError('Expected distinct generated PNG paths and the registered CUDA batch-eight scorer')
    ref_policy = read(REAL/'protocol.json')['scoring']
    if digest(gpu_evaluator.assets/'inception-2015-12-05.pt') != ref_policy['weights_sha256']:
        raise ValueError('Generated and real banks require the same Inception weights')
    for path in files:
        with Image.open(path) as im:
            if (im.format, im.mode, im.size) != ('PNG', 'RGB', (1024,1024)):
                raise ValueError(f'Expected an ordinary 1024-pixel PixArt RGB PNG at {path}')
    with score_precision():
        matrix = gpu_evaluator.fid_features(files)
    if matrix.shape != (len(files),2048) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError('Invalid generated features')
    return matrix


def objective(generated, reference):
    """Return ordinary empirical FID and its [N,2048] cotangent in float64; each row includes its FID weight."""
    generated, reference = np.asarray(generated), np.asarray(reference)
    if reference.shape != (2500,2048) or generated.ndim != 2 or generated.shape[1] != 2048:
        raise ValueError('Expected 2048-dimensional generated features and all 2500 real rows')
    score, gradient = fid_cotangent(generated, reference)
    if abs(score-fid_terms(generated, reference)['fid']) > 1.e-7:
        raise ArithmeticError('Differentiable FID disagrees with ordinary empirical FID')
    return score, gradient


def check_batch_feature(single, batch):
    """Bound CUDA singleton vs batch-eight forward differences before using the CPU singleton VJP."""
    single, batch = np.asarray(single), np.asarray(batch)
    if (single.shape != (1,2048) or batch.shape != (2048,)
            or single.dtype != np.float32 or batch.dtype != np.float32):
        raise ValueError('Expected a CUDA singleton feature and one FP32 batch-eight feature')
    diff = single[0].astype(np.float64) - batch
    relative = float(np.linalg.norm(diff) / max(np.linalg.norm(batch.astype(np.float64)), 1e-12))
    maximum = float(np.abs(diff).max())
    if not (relative <= 3e-4 and maximum <= 2e-3):
        raise ValueError(f'Cached and singleton PNG features differ, relative L2 {relative} and max abs {maximum}')
    return dict(singleton_vs_batch8_relative_l2=relative, singleton_vs_batch8_max_abs=maximum)


def latent_cotangent(pipe, gpu_evaluator, cpu_evaluator, final_latent, png_path, expected_feature, cotangent):
    """Return (FP32 CPU [1,4,128,128] dFID/d latent, audit) for one cached ordinary native image.

    The input is the final scheduler sample before VAE scaling. Freeze the VAE
    and enable its gradient checkpointing on the pipeline once before looping.
    Decode uses the caller's generation precision. FID extraction disables TF32.
    """
    if (torch.device(gpu_evaluator.device).type != 'cuda' or gpu_evaluator.batch_size != 8
            or torch.device(cpu_evaluator.device).type != 'cpu' or cpu_evaluator.batch_size != 1
            or cpu_evaluator.assets.resolve() != gpu_evaluator.assets.resolve()):
        raise ValueError('Expected CUDA batch-eight and CPU singleton scorers sharing weights')
    if (pipe.vae.dtype != torch.bfloat16 or pipe.vae.training
            or any(p.requires_grad for p in pipe.vae.parameters())
            or final_latent.shape != (1,4,128,128) or final_latent.dtype not in (torch.bfloat16,torch.float32)
            or not torch.isfinite(final_latent).all()):
        raise ValueError('Expected a frozen BF16 PixArt decoder and a finite final latent at 1024 px')
    path = Path(png_path)
    with Image.open(path) as image:
        if (image.mode, image.size, image.format) != ('RGB',(1024,1024),'PNG'):
            raise ValueError('Cached ordinary deployment image must be a 1024-pixel RGB PNG')
        rgb = np.array(image)
    weights = torch.as_tensor(cotangent, dtype=torch.float32, device='cpu')
    if weights.shape != (2048,) or not torch.isfinite(weights).all():
        raise ValueError('Expected one finite full-panel FID feature cotangent')
    # Disable outer inference-mode guards used for ordinary trajectory sampling.
    with torch.inference_mode(False), torch.enable_grad():
        leaf = final_latent.detach().to(pipe.vae.device, dtype=torch.float32, copy=True).requires_grad_()
        decoded = decode(pipe, leaf)
        if decoded.dtype != torch.bfloat16 or not np.array_equal(decoded_rgb_uint8(decoded)[0], rgb):
            raise ValueError('Final latent VAE replay differs from the cached ordinary PNG')
        with score_precision():
            singleton = gpu_evaluator.fid_features([path])
            audit = check_batch_feature(singleton, expected_feature)
            if torch.count_nonzero(weights):
                grad_pixels, agreement = cpu_features_and_vjp(decoded.detach().cpu(), cpu_evaluator,
                                                             weights.reshape(1,-1), torch.from_numpy(singleton))
            else:
                audit.update(exact_rgb=True, feature_cotangent_norm=0., latent_cotangent_norm=0.)
                return torch.zeros_like(leaf, device='cpu'), audit
        grad, = torch.autograd.grad(decoded, leaf, grad_outputs=grad_pixels.to(decoded))
        grad = grad.detach().float().cpu()
    if not torch.isfinite(grad).all():
        raise ValueError('Nonfinite VAE latent cotangent')
    audit.update(agreement, exact_rgb=True, feature_cotangent_norm=float(weights.norm()),
                 latent_cotangent_norm=float(grad.norm()))
    return grad, audit
