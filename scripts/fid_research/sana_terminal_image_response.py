"""Replay one SANA solver step and map measured flow errors into decoded image features."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import inspect
from pathlib import Path

from diffusers import AutoencoderDC, DPMSolverMultistepScheduler
from diffusers.image_processor import PixArtImageProcessor
import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.runtime import model_path
from single_image_io import atomic_save_png
import sana_cfg_distribution as cfg

fit = cfg.ls
require, read, freeze, digest = fit.require, fit.read, fit.freeze, fit.digest
ROOT = fit.ROOT
OUT = fit.cap.OUT.parent / 'terminal_image_response_v1'
CACHE = fit.cap.CACHE.parent / 'terminal_image_response_v1'
ARMS = ('stock', 'repeat', 'teacher', 'cfg_fd')
SCHEDULER = model_path('sana') / 'scheduler'
VAE = model_path('sana') / 'vae'


def prepare():
    rows, _, binding = fit.sources()
    require(binding == read(fit.OUT / 'binding.json') and binding['capture_sha256'] == cfg.CAPTURE,
            'Native capture identity differs from the registered velocity study')
    settings = read(cfg.OUT / 'fit.json')
    require(settings['design'] == cfg.DESIGN and settings['fit'] == binding['fit'] and
            len(settings['schedules']['fd_step']) == 20, 'Unexpected guidance fit')
    components = [AutoencoderDC, DPMSolverMultistepScheduler, PixArtImageProcessor, ImageEvaluator,
                  fit.cap.stock.pipeline_class('sana'), fit.load_row]
    files = [Path(__file__), VAE / 'config.json', VAE / 'diffusion_pytorch_model.bf16.safetensors',
             SCHEDULER / 'scheduler_config.json', DEFAULT_ASSETS / 'inception-2015-12-05.pt',
             cfg.OUT / 'fit.json', fit.OUT / 'binding.json', *[Path(inspect.getfile(c)) for c in components]]
    plan = dict(arms=list(ARMS), fit=binding['fit'], heldout=binding['heldout'], ordered_captures=binding['ordered_receipts'],
        captured_native=binding['public'], captured_teacher=binding['teacher'], original_cfg=cfg.BASE,
        last_fd_cfg=settings['schedules']['fd_step'][-1], software={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
        torch=torch.__version__, cpu=torch.backends.cpu.get_cpu_capability(), threads=3,
        common_prefix='Draw the original FP32 Gaussian with its CPU generator; advance the production 20-step '
          'DPM solver with the archived original guided flows for calls 1–19. At every input test the BF16 '
          'trajectory against its recorded GPU native input, with at most 1 percent unequal words and relative RMS <= 0.0003.',
        suffix='Use each of the four authentic final guided flows on copies of this same state and solver history. '
          'Stock and repeat are two native calls on the same input. Teacher changes only the last denoiser call. '
          'CFG-FD uses the first native raw branches with the frozen step-20 velocity-FD guidance. '
          'Validate each latent against the final flow-prediction update x - sigma * v.',
        decoder='Cast final latent to BF16 then divide by the production DC-AE scale in BF16. '
          'Run the unchanged BF16 DC-AE weights on CPU in channels-last format and the production PixArt processor '
          'on its full 1024px output. Different host convolution and arithmetic from the GPU images.',
        feature='CPU clean InceptionV3 2048D, batch one, common lossless 8-bit RGB conversion for every suffix.',
        analysis='First eight prompts participated in CFG fitting; report last eight separately and all sixteen '
          'descriptively. Compare stock-to-teacher vs repeat-to-stock flow, latent, pixel and Inception displacement, '
          'and teacher-distance changes under frozen terminal CFG. Estimate empirical FD change when appending the '
          'same QDiff rows to 400 independent archived MJHQ public-release features versus the 2500 MJHQ training '
          'reference features. Keep all arms, no choice on these mixed-corpus diagnostics or the final5000.')
    freeze(OUT / 'design.json', plan)
    return rows, binding, plan


def guided(raw, coefficient):
    require(raw.shape[0] == 2 and raw.dtype == torch.bfloat16, 'Expected paired real BF16 CFG outputs')
    u, c = raw.float().unbind(0)
    return u + coefficient * (c - u)


def replay(data, seed, coefficient, scheduler):
    scheduler.set_timesteps(20, device='cpu')
    ts = scheduler.timesteps
    require(torch.equal(data['timestep'][:,0].long(), ts) and
            torch.equal(data['timestep'][:,0], data['timestep'][:,1]), 'Wrong timestep conditioning')
    shape = (1, *data['latent'].shape[1:])
    sample = torch.randn(shape, dtype=torch.float32, generator=torch.Generator(device='cpu').manual_seed(seed))
    prefix = []
    for i, step in enumerate(ts):
        observed = data['latent'][i]
        rounded = sample[0].bfloat16()
        unequal = float((rounded != observed).float().mean())
        error = float((rounded.float() - observed.float()).norm() / observed.float().norm())
        require(unequal <= .01 and error <= .0003, f'CPU solver diverged from captured native input at step {i+1}: {unequal}, {error}')
        prefix.append(dict(unequal_fraction=unequal, relative_l2=error))
        if i < len(ts) - 1:
            v = guided(data['native'][i], cfg.BASE).unsqueeze(0)
            sample = scheduler.step(v, step, sample, return_dict=False)[0]
    last = dict(stock=guided(data['native'][-1], cfg.BASE), repeat=guided(data['native_repeat'][-1], cfg.BASE),
                teacher=guided(data['teacher'][-1], cfg.BASE), cfg_fd=guided(data['native'][-1], coefficient))
    latents = {}
    sigma = float(scheduler.sigmas[-2])
    require(scheduler.sigmas[-1] == 0 and sigma > 0 and scheduler.step_index == 19, 'Different terminal solver rule')
    for arm, v in last.items():
        latents[arm] = deepcopy(scheduler).step(v.unsqueeze(0), ts[-1], sample, return_dict=False)[0][0]
        torch.testing.assert_close(latents[arm], sample[0] - sigma * v, atol=2e-6, rtol=1e-6)
    return last, latents, dict(steps=prefix, terminal_sigma=sigma)


def tensor_sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def render_row(row, data, design, decoder, processor):
    flows, latents, audit = replay(data, row['seed'], design['last_fd_cfg'],
                                  DPMSolverMultistepScheduler.from_pretrained(SCHEDULER, local_files_only=True))
    run = digest(OUT / 'design.json')
    folder = CACHE / row['filename']
    folder.mkdir(parents=True, exist_ok=True)
    receipt = OUT / 'rows' / (row['filename'] + '.json')
    ident = dict(run=run, id=row['id'], seed=row['seed'], prefix=audit, flow={a:tensor_sha(flows[a]) for a in ARMS},
                 latent={a:tensor_sha(latents[a]) for a in ARMS})
    paths = {a:folder/(a+'.png') for a in ARMS}
    saved = read(receipt) if receipt.exists() else None
    if saved:
        require(all(saved[k] == v for k,v in ident.items()) and
                all(digest(p) == saved['png_sha256'][a] for a,p in paths.items()), 'Counterfactual replay receipt changed')
    else:
        require(decoder is not None, 'Missing row in verify')
        for a,p in paths.items():
            z = (latents[a].unsqueeze(0).bfloat16() / decoder.config.scaling_factor).to(memory_format=torch.channels_last)
            rgb = decoder.decode(z, return_dict=False)[0]
            require(rgb.shape == (1,3,1024,1024) and rgb.dtype == torch.bfloat16 and rgb.isfinite().all(),
                    'Invalid terminal decoder output')
            image = processor.postprocess(rgb, output_type='pil')[0]
            require(image.mode == 'RGB' and image.size == (1024,1024), 'Unexpected pixel output')
            atomic_save_png(image,p)
        freeze(receipt,dict(**ident,png_sha256={a:digest(p) for a,p in paths.items()}))
    return paths, flows, latents, receipt


def measure(stage):
    rows, binding, design = prepare()
    if stage == 'prepare':
        return
    decoder = None
    processor = PixArtImageProcessor(vae_scale_factor=32)
    evaluator = ImageEvaluator(device='cpu', batch_size=1)
    arrays = {'ids':[r['id'] for r in rows]}
    receipts = []
    for i,row in enumerate(rows):
        if stage == 'render' and decoder is None and not (OUT/'rows'/(row['filename']+'.json')).exists():
            decoder = AutoencoderDC.from_pretrained(VAE, variant='bf16', torch_dtype=torch.bfloat16, local_files_only=True)
            decoder.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        data = fit.load_row(row, binding)
        paths, flows, latents, receipt = render_row(row, data, design, decoder, processor)
        receipts.append(digest(receipt))
        pixels = {}
        for arm, path in paths.items():
            with Image.open(path) as img:
                pixels[arm] = np.asarray(img.convert('RGB')).astype(np.float32) / 255.
        for arm in ARMS:
            arrays.setdefault(arm,[]).append(evaluator.fid_features([paths[arm]])[0])
            arrays.setdefault('rgb_mse_'+arm,[]).append(float(np.square(pixels[arm]-pixels['teacher']).mean(dtype=np.float64)))
            arrays.setdefault('flow_'+arm,[]).append(flows[arm].numpy())
            arrays.setdefault('latent_'+arm,[]).append(latents[arm].numpy())
        print('Terminal CPU replay',i+1,'/',len(rows),flush=True)
    path = OUT / 'features.npz'
    arrays = {k:np.stack(v) for k,v in arrays.items()}
    require(all(arrays[a].shape == (16,2048) for a in ARMS) and
            all(np.isfinite(v).all() for k,v in arrays.items() if k != 'ids'), 'Invalid image feature bank')
    if path.exists():
        with np.load(path,allow_pickle=False) as src:
            require(set(src.files) == set(arrays) and all(np.array_equal(src[k],v) for k,v in arrays.items()),
                    'Re-extracted features, flow or final state changed')
    else:
        require(stage=='render','Missing feature matrix')
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**arrays)
        tmp.replace(path)
    freeze(OUT/'render.json',dict(design_sha256=digest(OUT/'design.json'),features_sha256=digest(path),
          row_sha256=receipts,n=len(rows),arms=list(ARMS),device='cpu',decoder='BF16 DC-AE'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','render','verify'))
    args=p.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.replay.lock').open('a') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        measure(args.stage)
