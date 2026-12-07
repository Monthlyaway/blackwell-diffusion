"""Bind the terminal guided-velocity experiment before querying any new decoded images."""
from datetime import datetime, timezone
import os
from pathlib import Path

from sana_repeated_fid_register import ROOT, read, sha
from sana_budget_fid_register import write, require

SOURCE = ROOT/'results/sana/terminal_image_response_v1'
CAPTURE = ROOT/'results/sana/public_velocity_v1'
OUT = ROOT/'results/sana/terminal_velocity_blend_v1'
CACHE = ROOT/'artifacts/calibration/sana_terminal_velocity_blend_v1'
GRID = (0., -.5, .25, .5, 1.)


def register():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU execution required')
    binding = read(CAPTURE/'fit/binding.json')
    render = read(SOURCE/'design.json')
    refs = read(SOURCE/'scoring_inputs.json')
    require(binding['fit'] == render['fit'] and binding['heldout'] == render['heldout']
            and len(binding['fit']) == len(binding['heldout']) == 8 and len(set(binding['fit']+binding['heldout'])) == 16
            and binding['capture_sha256'] == sha(CAPTURE/'capture.json') == 'd6ec08558de7edd7aec77a656d86bb67e485bbe50b029828314800ab3e26d43c'
            and render['captured_native'] == binding['public'] and refs['anchor_n'] == 400 and refs['real_fit_n'] == 2500,
            'Different trajectories, public release or reference panels')
    source_files = [CAPTURE/'capture.json',CAPTURE/'design.json',CAPTURE/'fit/binding.json',SOURCE/'design.json',SOURCE/'render.json',
                    SOURCE/'features.npz',SOURCE/'scoring_design.json',SOURCE/'scoring_inputs.json',SOURCE/'scoring.json',
                    ROOT/refs['anchor_features'],ROOT/refs['real_fit_features'],ROOT/'artifacts/data/calibration.json',Path(__file__)]
    spec = dict(fit=binding['fit'], heldout=binding['heldout'], grid=list(GRID), bounds=[-.5,1.], generation_runs=['native','native_repeat'],
                sources={str(p.relative_to(ROOT)):sha(p) for p in source_files}, capture_receipts=binding['ordered_receipts'],
                native=binding['public'], teacher=binding['teacher'], original_guidance=4.5, cpu_threads=3,
                objective='On the first 8 QDiff prompts and first native draw choose the minimum ordinary Gaussian image FD of 400 fixed MJHQ native image features plus eight decoded QDiff features against 2500 disjoint MJHQ training references. Test exact full precision ties in declared grid order. Absolute and stock-subtracted scores are mixed-prompt anchored image FD. Score the fitted bounded continuous velocity-MSE coefficient separately. It cannot win the image grid unless already present.',
                terminal='Use original CFG 4.5 native velocities and original first 19 scheduler updates to make a shared step-20 state and history. Change the terminal velocity to v20 + a*(v19-v20). Previous velocity was observed at the step-19 state/time. Nominal teacher is always v20_BF16 on the observed native step-20 state. Two native forwards were physically captured at each state; pair native19 with native20 and repeat19 with repeat20, keeping the original prefix in both.',
                local='Fit one scalar minimizing FP64 mean velocity MSE to terminal teacher, pooled over both native draws and first eight prompts. Separately minimize half the squared native draw discrepancy. Record unconstrained optima, clip deployment coefficients to [-0.5,1], report both alongside stock and image FD choice on last eight matched trajectories. No held-out optimization.',
                heldout_evaluation='On the last eight QDiff prompts evaluate stock, frozen FD grid winner and bounded local teacher-MSE coefficient. Compute the anchored image FD independently for each realized pair of velocities. Report both repeat directions, arm minus stock, and first-to-second stability. No changes to prefix or per-prompt coefficients.',
                decoder='Use the CPU BF16 DC-AE channels-last, BF16 scaling and PixArt processor from terminal_image_response_v1. Re-extract clean-Inception 2048D from lossless 1024 RGB PNGs. A stock or repeat source image may be reused only after matching replayed latent and velocity SHA256, PNG SHA256 and re-extracted feature row. Check the resulting anchored control against the archived identical-cohort value.',
                scope='Mechanism diagnostic on 16 previously used QDiff prompts. MJHQ anchors, training references, and the split have been used before. One held-out comparison with a frozen coefficient. Training-reference fit, 400 shared anchor rows, terminal suffix and known stock outcomes preclude an independent MJHQ benchmark or quantization-specific effect. No midpoint damping, intermediate-trajectory changes or added denoiser calls.')
    out = OUT/'design.json'
    if out.exists():
        require(read(out)['design'] == spec, 'Changed terminal blend design')
    else:
        require(not any((OUT/p).exists() for p in ('rows','fit.json','local_fit.json','result.json')), 'Freeze before fitting')
        OUT.mkdir(exist_ok=True,parents=True)
        write(out,dict(utc=datetime.now(timezone.utc).isoformat(),design=spec))
    return spec


if __name__ == '__main__':
    register()
