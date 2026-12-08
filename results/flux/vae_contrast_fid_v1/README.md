# FID selection of physical FLUX.1-schnell VAE decoder weights

Two independent native custom rank-32 runs produced reproducible excess within-image RGB standard deviations relative to the BF16 teacher. The aggregate shift also aligned with the matched real images. This study uses that observation to specify two physical convolution candidates in advance, then compares their decoded image FIDs against stock. The training direction is documented in [the paired photometry report](../photometric_repeat_v1/README.md).

For each channel, let q, t and r denote the average within-image SD on the native unit, BF16 and matched real banks, and m the average native code value in [0,1]. Both native realizations receive equal weight. For d = q − t the coefficient s = 1 − αd/q defines new BF16 kernel rows and biases in the existing decoder output convolution. Compute W′ = BF16(sW), b′ = BF16(sb + (1 − s)(2m − 1)) from the original BF16 parameters in FP64. The ordinary VAE, image processor and native denoising pipeline then execute their existing operations. The last decoder convolution emits unbounded RGB, with standard display-code normalization, clamping and rounding occurring afterwards.

| Physical endpoint | α | RGB kernel row multipliers |
| --- | ---: | --- |
| Stock | 0 | 1 / 1 / 1 |
| Teacher contrast | 1 | .97897731 / .98150530 / .97541401 |
| Real contrast projected onto d | 5.51186161 | .88412584 / .89805978 / .86448544 |

Each nonstock file changes all 3,456 kernel entries and three biases. The registered decoder center is [−.07027516, −.09863048, −.15281932]. The three compact safetensors contain the actual output convolution keys and can be installed in the original matching VAE. Each uses the same module layout, strides and precision at inference. The projected real endpoint uses (q−r)·d/(d·d); this projection fixes its amplitude before fit FIDs are known.

## Evaluation

1. Generate 128 fresh ordinary trajectories with the original custom SVD32 Nunchaku checkpoint and unit feed-forward gain. Capture each 16 × 128 × 128 BF16 input to the full VAE decoder. Re-decode from those same values and strides, require exact equality to the ordinary stock RGB, then physically install and independently decode each of the other two endpoints. Keep source image hashes, exact RGB replay evidence, latent and session per row.
2. Select by actual empirical Gaussian image FID against 2,500 independent real MJHQ JPEGs, using their original CPU Clean-FID Inception extractor with three threads and batch eight. Report the secondary matched-reference FID128 separately. Ties favor stock, then smaller absolute α. A stock selection closes the experiment.
3. On a nonstock selection, render four independent ordinary arms on the disjoint historical 256 prompts, covering both stock and selected in each of BF16 and native custom NVFP4. Each arm reruns the entire four-step denoising pipeline per prompt. Every alternate prompt reverses the order of the two physical weight settings. For the 256 matched references report all four FIDs, selected minus stock per precision, and the difference between those changes. Eight common matched deletion groups supply approximate t95 sensitivity ranges. The BF16 comparison measures how much of any effect also occurs at full transformer precision.
4. Time each precision and physical setting from cached conditioning through PIL at batch one on the RTX 5090. Each timing arm receives one fresh model with the static physical convolution installed before three warmups and ten synchronized measurements. Encoder execution, model loading, PNG encoding and feature scoring are outside the clock.

## Reproduction

Start in the repository root with the registered local checkpoint, source banks and conditioning caches. CPU operations should run with CUDA hidden. GPU operations use the single exclusive RTX 5090.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
py=.venv/bin/python
dir=scripts/fid_research
out=results/flux/vae_contrast_fid_v1
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast.py" register
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/verify_flux_vae_contrast_cpu.py"
env CUDA_VISIBLE_DEVICES='' "$py" -m unittest test_flux_vae_contrast_score test_flux_vae_contrast_runtime
"$py" "$dir/flux_vae_contrast_runtime.py" fit
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast.py" feature-fit
env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast_score.py" select
if [ ! -f "$out/completion.json" ]; then
  "$py" "$dir/flux_vae_contrast_runtime.py" holdout-native
  "$py" "$dir/flux_vae_contrast_runtime.py" holdout-bf16
  env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast.py" feature-holdout
  env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast_score.py" holdout
  "$py" "$dir/flux_vae_contrast_runtime.py" clock-native
  "$py" "$dir/flux_vae_contrast_runtime.py" clock-bf16
  env CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_vae_contrast_runtime.py" finish
fi
```

The CPU preflight loaded the actual BF16 VAE and independently checked a seeded synthetic 8 × 8 latent, ordinary postprocessing, endpoint readback and exact restoration of stock. At registration, no training trajectories, FIDs, or latency measurements had been collected for these endpoints. Fit and confirmation results are written to `selection.json`, `holdout_fid.json`, and `completion.json` as their corresponding stages finish.
