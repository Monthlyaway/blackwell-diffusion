# Does expected-FID routing choose the right prompts for the high gain?

Compare the frozen FLUX.1-schnell expected-image-FID policy on 2,000 held-out MJHQ prompts with 127 assignments having the identical number of high-gain decisions in each of the ten categories. This comparison isolates the placement of those decisions within category. It reuses the 1024-pixel, four-step, custom rank-32 NVFP4 endpoints at attention gain 1 and feed-forward UP gain 1 or 1.0625. Each route chooses one previously rendered, ordinary PNG for each prompt. All 128 assignments share the same 2,000 prompt/seed pairs and the same 2,000 real MJHQ JPEGs. The fitted policy, deployment threshold, evaluation population and two physical configurations were previously frozen. The protocol here is registered before the first 2,000-image endpoint score.

Apply NumPy PCG64 with seed 202612082000. On each draw visit category labels in sorted order, form the original manifest indices for that category, and take a fresh permutation of those indices. Reassign the corresponding Boolean route entries, retaining the original prompt, seed and reference positions. Preserve all 127 draws, including repeats. For the observed assignment and every draw compute the ordinary sample-covariance FID of the selected clean Inception features against the complete reference bank. Verify the observed and first permuted FIDs with an independent direct factor SVD and verify the selected PNG hash against the original 2,000-image policy confirmation.

The primary contrast is observed FID minus the permutation mean. Report every permuted FID, linear 5th, 50th and 95th percentiles, the sample standard deviation divided by the square root of 127 for Monte Carlo error of the mean, and the lower-tail rank (1 + lower + tied) / 128, with absolute tie tolerance 1e−9. A negative contrast means lower FID for the learned assignment than the average category-count-matched assignment. The rank describes these realized endpoint banks and the frozen assignment. Native sampling noise, alternative prompts, population-level significance and deployment latency require separate evidence. This comparison has no training update or promotion rule.

Run from the repository root with the donor CPU environment. The evaluation command requires both sealed endpoint comparisons and the frozen policy's 2,000-image confirmation.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python scripts/fid_research/flux_route_placement2000.py register
.venv/bin/python scripts/fid_research/flux_route_placement2000.py evaluate
```
