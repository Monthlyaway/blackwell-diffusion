# Frozen MJHQ5000 results

All configurations were selected without these test scores. Latency is measured separately with one image per call. Memory is Torch peak allocated; raw before/after nvidia-smi snapshots and Torch reserved peaks are retained in the benchmark evidence.

| Model | Method | ImageReward | CLIP | FID ↓ | Single-image seconds | Torch peak allocated GiB | Speedup vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sana | bf16 | 1.09534 | 29.4552 | 15.9328 | 1.1500 | 5.301 | 1.000× |
| sana | svd_iter_r32 | 1.08279 | 29.4784 | 16.0071 | 0.8499 | 3.267 | 1.353× |
| sana | i3_output_mse | 1.07918 | 29.4106 | 15.8872 | 0.8519 | 3.267 | 1.350× |
| sana | naive | 1.08063 | 29.4569 | 16.0294 | 0.8488 | 3.232 | 1.355× |
| flux | bf16 | 0.96298 | 28.7513 | 18.9874 | 1.8597 | 24.699 | 1.000× |
| flux | custom_svd_iter_r32 | 0.96551 | 28.5637 | 18.5167 | 0.7455 | 9.156 | 2.494× |
| flux | official_native_v2 | 0.96073 | 28.6063 | 18.7480 | 0.7466 | 9.156 | 2.491× |
| flux | custom_i3_output_mse | 0.94749 | 28.5529 | 19.0353 | 0.7465 | 9.156 | 2.491× |

SANA naive is smoothed NVFP4 with logical rank 0 (full39 smoothing). It has no mathematical low-rank compensation, but the current native implementation pads an all-zero low-rank branch to physical rank 16. Its measured cost reflects this implementation, not an optimized native rank-0 path.

Paired comparisons include SVD, the model-specific strong control, and BF16. Intervals are unadjusted individual comparisons; statistical claims must identify the baseline. The CSV also includes CLIP, LPIPS and finite PSNR differences; BF16 self-PSNR is infinite and is excluded from difference intervals.

| Model / method | Baseline | Paired ImageReward difference | Unadjusted95% interval |
| --- | --- | ---: | --- |
| sana / bf16 | svd_iter_r32 | +0.01255 | [+0.00578, +0.01929] |
| sana / bf16 | naive | +0.01471 | [+0.00744, +0.02203] |
| sana / svd_iter_r32 | naive | +0.00216 | [-0.00561, +0.01005] |
| sana / svd_iter_r32 | bf16 | -0.01255 | [-0.01929, -0.00578] |
| sana / i3_output_mse | svd_iter_r32 | -0.00361 | [-0.01061, +0.00315] |
| sana / i3_output_mse | naive | -0.00145 | [-0.00972, +0.00690] |
| sana / i3_output_mse | bf16 | -0.01616 | [-0.02342, -0.00883] |
| sana / naive | svd_iter_r32 | -0.00216 | [-0.01005, +0.00561] |
| sana / naive | bf16 | -0.01471 | [-0.02203, -0.00744] |
| flux / bf16 | custom_svd_iter_r32 | -0.00252 | [-0.00975, +0.00486] |
| flux / bf16 | official_native_v2 | +0.00226 | [-0.00479, +0.00925] |
| flux / custom_svd_iter_r32 | official_native_v2 | +0.00478 | [-0.00350, +0.01263] |
| flux / custom_svd_iter_r32 | bf16 | +0.00252 | [-0.00486, +0.00975] |
| flux / official_native_v2 | custom_svd_iter_r32 | -0.00478 | [-0.01263, +0.00350] |
| flux / official_native_v2 | bf16 | -0.00226 | [-0.00925, +0.00479] |
| flux / custom_i3_output_mse | custom_svd_iter_r32 | -0.01802 | [-0.02557, -0.01030] |
| flux / custom_i3_output_mse | official_native_v2 | -0.01324 | [-0.02154, -0.00532] |
| flux / custom_i3_output_mse | bf16 | -0.01550 | [-0.02332, -0.00789] |

Qualitative examples use the first six canonical test prompts, fixed before final scoring. They illustrate individual outcomes and do not determine the aggregate ranking.
- [sana fixed examples](sana/fixed_first6.png)
- [flux fixed examples](flux/fixed_first6.png)

[Combined quality–latency figure](quality_latency_summary.png) · [PDF](quality_latency_summary.pdf). Horizontal ranges show observed min–max over ten single-image timing calls, not confidence intervals.
