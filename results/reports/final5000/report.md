# Frozen MJHQ5000 results

All configurations were selected without these test scores. Latency is measured separately with one image per call. Memory is Torch peak allocated; raw before/after nvidia-smi snapshots and Torch reserved peaks are retained in the benchmark evidence.

| Model | Method | ImageReward | CLIP | FID ↓ | Single-image seconds | Torch peak allocated GiB | Speedup vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sana | bf16 | 1.09534 | 29.4552 | 15.9328 | 1.1500 | 5.301 | 1.000× |
| sana | svd_iter_r32 | 1.08279 | 29.4784 | 16.0071 | 0.8499 | 3.267 | 1.353× |
| sana | i3_output_mse | 1.07918 | 29.4106 | 15.8872 | 0.8519 | 3.267 | 1.350× |
| sana | naive | 1.08063 | 29.4569 | 16.0294 | 0.8488 | 3.232 | 1.355× |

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

Qualitative examples use the first six canonical test prompts, fixed before final scoring. They illustrate individual outcomes and do not determine the aggregate ranking.
- [sana fixed examples](sana/fixed_first6.png)

[Combined quality–latency figure](quality_latency_summary.png) · [PDF](quality_latency_summary.pdf). Horizontal ranges show observed min–max over ten single-image timing calls, not confidence intervals.
