# PixArt scale-search pair on the original 32-image screen

“Raw” and “quant” identify the activation used to score scale proposals. Both deployments use native NVFP4 weights and activations. The raw objective uses X·Wq versus X·W, while the quant objective uses Xq·Wq versus X·W, with the smoothed residual target and identical single-pass candidate multipliers. Both acceptance gates score proposals using Xq and retain a layer only if it improves both held-out-view MSEs.

## Generated image features

| Checkpoint | Real FID32 | Mean term | Covariance term | FID32 to BF16 | FID32 to SVD32 |
|---|---:|---:|---:|---:|---:|
| svd_iter_r32 | 237.9678 | 12.0897 | 225.8781 | 98.8846 | 0.0000 |
| i3_mixed_selected | 242.8761 | 10.8705 | 232.0055 | 118.3145 | 83.0006 |
| i3_reference_mixed_selected | 232.5438 | 11.7348 | 220.8089 | 101.2579 | 84.1782 |
| bf16 | 236.9952 | 11.2805 | 225.7146 | 0.0000 | 98.8846 |

The raw-minus-quant FID32 gap is -10.3323, comprising +0.8643 in squared mean distance and -11.1966 in covariance distance. Deleting each matched generated/real ID in turn gives 32 FID31 gaps ranging from -11.8869 to -8.8071 (median -10.6203); 32/32 favor raw. These overlapping deletions describe influence on the original screen. Raw was identified post hoc among 42 candidates, so this comparison needs independent confirmation.

## Held-out layer proxies and deployed weights

All 840 checkpoint layers were individually authenticated against three archived whole-state fingerprints. Both journals match their 280 serialized layer decisions, common baseline hashes and held-out scores. The two refinements use identical mixed training indices, 512-row held-out indices and all-call held-out indices per layer. Their low-rank factors and smoothing tensors equal the baseline byte values. Of 280 layers, both gates accepted 224, only raw accepted 19, only quant accepted 2, and both fell back on 35. The two validation views share the same held-out prompt source and were used to select whether to fall back.

| View | Pooled SVD32 MSE | Raw MSE | Quant MSE | Raw better / tied / quant better (layers) |
|---|---:|---:|---:|---|
| calibration | 0.01345167 | 0.01049017 | 0.01015674 | 19 / 35 / 226 |
| heldout | 0.01203394 | 0.0108306 | 0.01095116 | 176 / 35 / 69 |
| heldout_allcall_selection | 0.01477613 | 0.0119828 | 0.0119837 | 149 / 35 / 96 |

Pooled MSE weights each saved scalar output equally using the row count times output width. The JSON also records equal-layer means, proposal and deployed MSEs, and per-layer decisions.

CPU repacking and decoding all three checkpoints found 10,055,141/37,158,912 (27.06%) different raw-versus-quant E4M3 microscales and 105,432,639/594,542,592 (17.73%) different E2M1 values, including 1 on unchanged microscale positions. Their tensor scale differs at 17 layers. Signed zeros compare equal.

| Layer family (28 each) | Both / raw only / quant only / neither accepted | Changed scales | Changed E2M1 | Held-out MSE, raw / quant | All-call MSE, raw / quant |
|---|---:|---:|---:|---:|---:|
| attn1.to_k | 20 / 4 / 0 / 4 | 22.42% | 14.74% | 0.005437 / 0.0055002 | 0.0053931 / 0.0054998 |
| attn1.to_out.0 | 28 / 0 / 0 / 0 | 27.67% | 18.59% | 0.028843 / 0.029282 | 0.027634 / 0.027501 |
| attn1.to_q | 21 / 4 / 0 / 3 | 23.31% | 15.38% | 0.0057329 / 0.0058035 | 0.0056731 / 0.005793 |
| attn1.to_v | 21 / 4 / 0 / 3 | 23.20% | 15.31% | 0.0060228 / 0.0060946 | 0.0059648 / 0.0060983 |
| attn2.to_k | 28 / 0 / 0 / 0 | 42.29% | 28.07% | 0.00048278 / 0.00046949 | 0.0004953 / 0.00048702 |
| attn2.to_out.0 | 3 / 1 / 2 / 22 | 9.87% | 6.21% | 6.4416e-06 / 6.434e-06 | 7.7328e-06 / 7.7194e-06 |
| attn2.to_q | 26 / 2 / 0 / 0 | 25.88% | 17.34% | 0.074472 / 0.07535 | 0.08876 / 0.088856 |
| attn2.to_v | 28 / 0 / 0 / 0 | 42.28% | 28.13% | 0.00035458 / 0.00034449 | 0.00036359 / 0.00035716 |
| ff.net.0.proj | 21 / 4 / 0 / 3 | 23.31% | 15.34% | 0.0020838 / 0.0021034 | 0.0021849 / 0.0022403 |
| ff.net.2 | 28 / 0 / 0 / 0 | 30.70% | 19.65% | 0.011112 / 0.0111 | 0.012745 / 0.012226 |

## Independent masked-text projection replay

CPU replay used the same registered 60 prompts for every method and all 56 text K/V layers. The panel contributes 60 unconditional and 3,462 valid conditional token occurrences. Each prompt, branch and layer gets equal weight. The unconditional branch repeats the empty caption. All methods use identical BF16 caption projections, original BF16 teacher matrices and biases. The replay reads back the actual CPU-repacked E2M1 weights, E4M3 microscales, FP32 outer scale and rounded low-rank factors, then models activation quantization and BF16 epilogue with FP32 matrix products. CUDA reduction order, reciprocal and fused accumulation can differ. No new GPU forward or trajectory was run.

| Scope | Branch | SVD32 MSE | Raw MSE | Quant MSE | Layers favor raw |
|---|---|---:|---:|---:|---:|
| k | negative | 2.03352e-06 | 2.01226e-06 | 2.01475e-06 | 14/28 |
| k | positive | 0.000825268 | 0.000939543 | 0.00104224 | 28/28 |
| v | negative | 7.85806e-07 | 7.80641e-07 | 7.76781e-07 | 4/28 |
| v | positive | 0.000579448 | 0.000662975 | 0.000737834 | 28/28 |
| all | negative | 1.40966e-06 | 1.39645e-06 | 1.39577e-06 | 18/56 |
| all | positive | 0.000702358 | 0.000801259 | 0.000890036 | 56/56 |

On the positive-caption branch, raw reduces MSE by 9.97% relative to quant. All 56 K/V layers and 60/60 prompts favor raw. The archived K and V family validation means instead favor quant on both views. Relative to SVD32, raw raises positive-token K/V MSE by 14.08%, while its screen FID changes by -5.4240. Local MSE therefore orders the three checkpoints differently from image FID. The replay and archived views differ in caption population, masking, weighting and arithmetic, so this comparison cannot isolate the effect of masking alone.

Across all layers the pooled selection-view MSEs favor raw on sampled rows and raw on all-call rows. The equal-branch masked K/V replay favors raw. The image FID32 favors raw. These comparisons describe one selected historical pair. They cannot identify which changed projection or denoising step caused the observed image-feature difference.

Reproduce from the repository root.

```sh
env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/pixart_archive_scale_pair.py
```
