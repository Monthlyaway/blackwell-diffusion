# PixArt-Σ terminal FF scale and E2M1 code updates

Joint rounding reduced local error relative to the historical fixed-code scale move at each budget. Across the eight held-out activation prompts, every joint update still had higher terminal projection MSE than the original SVD32 checkpoint. The old scale gradient covers only part of each joint weight update. Its unobserved component accounts for 66.85% to 76.93% of squared update magnitude.

## Observed changes

All moves below use the historical FID100 scale gradients to choose the groups and the one-ULP E4M3 direction. Each group contains 16 E2M1 weights. Fixed-code values preserve all original physical codes. Joint values are nearest to the transformed BF16 teacher residual at the new scale in each selected group.

| Budget | Groups moved | Physical codes changed by joint rounding | Joint update energy orthogonal to old code vector | Fixed radial FID term | Joint radial FID term | Fixed terminal MSE | Joint terminal MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 0 | — | 0 | 0 | 0.026750 | 0.026750 |
| 1% | 3,317 | 7,462 | 66.85% | −0.51412 | −0.27378 | 0.027087 | 0.026936 |
| 10% | 33,177 | 75,272 | 72.39% | −0.99440 | −0.51437 | 0.030522 | 0.029125 |
| 100% | 331,774 | 757,874 | 76.93% | −1.15719 | −0.59014 | 0.079882 | 0.046811 |

Terminal MSE in this table compares CPU FP64 linear projections with the BF16 teacher weight on 104 archived tokens. It uses the original native FP4 activations and rounded low-rank hidden rows at the 20th denoising call. The eight prompts each supply 13 tokens. Comparing fixed versus joint rounding within each prompt gives the same MSE ordering for all eight prompts at all three budgets.

| Budget | Original smoothed weight MSE on moved groups | Fixed weight MSE on moved groups | Joint weight MSE on moved groups | Fixed MSE on all 2,080 BF16 input rows | Joint MSE on all 2,080 BF16 input rows |
|---|---:|---:|---:|---:|---:|
| Baseline | — | — | — | 0.009366 | 0.009366 |
| 1% | 0.00006736 | 0.00016530 | 0.00013442 | 0.009468 | 0.009416 |
| 10% | 0.00007942 | 0.00018453 | 0.00014512 | 0.010543 | 0.009923 |
| 100% | 0.00012566 | 0.00027506 | 0.00021024 | 0.024945 | 0.012521 |

The second table uses raw BF16 activations from eight prompts, 20 denoising calls and 13 tokens per call. It isolates the effect of weight error. The ideal linear projections in both tables exclude GPU accumulator and epilogue rounding. The complete result contains additional raw-coordinate weight MSEs and per-prompt contributions.

## Physical identity and gradient units

The archived compact checkpoint stores 5,308,416 E2M1 codes. Reapplying the source FP32 calibration quantizer to the reconstructed, smoothed teacher residual reproduces every signed stored code, all 331,776 microscales and the global FP32 scale. The ordinary DeepCompressor converter canonicalizes 341,981 stored negative zeros to positive zero. All magnitudes match. The original packed weight, scale, down, up, bias and smooth tensors reproduce the archived native hashes.

The actual unit-outer low-rank branch consumes raw activations using BF16 factors. Its down factor includes BF16 division by the rounded smoother. With raw teacher weight W, packed factors U and D, and deployed smoother S, the target in residual coordinates is (W − UD)S. Here S denotes the diagonal smoother. Re-encoding that deployed target on the original grid would alter 31,790 code magnitudes and 39,187 signed stored nibbles. Each tested update retains the original bytes wherever the FID policy leaves the microscale unchanged. The zero-budget case preserves the original packed checkpoint exactly.

Within each group, decompose the update in scale units as s₁c₁ − s₀c₀ = t c₀ + e, where e is orthogonal to c₀. The recorded FID100 scale gradient gₛ already includes the FP32 global multiplier. Summing gₛt across groups and prompts reproduces all three published fixed-code linear predictions to within 10⁻¹⁰. For joint rounding at full budget, the radial direction reverses in 55,917 groups. The unknown derivative along e and finite-step curvature prevent interpreting the joint radial term as a total FID derivative or an image FID estimate.

## Implication for FID optimization

The old full-budget fixed-code checkpoint improved the historical FID100 by 0.66928 and worsened the independent FID160 by 0.05416. The joint moves retain about half the signed radial term and reduce the local reconstruction damage. Neither observation establishes their FID. If this branch receives GPU time, a discriminating experiment would compare the smallest joint move, its exact fixed-code counterpart and SVD32 on paired, rendered terminal-image FID, then validate the selected checkpoint on fresh rows. Holding the changed groups and scales fixed would isolate the effect of the code jumps.

## Reproduction

Run from the repository root with the existing virtual environment. The script performs CPU tensor operations with archived model state, gradients and native activations. It writes the measured result to this directory.

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONPATH=src:scripts:vendor/deepcompressor .venv/bin/python scripts/fid_research/pixart_fid_reround_diagnostic.py
```
