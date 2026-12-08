# Does activation recoding transfer across diffusion models?

On three public NVFP4 checkpoints, we used the E4M3 microscale that the subsequent projection actually consumes to choose each E2M1 activation code. Both encoders computed the same group-of-16 maximum and stored the same E4M3 byte. The stock CPU reference normalized by the unrounded maximum divided by six, using a round-to-nearest FP32 reciprocal. The candidate assigned the nearest value in the stored grid, resolving ties to even and returning canonical zero for zero stored scale. Neither encoder changed any weight or low-rank factor. The question here is whether smaller activation errors survive projection and interaction with the existing quantized weights.

## Measured results

The MSE columns are recoded/stock ratios. Projected error is decoded-minus-smoothed activation error passed through the physical main weights including the weight outer scale, before the output epilogue. Output error uses the same-input dense BF16 projection as target and includes the native-convention BF16 epilogue and rank-32 branch. Each aggregate divides the pooled squared errors. Splits refer to existing disjoint prompt sets, with the same fixed encoder rule for both.

| Checkpoint and measured scope | Split | Prompts | E2M1 words changed | E4M3 bytes changed / tested | Activation MSE ratio | Projected MSE ratio | Output MSE ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SANA-1.6B, cross-attention Q and output | Calibration | 8 | 7.225% | 0 / 107,520 | 0.959524 | 0.949200 | 0.968670 |
| SANA-1.6B, cross-attention Q and output | Held out | 8 | 7.157% | 0 / 107,520 | 0.958520 | 0.943700 | 0.969441 |
| FLUX.1-schnell, image attention output and FF expansion | Calibration | 8 | 4.604% | 0 / 294,912 | 0.946875 | 0.947236 | 0.960812 |
| FLUX.1-schnell, image attention output and FF expansion | Held out | 8 | 4.615% | 0 / 294,912 | 0.945767 | 0.938892 | 0.951471 |
| FLUX.1-dev, text FF contraction | Calibration | 2 | 8.392% | 0 / 1,572,864 | 0.989640 | 0.957041 | 0.996939 |
| FLUX.1-dev, text FF contraction | Held out | 2 | 8.576% | 0 / 1,572,864 | 0.999999999427 | 0.999366 | 1.001655 |

Word changes compare the signed E2M1 words on nonzero input groups. SANA and schnell had positive stored scales in every group sampled. Dev had 7,708 all-zero input groups and 241,122 zero stored scales on held-out rows. Although 2,147,640 signed words changed on defined groups, only 945,735 of 25,165,824 decoded activation values changed (3.758%). Recoding a group with stored scale zero leaves its contribution zero for every E2M1 code.

| Held-out projection | Activation MSE ratio | Projected MSE ratio | Output MSE ratio |
| --- | ---: | ---: | ---: |
| SANA cross-attention Q | 0.950710 | 0.943700 | 0.969441 |
| SANA cross-attention output | 0.971062 | 0.903984 | 0.924923 |
| Schnell image attention output | 0.945583 | 0.937985 | 0.950764 |
| Schnell image FF expansion, pre-GELU | 0.950059 | 0.952458 | 0.961595 |
| Dev block 0 text FF contraction | 0.959623 | 0.954024 | 0.983268 |
| Dev block 1 text FF contraction | 0.999999999795 | 0.999384 | 1.002964 |

- **SANA.** All six projections reduced held-out output MSE. Cross-attention output fell from 0.0002679 to 0.0002478. Q had a much larger absolute output scale (MSE 749.05 to 726.16), so it dominates the pooled error. A negative CFG branch with only one valid caption token is insensitive to Q in its softmax. The pooled Q result alone cannot determine the image effect.
- **Schnell.** All six projections reduced held-out output MSE. The pooled MSE fell from 0.02430 to 0.02312. Both families improved on all eight held-out prompts.
- **Dev.** Only two of 1,572,864 held-out groups exceeded the representable range. Together they contributed 18,167,791,616.35 activation SSE under either assignment. Among the remaining groups activation SSE fell from 1,947.23 to 1,936.82. Projected MSE also fell, while output MSE rose from 0.142680 to 0.142916. A residual error projected locally can shrink and still combine unfavorably with weight error, bias and the low-rank output. This is a measured exception to choosing this encoder by its local MSE alone.

For context, the earlier custom PixArt-Σ SVD32 replay on 224 image-token projections reported held-out ratios of 0.950030, 0.948208 and 0.969833 for activation, projected and output MSE. That CPU stock proxy used FP32 division and its own archived sample. Each study compares against its own checkpoint. The three transfer measurements above generated no new images and provide no FID or latency estimate. [PixArt comparison](../../pixart/activation_scale_recode_v1/heldout_summary.json)

## Physical and sampling scope

| Checkpoint | Actual weights and inputs |
| --- | --- |
| SANA-1.6B | Third-party `trashlaji/svdq-nvfp4-sana-1600m`, revision `6ae2af2bbc0ffbb22f8f84dce3d77af71c71e88d`. Blocks 0, 9, 19, Q and output, all 2,240 logical input/output channels. Signed group16, BF16 smoothing, unit scalar outer and per-output BF16 `wcscales`. Two rows per CFG branch for steps 0, 6, 13, 19 of 20 on each of eight distinct 1024px BF16 trajectories per split. |
| FLUX.1-schnell | Released `svdq-fp4_r32-flux.1-schnell.safetensors`. Double-stream blocks 0, 9, 18. Image attention output and image FF first projection, pre-GELU. Signed, zero-shift inputs, native BF16 smoothing, per-tensor weight multiplier and unit output-channel multiplier. All four 1024px denoising calls, eight uniformly stratified positions among each call's 64 captured rows. All 3,072 inputs and 96 evenly stratified output coordinates per group. |
| FLUX.1-dev | Released `nunchaku-tech/nunchaku-flux.1-dev`. The checkpoint header and actual weight scale payload verify E2M1 weights and activations, with E4M3 microscale groups of 16. Double-stream text FF contraction in blocks 0 and 1. Post-GELU BF16 teacher inputs to the fused encoder at step 0 of the 50-step schedule, native shift zero, active smooth divisor, packed BF16 raw rank-down/up, actual scalar weight outers and matched BF16 bias. All 512 text positions and 12,288 channels, 64 previously drawn output rows per layer. |

All measurements replayed CPU reductions on fixed BF16 teacher inputs. The device's approximate reciprocal, MMA accumulation and rank-down atomic order can differ. The drivers preserve and hash the individual words used from each release and check the capture splits, native layout and reference inputs. The complete JSON files contain the absolute MSEs, per-prompt measurements, source receipts and per-site data. [SANA](sana.json) · [Schnell](schnell.json) · [Dev](dev.json)

From the repository root, use the existing research environment. Dev imports the scalar-outer helpers in the schnell driver.

```bash
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/stored_scale_transfer_sana.py --check
.venv/bin/python scripts/fid_research/stored_scale_transfer_schnell.py
.venv/bin/python scripts/fid_research/stored_scale_transfer_dev.py
```
