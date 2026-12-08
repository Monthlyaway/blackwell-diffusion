# Compensated E4M3 dynamic range on FLUX.1-dev text FF projections

Scaling both the BF16 smoothing divisor and weight multiplier by 1/8 reduced the pooled held-out, same-input BF16 output MSE from 0.142680 to 0.029379 on two released text feedforward projections. Most of the improvement came from four groups in block 1. Across those groups, saturating a handful of large inputs more strongly reduced error relative to the dense teacher. The compensated activation MSE increased by 4.03% and projected activation MSE increased by 26.97%.

## Measurement

For each layer, calibration minimized dense BF16 output SSE over seven predeclared exponents using the first two prompts. Both layers selected the lower grid boundary, k = −3. The settings were frozen before replaying the remaining two prompts. This archive had previously revealed block 1 saturation, so the second split assesses transport within a known four-prompt diagnostic.

| Multiplier applied to both parameters | Train MSE ratio, block 0 | Train MSE ratio, block 1 | Held-out MSE ratio, block 0 | Held-out MSE ratio, block 1 |
| ---: | ---: | ---: | ---: | ---: |
| 1/8 | 0.9359 | 0.1515 | 0.9780 | 0.1509 |
| 1/4 | 0.9388 | 0.1947 | 0.9780 | 0.1924 |
| 1/2 | 0.9472 | 0.3552 | 0.9821 | 0.3581 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 1.1949 | 1.0034 | 1.0677 | 3.4892 |
| 4 | 2.2095 | 1.0224 | 1.4643 | 13.4762 |
| 8 | 7.0089 | 1.0697 | 3.2604 | 53.3949 |

Each cell compares the release with the same inputs, weights, biases, 512 text positions, 12,288 input channels and 64 fixed output coordinates per layer. The pooled selected/unit output MSE ratios were 0.1734 on calibration and 0.2059 on the held-out prompts. The two held-out prompt ratios were 0.7968 and 0.0857.

## Which groups changed the output?

We grouped the 16-element activation blocks by their scale before and after the change. For each group type we replaced only its decoded activations in unit coordinates and recomputed the full sampled BF16 output. The resulting effects can interact through addition and rounding.

| Held-out effect at 1/8 | Block 0 | Block 1 |
| --- | ---: | ---: |
| Original → candidate groups clipped above 448 | 0 → 0 | 2 → 4 |
| Nonzero groups stored as zero | 53,439 → 3,038 | 179,975 → 74,099 |
| Groups stored at a positive subnormal scale | 614,313 → 111,347 | 391,321 → 164,870 |
| Both encoders in normal range, all compensated values invariant | 113,175 | 203,035 |
| Total change in output SSE | −27.350 | −14,823.216 |
| Clipping bucket alone | 0 | −14,801.076 |
| Underflow bucket alone | −5.922 | +0.668 |
| Other low-range groups alone | −20.602 | −15.800 |
| Combined effect beyond standalone changes | −0.826 | −7.008 |

Block 0 benefited from recovering low-amplitude groups. In block 1, the clipping bucket alone reproduced 99.85% of the full output SSE decrease. Exactly four compensated decoded values changed in those four groups, moving 17 of 65,536 sampled BF16 output words. Changing only that bucket thus explains the concentration of the local effect. Shrinking the input divisor makes the activation larger internally and lowers the representable ceiling in the original coordinates from 2,688 to 336. Full counts, compensated activation SSE, projected SSE, BF16 output SSE, per-prompt hashes, and the standalone group interventions for every setting are in the split results. [Train](train.json) · [Held out](heldout.json)

## Physical implementation

The native residual computation uses the stock E2M1 assignment with a dynamic E4M3 microscale. We multiplied the full active BF16 smooth vector and the released per-tensor weight scalar by the same power of two. In unquantized arithmetic their ratio cancels. In the ordinary E4M3 exponent range both the microscale and the raw normalized activation scale by exact powers of two, preserving the compensated decoded values. The experiment checked this equality independently on every observed normal group, every exponent and both splits. Kernel bit patterns and elapsed time on a 5090 were outside this CPU replay.

The official NVFP4 SVDQuant checkpoint was `nunchaku-tech/nunchaku-flux.1-dev` at revision `1a3d3f78b545e33a0897da2101150292ebbd158a`. All 14 parameter configurations round-tripped losslessly through BF16 safetensor serialization and the installed loader on two CPU text-FF module slices. The loader stores the one-element BF16 weight-scale tensor on the module. The native GEMM accepts it as an FP32 scalar. Intercepted calls and the pinned CUDA source verified that the first kernel applies GELU, computes rank-down from the raw post-GELU activation, and divides by the active smooth vector before producing signed FP4 codes with zero shift. The next GEMM applies the weight scalar before BF16 output rounding, bias and rank-up. The four prompt measurements are from the first BF16 teacher step of the 50-step schedule. Native device reduction order, quantized trajectory feedback, image FID and latency remain unmeasured for this transformation. [Native checks and per-setting hashes](implementation.json) · [Protocol](protocol.json) · [Frozen selection](selection.json) · [Pooled results](result.json)

Reproduce from the repository root in the existing environment.

```bash
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor
.venv/bin/python scripts/fid_research/flux_dev_dyadic_range.py
```
