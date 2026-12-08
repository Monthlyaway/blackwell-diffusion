# FID and single-image latency

![FID and latency in ordinary deployment](fid_latency_main.png)

[Main figure PDF](fid_latency_main.pdf) · [Main figure data](fid_latency_main.csv)

Each model shows a completed development or final deployment protocol. Panel sizes and samplers appear in the figure. [Plotting script](../../../scripts/fid_research/plot_deployment_summary.py)

[All experiments](fid_latency.png) · [Full vector figure](fid_latency.pdf) · [All measurement rows](fid_latency.csv) · [Sources and paired sensitivity](fid_latency.json)

Dedicated synchronized batch-one generator wall time in seconds, three warmups then ten calls. Includes cached embeddings, denoising, VAE and PIL, excludes text encoding, model loading and PNG output.

Horizontal ranges are minima and maxima, not confidence limits. FID markers are full-panel point estimates. Intervals use paired group deletions with a t critical value. The CFG factorial study also reports absolute FID sensitivity and the difference of two schedule effects. Official intervals use CPU re-extracted features, new panels reuse their scored features. Both omit diffusion-seed replication and finite-sample bias correction.

All FID values use 2048-dimensional clean-resized Inception features and matched MJHQ reference images. Absolute FID values depend on image count and prompt distribution. Each panel uses one checkpoint family, resolution, step count and prompt set. SANA smoothed rank 0 retains a zero low-rank branch padded to physical rank 16 in the measured kernel.

## SANA released Nunchaku model on 400 development prompts

The third-party released SVDQ model runs 160 of 200 logical projections in fused native NVFP4 and retains 40 BF16 text K/V projections. Its native self-attention constructor omits the nonzero output bias present in the released weights. The custom SVD32 and FID-selected K models run all 200 projections in native NVFP4. The BF16 text K/V control uses 160. All five single-image latency series come from one interleaved RTX 5090 session. [Weight and coverage audit](../../sana/public_nvfp4_baseline_v1/weights.md) · [Raw timing](../../sana/public_nvfp4_baseline_v1/latency.json)

| Candidate minus control | ΔFID400 | Paired 95% interval |
| --- | ---: | ---: |
| **FID-selected K − Released SVDQ** | +0.8914 | [-1.2659, +3.0488] |
| BF16 − Released SVDQ | +0.9265 | [-0.7464, +2.5995] |
| BF16 text K/V − Released SVDQ | +0.9431 | [-0.9279, +2.8141] |
| BF16 text K/V − BF16 | +0.0166 | [-2.1373, +2.1704] |
| SVD32 − Released SVDQ | +1.0703 | [-1.8741, +4.0147] |
| SVD32 − BF16 | +0.1438 | [-2.4710, +2.7586] |
| SVD32 − BF16 text K/V | +0.1272 | [-1.9220, +2.1764] |
| FID-selected K − BF16 | -0.0351 | [-2.1160, +2.0458] |
| FID-selected K − BF16 text K/V | -0.0517 | [-1.8905, +1.7872] |
| FID-selected K − SVD32 | -0.1789 | [-2.2379, +1.8802] |

A separate four-candidate FID80 search selected the **early** physical bias configuration. Its paired FID400 difference against the release is +0.3436. [Search](../../sana/public_bias_fid_v1/selection.json) · [Confirmation](../../sana/public_bias_fid_v1/confirmation.json)

### SANA midpoint history and quantization

The three native deployments each generated 400 images twice with matching MJHQ prompts, seeds and references. Mean search FID selected FD-fitted history overall and FD-fitted history among the two fitted schedules.

| Midpoint schedule | Search FID400 A | Search FID400 B | Mean FID400 |
|---|---:|---:|---:|
| FD-fitted history | 102.7881 | 102.3604 | 102.5742 |
| MSE-fitted history | 103.0078 | 102.8434 | 102.9256 |
| stock midpoint | 104.1910 | 104.0626 | 104.1268 |

On 400 disjoint prompts, all four deployments generated fresh 1024-pixel images with the same 20 solver steps and CFG 4.5. NVFP4 used 160 of 200 logical projections. Each arm ran three warmups and ten interleaved, synchronized batch-one calls in one timing session.

| Held-out precision and schedule | MJHQ FID400 | 95% prompt-deletion interval | Median s/image |
|---|---:|---:|---:|
| Released NVFP4, stock midpoint | 105.1647 | [101.9082, 108.4212] | 0.5499 |
| Released NVFP4, FD-fitted history | 104.4086 | [100.6948, 108.1225] | 0.5281 |
| Full BF16, stock midpoint | 104.6443 | [101.3976, 107.8910] | 1.1620 |
| Full BF16, FD-fitted history | 104.4376 | [101.4149, 107.4603] | 1.1637 |

Fitted/stock median latency was 0.960× on NVFP4 and 1.001× on BF16. The BF16/NVFP4 median latency ratio was 2.113× with stock midpoint and 2.204× with FD-fitted history.

| Paired contrast | ΔFID400 | 95% prompt-deletion interval |
|---|---:|---:|
| NVFP4 schedule change minus BF16 schedule change (primary) | -0.5493 | [-1.8467, +0.7480] |
| Frozen minus stock on NVFP4 | -0.7561 | [-1.9276, +0.4155] |
| Frozen minus stock on BF16 | -0.2067 | [-0.8561, +0.4426] |
| NVFP4 minus BF16 with stock midpoint | +0.5204 | [-0.6868, +1.7276] |
| NVFP4 minus BF16 with frozen history | -0.0290 | [-1.4239, +1.3660] |

The global search winner minus stock on NVFP4 was -0.7561 [-1.9276, +0.4155]. The overall winner was the fitted schedule measured in the four-arm comparison. A negative primary interaction means the fitted schedule reduced FID more, or increased it less, on NVFP4 than on BF16. Each deletion omitted the same category-balanced group from all four generated feature banks and the reference bank. [Search](../../sana/midpoint_history_image_fid_v1/selection.json) · [Holdout](../../sana/midpoint_history_image_fid_v1/confirmation.json) · [Timing](../../sana/midpoint_history_image_fid_v1/confirm/latency.json)

### SANA terminal channels fitted with MJHQ image FID120

The final allocation closed with zero additional images. [Selection, holdout and final measurement](../../sana/mjhq_channel_gradient_final5000_v1/README.md)

### SANA final-call feed-forward UP

On 400 held-out prompts, stock scored 105.2082 and the selected UP scored 105.3771. Selected minus stock was +0.1689 with paired 95% prompt-deletion interval [-0.8206, +1.1584]. The selected/stock median latency ratio was 0.9991×. Both arms were timed with the original and patched native transformer modules resident. Peak VRAM was unmeasured. [Measurement](../../sana/ff_up_fid_v1/confirmation.json)

### Released SANA output heads

Each search realization generated 400 images with the same prompts and seeds. The arithmetic mean of their two ordinary image FIDs determined the order below. Confirmation used 400 disjoint prompts. Each denoiser call retained the release’s 160/200 native NVFP4 projections, with the physical output head traced at all 20 steps.

#### SANA · output-head schedule

| Head, in search order | Search FID400 A | Search FID400 B | Mean FID400 | Held-out FID400 | Median s/image |
|---|---:|---:|---:|---:|---:|
| Released head (selected) | 103.7008 | 103.6029 | 103.6518 | 104.4974 | 0.5611 |
| Paired LS, steps 9–20 | 103.5502 | 104.7707 | 104.1605 | — | — |
| Paired LS, all steps | 104.0718 | 105.0093 | 104.5406 | — | — |

Search selected the released head. Confirmation generated and timed that one physical arm. The selected-minus-stock difference is zero by identity.

[Frozen search](../../sana/public_velocity_fid_v1/selection.json) · [Held-out FID](../../sana/public_velocity_fid_v1/confirmation.json) · [Dedicated timing session](../../sana/public_velocity_fid_v1/confirm/latency.json)

#### SANA · static output heads

| Head, in search order | Search FID400 A | Search FID400 B | Mean FID400 | Held-out FID400 | Median s/image |
|---|---:|---:|---:|---:|---:|
| Released head (selected) | 103.7008 | 103.6029 | 103.6518 | 104.7048 | 0.5603 |
| Velocity Fréchet, all steps | 103.7711 | 103.9291 | 103.8501 | 105.6689 | 0.5611 |
| Paired LS, all steps | 104.0718 | 105.0093 | 104.5406 | 105.1836 | 0.5607 |

The static comparison reused the two measured released-head and paired-LS search realizations. Each velocity-Fréchet search realization was generated in a separate process. The independent confirmation generated all three arms and timed them together. The preregistered primary comparison is velocity-Fréchet minus paired LS for every search outcome.

- Velocity Fréchet, all steps minus Paired LS, all steps (primary) changed held-out FID by +0.4852, with a paired 95% interval [-0.9573, +1.9277] from ten category-balanced prompt-group deletions.
- Velocity Fréchet, all steps minus Released head changed held-out FID by +0.9641, with a paired 95% interval [-0.5330, +2.4612] from ten category-balanced prompt-group deletions.
- Paired LS, all steps minus Released head changed held-out FID by +0.4789, with a paired 95% interval [-1.7013, +2.6591] from ten category-balanced prompt-group deletions.

[Frozen search](../../sana/public_velocity_fd_fid_v1/selection.json) · [Held-out FID](../../sana/public_velocity_fd_fid_v1/confirmation.json) · [Dedicated timing session](../../sana/public_velocity_fd_fid_v1/confirm/attempts/9af913b473e5442db8d5474a33fe832f/confirm/latency.json)

[Output-head FID and latency figure](sana_public_heads_fid_latency.pdf)

The half-strength self-attention bias selected by FID80 changed FID400 by -0.6217 against zero bias on the same rebuilt native backend (paired 95% interval [-2.2287, +0.9853]). Both rebuilt models share an interleaved timing session. The release has its own timing session. [Weights, speed and independent confirmation](../../sana/exact_bias_fid_v1/results.md)

The original-wheel SANA SVDQ release measured FID5000 15.9903 at 0.5609 s/image. Half minus zero changed FID5000 by -0.0719 (paired t(9) 95% interval [-0.1778, +0.0340]). Half minus released changed FID5000 by -0.0108 (paired t(9) 95% interval [-0.0800, +0.0583]). Zero minus released changed FID5000 by +0.0611 (paired t(9) 95% interval [-0.0526, +0.1747]). Zero and half share the rebuilt timing session. The original wheel was timed separately.

## SANA text V selection on 128 search prompts

All four ordinary 20-step native deployments use the same prompts, seeds and MJHQ reference features. The parent contributes 128 previously measured images. The three V updates contribute 384 new images.

| Native weights | Search FID128 |
| --- | ---: |
| K-only parent | 167.0943 |
| Empty-prompt V | 167.7140 |
| Positive-token V | 168.0910 |
| Both V updates | 167.9602 |

Selected **K-only parent** for independent FID400. [Search scores and feature receipts](../../sana/null_value_fid_v1/selection.json)

The step-conditioned PixArt bias was fitted on 40 training prompts and frozen after a separate 40-prompt rerank. The 80-image panel measures three ordinary full-trajectory deployments. The 2000-image paired panel scores a shared native prefix, with an exact original-suffix reconstruction check per pair. Its latency comes from ordinary end-to-end deployed generation. The separate 400-image gradient-bias panel uses its own checkpoint.

The mask-aware PixArt K/V winner passed the native FID800 and 5% latency gates. All three deployments use new generations on the registered MJHQ5000 panel, exact 2048-D feature-space FID and paired category-balanced deletions.

PixArt selected static native text K/V up-projection gains by matched FID200. The selected native weights, baseline SVD32 and BF16 text K/V control were evaluated on the same 800 fresh paired prompts with a common latency benchmark. Identical physical roles share one point. The BF16 text K/V control retains 224 native projections out of 280.

SANA masked K/V and within-prompt-centered K use the same FID400 cohort. The centered study reuses matching image features and times its distinct physical checkpoints together in a fresh interleaved benchmark. Each study retains its own timing panel. The conditional FID5000 compares two fresh ordinary deployments.

The SANA 2,500-reference panel adds one new 256-image realization for the frozen feed-forward gain 1.0625. The unit SVD32, ordinary FID and paired KID controls reuse the same three feature banks and scores shown in the earlier 256-image confirmation. All four latency series were collected together in one new interleaved benchmark.

PixArt FID and KID each fit the native step-20 up projection on the same 400 generated trajectories and 2,500 training references. Both used five training step sizes. The 400-prompt comparison was fixed before selection, with 40 prompts per category outside training, development and the earlier FID800 panel. Its primary endpoint is shared-prefix ΔFID400 (KID fit minus FID fit). The ordinary panel measures separately generated trajectories. Both panels show the same interleaved ordinary deployment timings.

The reconstruction-constrained FID update uses the FID/KID confirmation prompts and their original ordinary control images. Constrained and SVD32 were timed together. The FID-fit and KID-fit controls retain their separate timing measurements from the original comparison.

The physical finite-difference and full-trajectory straight-through updates used the same 40 center images and the same 2,500 real training features. The finite difference used K and V gain probes at ±0.125. Each optimizer chose a step on 100 fixed-reduction prompts. Ordinary FID400 used a common reference, reused identical physical arms where available and timed all distinct weights together.

The center training FID was 239.6874. For K and V respectively, the physical FID slopes were (+24.8932, +29.6615) and full STE gave (-17.7350, -0.2236). Their cosine was -0.6525.

The secant choice minus the full STE choice was +1.0216 FID400 with paired 95% sensitivity interval [-0.1678, +2.2110]. The secant fit generated 160 probe images. The search and ordinary confirmation generated 200 and 400 additional images.

The recorded STE fit session took 358.8 s after model construction. The recorded secant fit attempt took 288.4 s and spent 278.8 s in probe generation. These observations cover different operations. Stage totals below sum recorded closed attempts.

- Secant fit took 288.6 s over 1 recorded attempts.
- Secant compare took 0.0 s over 1 recorded attempts.
- Secant search took 357.2 s over 1 recorded attempts.
- Secant confirm took 731.7 s over 1 recorded attempts.

The SANA output-head decision allocated zero FID5000 images after the independent FID400 and latency comparison. [Frozen allocation](../../sana/public_velocity_final5000_v1/decision.json)

PixArt full-trajectory and terminal-step gradients used the same 40 generated images and 2,500 real training features. Each chose between the grid center and two step sizes on 100 new prompts with fixed low-rank reduction. The plotted FID400 and all ten timed calls per physical configuration use ordinary native reduction. The full-trajectory choice minus the grid center was -0.6401 FID400 with paired 95% sensitivity interval [-2.0094, +0.7293].

The PixArt scope comparison adds two fixed controls on the same 400 prompts. The BF16 model preserves all target projections in BF16. The custom SVD32 control protects the same text K/V projections as the paper and quantizes 224 of 280 targets. The other custom SVD32 configurations quantize all 280. Their three ordinary FIDs come from the earlier comparison. All five median latencies were measured together in a new interleaved block. Speedup is BF16 median latency divided by each arm’s median latency.

| Deployment | Native projections | FID400 | Median seconds/image | Speedup vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| Custom SVD32 | 280/280 | 103.6779 | 1.5349 | 1.326× |
| FID fit | 280/280 | 104.5194 | 1.5276 | 1.332× |
| KID fit | 280/280 | 104.1499 | 1.5256 | 1.334× |
| BF16 | 0/280 | 103.6283 | 2.0350 | 1.000× |
| Custom SVD32, BF16 text K/V | 224/280 | 102.5389 | 1.5295 | 1.331× |

PixArt FID800 plot markers use ordinary trajectories and deployment timings. Shared-prefix replay keeps the original native prefix fixed for both arms. Its FID measurements appear below.

| Shared-prefix FID800 study | Candidate vs control | Candidate FID | Control FID | ΔFID | Paired 95% sensitivity interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Shrinkage FID400 up projection | selected step-20 update vs SVD32 | 68.4082 | 68.2407 | +0.1674 | [+0.0093, +0.3256] |

| Panel | Candidate against control | ΔFID | Approximate paired 95% sensitivity interval |
| --- | --- | ---: | ---: |
| SANA-1.6B · official | i3_output_mse against svd_iter_r32 | -0.1198 | [-0.2460, +0.0063] |
| FLUX.1-schnell · official | custom_i3_output_mse against custom_svd_iter_r32 | +0.5186 | [+0.3351, +0.7021] |
| PixArt-Σ · confirmation | terminal against svd | +1.4514 | [-0.2850, +3.1878] |
| PixArt-Σ · confirmation | bias against svd | +0.3373 | [-1.9051, +2.5797] |
| FLUX.1-schnell · verification | radius_adjusted against query_FID_round1 | -2.4728 | [-3.2141, -1.7315] |
| FLUX.1-schnell · verification | query_FID_round1 against svd | +2.3782 | [+1.3487, +3.4076] |
| FLUX.1-schnell · verification | query_FID_round1 against official | +2.1995 | [+1.1103, +3.2887] |
| FLUX.1-schnell · verification | svd against official | -0.1787 | [-0.6603, +0.3029] |
| FLUX.1-schnell · verification | radius_adjusted against svd | -0.0946 | [-0.5837, +0.3945] |
| FLUX.1-schnell · verification | radius_adjusted against official | -0.2733 | [-0.8010, +0.2545] |
| FLUX.1-schnell · verification | query_FID_round2 against svd | +0.8487 | [+0.3329, +1.3645] |
| FLUX.1-schnell · verification | query_FID_round2 against official | +0.6700 | [+0.0023, +1.3377] |
| PixArt-Σ · last_step80 | last_step against svd | +1.7385 | [-5.4680, +8.9451] |
| PixArt-Σ · last_step80 | all_steps against svd | -1.0717 | [-6.6709, +4.5276] |
| FLUX.1-schnell · flux_context2000 | adaptive against challenger | -0.1774 | [-0.5884, +0.2336] |
| FLUX.1-schnell · flux_context2000 | adaptive against unit | -0.2720 | [-0.6989, +0.1549] |
| FLUX.1-schnell · flux_context2000 | adaptive against official | -0.4507 | [-0.8535, -0.0479] |
| FLUX.1-schnell · flux_vae_contrast256 | native_selected against native_stock | +0.0184 | [-2.7157, +2.7526] |
| FLUX.1-schnell · flux_vae_contrast256 | bf16_selected against bf16_stock | -0.3345 | [-0.9000, +0.2309] |
| FLUX.1-schnell · flux_vae_contrast256 | native decoder effect against BF16 decoder effect | +0.3530 | [-2.5787, +3.2846] |
| SANA-1.6B · sana_ff_up400 | selected against stock | +0.1689 | [-0.8206, +1.1584] |
| FLUX.1-schnell · flux_public_lite256 | public_lite against lite_original_clock | -0.8537 | [-4.2737, +2.5663] |
| SANA-1.6B · sana_exact_bias5000 | half against zero | -0.0719 | [-0.1778, +0.0340] |
| SANA-1.6B · sana_exact_bias5000 | half against released | -0.0108 | [-0.0800, +0.0583] |
| SANA-1.6B · sana_exact_bias5000 | zero against released | +0.0611 | [-0.0526, +0.1747] |
| SANA-1.6B · sana_head_static400 | moment against static | +0.4852 | [-0.9573, +1.9277] |
| SANA-1.6B · sana_head_static400 | moment against stock | +0.9641 | [-0.5330, +2.4612] |
| SANA-1.6B · sana_head_static400 | static against stock | +0.4789 | [-1.7013, +2.6591] |
| SANA-1.6B · sana_midpoint_history400 | native_selected against native_stock | -0.7561 | [-1.9276, +0.4155] |
| SANA-1.6B · sana_midpoint_history400 | bf16_selected against bf16_stock | -0.2067 | [-0.8561, +0.4426] |
| SANA-1.6B · sana_midpoint_history400 | native_stock against bf16_stock | +0.5204 | [-0.6868, +1.7276] |
| SANA-1.6B · sana_midpoint_history400 | native_selected against bf16_selected | -0.0290 | [-1.4239, +1.3660] |
| SANA-1.6B · sana_midpoint_history400 | NVFP4 history effect against BF16 history effect | -0.5493 | [-1.8467, +0.7480] |
| SANA-1.6B · sana_midpoint_history400 | native_selected against native_stock | -0.7561 | [-1.9276, +0.4155] |
| SANA-1.6B · sana_exact_bias400 | half against zero | -0.6217 | [-2.2287, +0.9853] |
| SANA-1.6B · sana_public400 | bf16 against public_nvfp4 | +0.9265 | [-0.7464, +2.5995] |
| SANA-1.6B · sana_public400 | bf16_text_kv against public_nvfp4 | +0.9431 | [-0.9279, +2.8141] |
| SANA-1.6B · sana_public400 | bf16_text_kv against bf16 | +0.0166 | [-2.1373, +2.1704] |
| SANA-1.6B · sana_public400 | baseline against public_nvfp4 | +1.0703 | [-1.8741, +4.0147] |
| SANA-1.6B · sana_public400 | baseline against bf16 | +0.1438 | [-2.4710, +2.7586] |
| SANA-1.6B · sana_public400 | baseline against bf16_text_kv | +0.1272 | [-1.9220, +2.1764] |
| SANA-1.6B · sana_public400 | image_fid against public_nvfp4 | +0.8914 | [-1.2659, +3.0488] |
| SANA-1.6B · sana_public400 | image_fid against bf16 | -0.0351 | [-2.1160, +2.0458] |
| SANA-1.6B · sana_public400 | image_fid against bf16_text_kv | -0.0517 | [-1.8905, +1.7872] |
| SANA-1.6B · sana_public400 | image_fid against baseline | -0.1789 | [-2.2379, +1.8802] |
| SANA-1.6B · sana_joint400 | bf16_text_kv against bf16 | +0.0166 | [-2.1373, +2.1704] |
| SANA-1.6B · sana_joint400 | baseline against bf16 | +0.1438 | [-2.4710, +2.7586] |
| SANA-1.6B · sana_joint400 | baseline against bf16_text_kv | +0.1272 | [-1.9220, +2.1764] |
| SANA-1.6B · sana_joint400 | local_mse against bf16 | -0.1274 | [-2.1625, +1.9076] |
| SANA-1.6B · sana_joint400 | local_mse against bf16_text_kv | -0.1440 | [-1.6563, +1.3684] |
| SANA-1.6B · sana_joint400 | local_mse against baseline | -0.2712 | [-2.1896, +1.6473] |
| SANA-1.6B · sana_joint400 | image_fid against bf16 | -0.0351 | [-2.1160, +2.0458] |
| SANA-1.6B · sana_joint400 | image_fid against bf16_text_kv | -0.0517 | [-1.8905, +1.7872] |
| SANA-1.6B · sana_joint400 | image_fid against baseline | -0.1789 | [-2.2379, +1.8802] |
| SANA-1.6B · sana_joint400 | image_fid against local_mse | +0.0923 | [-1.2878, +1.4725] |
| SANA-1.6B · sana_scope400 | bf16_text_kv against bf16 | +0.0166 | [-2.1373, +2.1704] |
| SANA-1.6B · sana_scope400 | baseline against bf16 | +0.1438 | [-2.4710, +2.7586] |
| SANA-1.6B · sana_scope400 | baseline against bf16_text_kv | +0.1272 | [-1.9220, +2.1764] |
| SANA-1.6B · sana_scope400 | masked against bf16 | -0.0351 | [-2.1160, +2.0458] |
| SANA-1.6B · sana_scope400 | masked against bf16_text_kv | -0.0517 | [-1.8905, +1.7872] |
| SANA-1.6B · sana_scope400 | masked against baseline | -0.1789 | [-2.2379, +1.8802] |
| SANA-1.6B · sana_masked_kv400 | k4_v0 against k0_v0 | -0.1789 | [-2.2379, +1.8802] |
| SANA-1.6B · sana_centered_k400 | parent against baseline | -0.1789 | [-2.2379, +1.8802] |
| SANA-1.6B · sana_large_real256 | large_real against gain | -0.0428 | [-1.6645, +1.5790] |
| SANA-1.6B · sana_large_real256 | large_real against svd | +0.3572 | [-2.6005, +3.3149] |
| SANA-1.6B · sana_large_real256 | large_real against kid | +1.5083 | [-0.5642, +3.5807] |
| SANA-1.6B · confirmation | gain against svd | +0.4000 | [-2.4129, +3.2129] |
| SANA-1.6B · confirmation | kid against svd | -1.1510 | [-4.1452, +1.8431] |
| SANA-1.6B · confirmation | kid against gain | -1.5510 | [-3.7802, +0.6782] |
| FLUX.1-schnell · confirmation | query_FID_round1 against svd | +2.0575 | [-2.2710, +6.3861] |
| FLUX.1-schnell · confirmation | query_FID_round1 against official | +1.4659 | [-3.6130, +6.5447] |
| FLUX.1-schnell · confirmation | svd against official | -0.5917 | [-4.1517, +2.9683] |
| FLUX.1-schnell · confirmation | svd against query_FID_round1 | -2.0575 | [-6.3861, +2.2710] |
| FLUX.1-schnell · confirmation | radius_adjusted against svd | -0.4490 | [-2.6475, +1.7496] |
| FLUX.1-schnell · confirmation | radius_adjusted against official | -1.0406 | [-5.4905, +3.4092] |
| FLUX.1-schnell · confirmation | radius_adjusted against query_FID_round1 | -2.5065 | [-6.4790, +1.4660] |
| FLUX.1-schnell · confirmation | query_FID_round2 against svd | +0.4092 | [-3.4405, +4.2589] |
| FLUX.1-schnell · confirmation | query_FID_round2 against official | -0.1825 | [-3.5808, +3.2159] |
| FLUX.1-schnell · confirmation | query_FID_round2 against query_FID_round1 | -1.6483 | [-4.9453, +1.6486] |
| PixArt-Σ · shrunk800 | deployed against svd | +0.3376 | [-0.2645, +0.9398] |
| PixArt-Σ · pixart_fid_kid400_paired | kid against fid | +0.1243 | [-0.1851, +0.4338] |
| PixArt-Σ · pixart_fid_kid400_paired | fid against svd32 | +0.1325 | [-0.1471, +0.4122] |
| PixArt-Σ · pixart_fid_kid400_paired | kid against svd32 | +0.2569 | [+0.1074, +0.4063] |
| PixArt-Σ · pixart_fid_kid400_ordinary | kid against fid | -0.3696 | [-1.5443, +0.8052] |
| PixArt-Σ · pixart_fid_kid400_ordinary | fid against svd32 | +0.8415 | [-0.2239, +1.9070] |
| PixArt-Σ · pixart_fid_kid400_ordinary | kid against svd32 | +0.4720 | [-0.6724, +1.6164] |
| PixArt-Σ · pixart_scope_baselines400 | kid against fid | -0.3696 | [-1.5443, +0.8052] |
| PixArt-Σ · pixart_scope_baselines400 | kid against svd32 | +0.4720 | [-0.6724, +1.6164] |
| PixArt-Σ · pixart_scope_baselines400 | kid against svd32_kv_bf16 | +1.6109 | [+0.4121, +2.8098] |
| PixArt-Σ · pixart_scope_baselines400 | kid against bf16 | +0.5216 | [-1.6402, +2.6833] |
| PixArt-Σ · pixart_scope_baselines400 | fid against svd32 | +0.8415 | [-0.2239, +1.9070] |
| PixArt-Σ · pixart_scope_baselines400 | fid against svd32_kv_bf16 | +1.9805 | [+0.1115, +3.8495] |
| PixArt-Σ · pixart_scope_baselines400 | fid against bf16 | +0.8911 | [-2.0910, +3.8732] |
| PixArt-Σ · pixart_scope_baselines400 | svd32 against svd32_kv_bf16 | +1.1390 | [-0.5826, +2.8605] |
| PixArt-Σ · pixart_scope_baselines400 | svd32 against bf16 | +0.0496 | [-2.4974, +2.5966] |
| PixArt-Σ · pixart_scope_baselines400 | svd32_kv_bf16 against bf16 | -1.0894 | [-2.9194, +0.7406] |
| PixArt-Σ · pixart_constrained400 | constrained against svd32 | +0.4524 | [-0.6401, +1.5449] |
| PixArt-Σ · pixart_constrained400 | constrained against fid | -0.3891 | [-1.5626, +0.7843] |
| PixArt-Σ · pixart_constrained400 | constrained against kid | -0.0196 | [-1.1736, +1.1345] |
| PixArt-Σ · pixart_masked_kv800 | half_keys_values against svd32 | -0.1168 | [-1.0473, +0.8138] |
| PixArt-Σ · pixart_masked_kv800 | half_keys_values against svd32_kv_bf16 | -0.7065 | [-1.6401, +0.2272] |
| PixArt-Σ · pixart_masked_kv800 | svd32 against svd32_kv_bf16 | -0.5897 | [-1.8587, +0.6794] |
| PixArt-Σ · pixart_trajectory400 | full_0 against grid_center | -0.6401 | [-2.0094, +0.7293] |
| PixArt-Σ · pixart_trajectory400 | full_0 against terminal_0 | -0.8665 | [-2.2391, +0.5061] |
| PixArt-Σ · pixart_trajectory400 | full_0 against svd32 | -1.3353 | [-3.1728, +0.5021] |
| PixArt-Σ · pixart_trajectory400 | full_0 against svd32_kv_bf16 | -1.2441 | [-3.2431, +0.7548] |
| PixArt-Σ · pixart_secant400 | secant against grid_center | +0.3815 | [-1.0020, +1.7651] |
| PixArt-Σ · pixart_secant400 | secant against full | +1.0216 | [-0.1678, +2.2110] |
| PixArt-Σ · pixart_poll400 | poll against grid_center | +0.1048 | [-2.1171, +2.3267] |
| PixArt-Σ · pixart_poll400 | poll against finite_difference | -0.2767 | [-1.7507, +1.1973] |
| PixArt-Σ · pixart_masked_kv5000 | half_keys_values against svd32 | -0.0226 | [-0.2434, +0.1982] |
| PixArt-Σ · pixart_masked_kv5000 | half_keys_values against svd32_kv_bf16 | +0.0689 | [-0.1654, +0.3032] |
| PixArt-Σ · pixart_masked_kv5000 | svd32 against svd32_kv_bf16 | +0.0915 | [-0.1304, +0.3133] |
| PixArt-Σ · pixart_joint400 | svd32 against grid_center | +0.6953 | [-0.4925, +1.8830] |
| PixArt-Σ · pixart_joint400 | grid_center against svd32 | -0.6953 | [-1.8830, +0.4925] |
| PixArt-Σ · pixart_joint400 | full against svd32 | -1.3353 | [-3.1728, +0.5021] |
| PixArt-Σ · pixart_joint400 | full against grid_center | -0.6401 | [-2.0094, +0.7293] |
| PixArt-Σ · pixart_joint400 | terminal against svd32 | -0.4688 | [-1.7298, +0.7922] |
| PixArt-Σ · pixart_joint400 | terminal against grid_center | +0.2264 | [-0.9164, +1.3693] |
| PixArt-Σ · pixart_joint400 | svd32_kv_bf16 against svd32 | -0.0912 | [-2.3156, +2.1332] |
| PixArt-Σ · pixart_joint400 | svd32_kv_bf16 against grid_center | +0.6041 | [-1.1768, +2.3849] |
| PixArt-Σ · pixart_joint400 | fixed_reference against svd32 | -0.3718 | [-1.9963, +1.2528] |
| PixArt-Σ · pixart_joint400 | fixed_reference against grid_center | +0.3235 | [-0.4880, +1.1350] |
| PixArt-Σ · pixart_joint400 | physical_fd against svd32 | -0.3137 | [-1.9482, +1.3207] |
| PixArt-Σ · pixart_joint400 | physical_fd against grid_center | +0.3815 | [-1.0020, +1.7651] |
| PixArt-Σ · pixart_joint400 | poll against svd32 | -0.5904 | [-3.1523, +1.9714] |
| PixArt-Σ · pixart_joint400 | poll against grid_center | +0.1048 | [-2.1171, +2.3267] |
| PixArt-Σ · pixart_reference_choice400 | terminal_1 against full_0 | +0.9636 | [-0.2573, +2.1844] |
| PixArt-Σ · pixart_reference_choice400 | terminal_1 against svd32 | -0.3718 | [-1.9963, +1.2528] |
| PixArt-Σ · pixart_reference_choice400 | terminal_1 against grid_center | +0.3235 | [-0.4880, +1.1350] |
| FLUX.1-dev · flux_dev_pooled256 | pooled against unit | +1.0449 | [-2.9143, +5.0040] |
| FLUX.1-dev · flux_dev_pooled256 | pooled against unit | +1.0449 | [-2.9143, +5.0040] |

FLUX.1-schnell on 2000 images shares one deployed configuration across paired KID, custom SVD32.

SANA-1.6B on 400 images shares one deployed configuration across masked, centered.

SANA-1.6B on 400 images shares one deployed configuration across parent, selected.

SANA-1.6B on 256 images shares one deployed configuration across FID selection, radius-corrected FID selection.

FLUX.1-schnell on 256 images shares one deployed configuration across paired KID, custom SVD32.

FLUX.1-dev on 256 images shares one deployed configuration across Official NVFP4, Matched FID pick.

## PixArt policies on the same 400 prompts

| Configuration | FID400 | Median s/image | Ten-call range (s) | Speedup vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| SVD32 | 102.2788 | 1.5244 | 1.4921–1.5488 | 1.326× |
| K/V gains (0.5, 0.5) | 101.5835 | 1.5162 | 1.4946–1.5482 | 1.333× |
| FID gradient (20 steps) | 100.9434 | 1.5273 | 1.5082–1.5522 | 1.323× |
| FID gradient (last step) | 101.8099 | 1.5147 | 1.4941–1.5495 | 1.334× |
| BF16 text K/V | 102.1876 | 1.5246 | 1.4888–1.5522 | 1.326× |
| FID pick (2,500 refs) | 101.9070 | 1.5300 | 1.5118–1.5477 | 1.321× |
| FID secant | 101.9650 | 1.5245 | 1.4892–1.5425 | 1.326× |
| Observed endpoint | 101.6883 | 1.5260 | 1.5071–1.5518 | 1.325× |
| BF16 (timing only) | — | 2.0213 | 1.9918–2.0537 | 1.000× |

Quality reuses ordinary images from four completed runs on the same prompts and references. The joint timing session used 27 warmups and 90 synchronized measured calls across all distinct deployments including BF16.

In a separate two-configuration session, the disk-exported 20-step FID-gradient checkpoint took 1.5150 s/image and BF16 took 2.0273 s/image (1.338× speedup over ten interleaved measured calls per model). Its 56 loaded K/V projections and fixed-reduction RGB replay matched the selected checkpoint and archive. [Ordinary inference image](../../pixart/full_export_ordinary_check_v1/ordinary.png)

PixArt-Σ · physical FID140 coordinate search · ordinary FID400 closed at its registered gate and generated zero evaluation images.

PixArt-Σ · physical FID140 coordinate search · final MJHQ5000 closed at its registered gate and generated zero evaluation images.

PixArt-Σ · matched and fixed-reference FID selection · final MJHQ5000 closed at its registered gate and generated zero evaluation images.

Using the same six banks of 100 PixArt generations, 2,500 fixed reference images selected terminal_1 and 100 matched references selected full_0. On 400 independent prompts the former minus the latter was +0.9636 FID with paired 95% sensitivity interval [-0.2573, +2.1844].

PixArt pooled the same 40 fit and 100 search outputs for each eligible checkpoint against 2,500 real images. Prior poll at gains [0.5, 0.375] won training FID140 with 157.6312 and zero new training images.

Across nine FLUX.1-dev settings on 128 training prompts, gains [1.0, 1.0625] scored 165.0263 against 2,500 real images versus 165.0582 for official unit gains. With the 128 matched references the same settings scored 173.5402 and 170.1502. After pooling two disjoint sets of 128 training outputs, gains [1.0, 1.0625] won at FID256 118.1861.

On the separate ordinary FLUX.1-dev panel, the pooled selection scored FID256 133.0264 at 8.4656 s/image with 256 new confirmation images.

Across 200 training images, the best prompt-length rule scored 143.5184 versus 142.9620 for static half-strength K/V, so the policy inherited the existing FID800 (67.2292) and timing (1.5261 s/image).

The adaptive line started from K/V [0.5, 0.375] at FID40 234.7959. On the same 40 training prompts its proposals were [0.5, 0.25] → 238.2479 (rejected), [0.5, 0.3125] → 242.8178 (rejected). The fit selected [0.5, 0.375] at FID40 234.7959, using 80 new training images.

On the fixed-order FID100 panel the policy selected Prior poll at gains [0.5, 0.375] and FID100 170.1780.

The selected policy measured 101.6883 ordinary FID400 and 1.521 s/image (reused verified prior poll co-timing session). The evaluation generated 0 new images. Its checkpoint was identical to Prior poll.

The line-final checkpoint matched Prior poll, prior FID40 endpoint and generated zero FID5000 images.

None of the three physical-update policies passed its registered FID400 and latency gates. The independent FID5000 run recorded n=0 and generated zero images.

The endpoint policy was chosen after inspecting the five FID40 scores. Its observed winner had K/V gains [0.5, 0.375] and FID40 234.7959, against 239.6874 at the center. It reused all fit images. The FID100 acceptance rule and ordinary FID400 comparison were registered before their first measurements. FID100 was 170.1780 for the endpoint, 172.1614 for the center, and 170.8438 for the extrapolated finite-difference choice. The policy selected the measured endpoint. Ordinary FID400 was 101.6883 for the selection, 101.5835 for the center and 101.9650 for the extrapolated choice. The selected model took 1.521 s/image (new endpoint-policy session). This comparison generated 400 new quality images and 30 new timed calls. Compared with Grid center, ΔFID400 was +0.1048 [-2.1171, +2.3267]. Compared with FID secant, ΔFID400 was -0.2767 [-1.7507, +1.1973].

The local K/V output secant and original full STE used the same FID40 loss (239.6874) and 2,500 real training images. Their cosines to the measured physical FID40 central difference were -0.7662 and -0.6525, respectively. The local direction missed the registered cosine criterion. The ordinary FID400 evaluation has n=0.

FLUX.1-dev generated zero final5000 images after the frozen promotion gate. The FID256 difference was +0.0000, and the selected-to-official latency ratio was 1.0000 (limit 1.05). The search selected unit gains.

The pooled FLUX.1-dev choice did not lower FID256 and generated zero final images. Its ordinary FID256 was 133.0264 versus 131.9816 for official NVFP4, with a selected-to-official median latency ratio of 0.9999.

Confirmation measurements pending for FLUX.1-schnell (conditional fresh FID5000), SANA-1.6B (native and fixed-order search), PixArt-Σ (paired 2000-image final-step bias), FLUX.1-dev (gain search), FLUX.1-dev (gain search), FLUX.1-dev (gain search), FLUX.1-dev (gain search), PixArt-Σ (stored-scale activation encoding on independent FID400), FLUX.1-dev (compensated text FF2 scales on conditional FID256), PixArt-Σ (rank-down backend and K/V selection on independent FID400), FLUX.1-schnell (gain search), FLUX.1-schnell (gain search), FLUX.1-schnell (gain search), SANA-1.6B (gain search), SANA-1.6B (gain search), SANA-1.6B (gain search), SANA-1.6B (conditional terminal velocity blend at common MJHQ5000), SANA-1.6B (conditional midpoint history damping at common MJHQ5000), SANA-1.6B (CFG schedule and precision at MJHQ400), SANA-1.6B (terminal velocity blend and precision at MJHQ400), SANA-1.6B (official INT4 versus public NVFP4 at MJHQ400), SANA-1.6B (conditional mask-aware text K/V FID5000), SANA-1.6B (frozen FID, KID and radius selections on 2000 prompts), SANA-1.6B (conditional SANA FID5000), PixArt-Σ (Validation-selected FID step on 800 prompts), PixArt-Σ (conditional ordinary deployment of row-tied scales on 400 fresh prompts), PixArt-Σ (out-of-fold versus training-minimum steps at ordinary FID400), PixArt-Σ (conditional FID5000 for the full-trajectory gradient), PixArt-Σ (pooled FID140 selection and ordinary FID400), FLUX.1-dev (ordinary BF16 FID256 and matched ten-call latency).

PixArt FID400 up projection did not pass the FID160 gate. The study rendered zero FID800 validation triples.

PixArt FID100 microscales did not pass the FID160 gate. The study rendered zero FID800 validation triples.

The PixArt 2,500-real-reference fit did not pass the FID160 gate. It generated zero FID800 images.

Refresh from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/fid_research/plot_fid_latency.py
```
