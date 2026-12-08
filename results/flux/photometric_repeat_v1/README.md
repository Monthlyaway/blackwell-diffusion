# Paired FLUX.1-schnell color and contrast on native NVFP4 and BF16 renders

The unit-gain native checkpoint produced higher within-image RGB channel standard deviations than the BF16 teacher on the 128-prompt historical training panel. This direction repeated across disjoint prompt halves and both physical native runs. It also pointed away from the matched real images. The existing higher feed-forward gain moved in the opposite direction on both runs.

## Image and measurement protocol

The panel contains 128 MJHQ prompts, one fixed seed per prompt, and ten categories. All 768 physical files decoded to 1024 × 1024 RGB. The six images per row are the original BF16 PNG, the matched real JPEG, and two independent native renders at each of feed-forward UP gains 1 and 1.0625. The native runs use original Nunchaku FLUX.1-schnell with the custom rank-32 overlay, four steps and batch one. The BF16 source used the Diffusers pipeline. Before decoding, the registration fixed the exact SHA-256 of every source file, prompt/seed pairing, category strata, splits, statistic definitions, and interpretation.

Each channel is the decoded 8-bit code divided by 255. The measurements use all pixels in this display-code domain with equal weight per image. Within-image covariance divides by the pixel count. Endpoint occupancy counts values exactly equal to 0 or 255, which can include legitimate black and white content. The per-image receipt contains mean, six independent covariance entries, standard deviations, endpoint counts and fractions. A second covariance calculation on 18 source images checked the implementation.

| Source | Mean R/G/B | Average within-image SD R/G/B |
| --- | --- | --- |
| BF16 | .46062 / .45259 / .41951 | .24632 / .23852 / .22843 |
| Native unit, run 1 | .46525 / .45082 / .42392 | .25179 / .24337 / .23511 |
| Native unit, run 2 | .46447 / .45055 / .42326 | .25142 / .24265 / .23327 |
| Native high, run 1 | .44590 / .43664 / .40763 | .24433 / .23500 / .22558 |
| Native high, run 2 | .44806 / .43912 / .40946 | .24478 / .23529 / .22673 |
| Real JPEG | .39338 / .36683 / .32936 | .22951 / .21462 / .19879 |

## Repeated contrast shift

Averaged across native unit runs, the excess SD over BF16 was **+.00529 R, +.00449 G, +.00576 B**. The category-stratified paired bootstrap intervals were [.00304, .00757], [.00247, .00650] and [.00356, .00812]. All ten category averages had positive signs in all three channels. The corresponding unit-minus-real differences were +.02210, +.02839 and +.03540. The cosine between the aggregate unit-minus-teacher and unit-minus-real contrast vectors was **.98491**.

For each 64-row training half, the axis was the normalized mean of native unit SD minus BF16 SD, averaged over the two native runs per prompt. Each projection below uses the opposite 64 prompts. Brackets show the central 95% of 4,096 paired prompt bootstrap replicates preserving category counts; the fitted axes were fixed. Positive unit-minus-real projections indicate that a sufficiently small movement towards the teacher along the fitted axis would reduce this aggregate projected SD discrepancy.

| Held rows | Unit 1 − BF16 | Unit 2 − BF16 | Unit 2 − Unit 1 | Average unit − real |
| --- | --- | --- | --- | --- |
| Half 1 (primary) | +.00866 [.00414, .01361] | +.00837 [.00380, .01338] | −.00029 [−.00267, .00218] | +.05959 [.03055, .09023] |
| Half 0 (reverse) | +.01066 [.00664, .01537] | +.00749 [.00323, .01213] | −.00317 [−.00573, −.00073] | +.03802 [.01190, .06308] |

Across all four held native-versus-teacher comparisons, the smallest effect after omitting any single category was +.00633. Axes trained using only run 1 on one half also gave positive results when applied to run 2 on the other half, and vice versa. Both high-minus-unit runs reduced the projected SD on both held halves (primary −.01775, −.01562; reverse −.01124, −.00769). This is a physical response of an existing checkpoint intervention. The direction supported for a future FID experiment is reducing the unit model's within-image RGB standard deviations. Its FID effect and a suitable physical parameterization remain unmeasured.

The three-channel within-prompt RMS L2 contrast differences were .02536 and .02472 for native unit versus BF16 and .01469 between unit repeats. The runs' population mean bias vectors had cosine .99394; the mean per-prompt cosine was .68675. The same BF16 image contributes to both differences. Only one teacher realization is available, and the generation backend differs between BF16 and native runs, so the comparison identifies a deployment-associated shift without isolating an intrinsic 4-bit quantization effect.

## Mean color and code endpoints

Average unit-minus-BF16 RGB means were +.00425, −.00191 and +.00408. The native runs' aggregate teacher-bias cosine was .99568, yet the cosine between the aggregate teacher and real bias vectors was only .58797. On held half 1 the native unit projections were +.00579 and +.00443; on held half 0 they were +.00410 and +.00457, with corresponding intervals [−.00137, .00993] and [−.00017, .00957]. Mean color did not pass the registered two-half uncertainty criterion. A scalar brightness correction would also conflate the opposite-signed green and red/blue mean changes.

For the average unit run relative to BF16, the exact-zero occupancy differences were −.00078, −.00151 and −.00339, and the exact-255 differences were −.00053, −.00159 and −.00276. Relative to real JPEGs, the exact-255 differences were much larger at +.06045, +.05201 and +.05919. The observed excess over real white-end occupancy was also present in the BF16 images. Endpoint occupancy is affected by the image contents, generation and source encoding.

## Reproduction

Prerequisite files are the original registered physical sources and receipts. From the repository root:

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python scripts/fid_research/flux_photometry.py register
.venv/bin/python scripts/fid_research/flux_photometry.py extract
.venv/bin/python scripts/fid_research/flux_photometry.py analyse
.venv/bin/python -m unittest test_flux_photometry test_flux_photometry_stats
```

The study consumed only historical training renders and matched real JPEGs. No image transform, model change, new generation, latency or image FID was evaluated. Bootstrap intervals describe these prompts and renders, pointwise and conditional on the categories; categories with as few as seven prompts limit subgroup precision.
