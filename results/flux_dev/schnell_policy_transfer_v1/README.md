# Transfer of frozen schnell FID-supervised gain decisions to FLUX.1-dev

Reusing the **exact original schnell decisions** on 256 FLUX.1-dev prompts gave a matched-reference image FID of **132.13392**, compared with **131.98156** for fixed unit gain and **133.02644** for fixed high. The comparison directly tests whether the previously selected prompt rows benefit from the same physical gain on dev. The point estimate missed the stronger static dev endpoint by 0.15237 FID. Using the identical fitted coefficients on the target model's actual 512-position text cache changed 80 prompt decisions and gave **131.67521**. The paired uncertainty relative to fixed unit includes zero for both policies.

| Conditioning supplied to frozen policy | Policy | High decisions / 256 | FID vs matched real256 | Δ vs unit [paired t95] | Δ vs high [paired t95] |
| --- | --- | ---: | ---: | --- | --- |
| Fixed | Unit | 0 | 131.98156 | — | — |
| Fixed | High | 256 | 133.02644 | — | — |
| Original schnell text, 256 positions | Expected image FID | 128 | 132.13392 | +0.15237 [−1.76552, +2.07025] | −0.89251 [−2.24816, +0.46314] |
| Original schnell text, 256 positions | Earlier T5 endpoint credit | 135 | 132.19761 | +0.21606 [−2.09465, +2.52677] | −0.82882 [−2.29141, +0.63377] |
| Actual dev text, 512 positions | Expected image FID | 112 | 131.67521 | −0.30634 [−2.66793, +2.05524] | −1.35123 [−3.34663, +0.64418] |
| Actual dev text, 512 positions | Earlier T5 endpoint credit | 119 | 131.82287 | −0.15868 [−2.36548, +2.04812] | −1.20356 [−2.81146, +0.40434] |

With original schnell inputs, expected-FID minus earlier T5 was −0.06369 [−0.81253, +0.68515]. With actual dev inputs it was −0.14766 [−0.79589, +0.50056]. Each comparison uses paired deletes of the same 32 generated prompts and their matched JPEGs in eight groups, seed 20261208. The intervals quantify finite-panel sensitivity conditional on the existing endpoint renders.

## Physical and conditioning identity

Both endpoint pairs scale the pre-existing BF16 rank-32 proj_up in 152 feed-forward groups by either 1 or 1.0625, leaving the 152 attention groups at unit gain. Nunchaku computes the endpoint by multiplying the original proj_up in FP32 then rounding to BF16. The 304 group names and roles correspond across the two transformers; their parameter bytes and denoising schedules differ. The source uses a custom iterative rank-32 native schnell overlay, four steps, guidance 0. The target is the official native dev checkpoint, 50 steps and guidance 3.5. Generation was batch one and 1024 × 1024 in both sources.

All 256 historical prompt strings, IDs, seeds and matched real images correspond. In both transfer variants, each chosen dev PNG was generated with the actual dev embeddings. Only the external gain decision changes. Both frozen source heads evaluate the arithmetic mean of all BF16 text positions in FP64 with their original 4,096 weights and intercept. The expected-FID model chooses high at positive logit, and the earlier cost model chooses high at negative cost. Ties choose unit.

Every source-input decision, and every earlier T5 source cost, reproduced the archived schnell route on this panel. Pooled CLIP tensors matched exactly for 256/256 rows. The leading 256 dev T5 vectors matched their schnell counterparts byte-for-byte on 0/256 rows. Their average absolute coordinate discrepancy was .04172, maximum 8.73438. The full 512-position dev mean also includes 256 additional token positions. Together these input differences changed 80/256 expected-FID and 72/256 older T5 decisions. Neither model was fitted or recalibrated on dev.

## Fixed-reference sensitivity

Both official-dev endpoint archives and matched real features use the original CUDA clean Inception extractor. The independent real2500 archive used the same Inception weight SHA and clean preprocessing on CPU with three threads. This sensitivity fixes the 2,500 real rows and deletes only the common generated prompt groups.

| Policy | FID vs fixed real2500 | Δ vs unit [conditional t95] | Δ vs high [conditional t95] |
| --- | ---: | --- | --- |
| Unit | 118.33263 | — | — |
| High | 119.49929 | — | — |
| Original schnell inputs, expected FID | 118.44175 | +0.10912 [−1.60894, +1.82718] | −1.05754 [−1.95539, −0.15969] |
| Original schnell inputs, earlier T5 | 118.09830 | −0.23433 [−1.86430, +1.39563] | −1.40099 [−2.70568, −0.09630] |
| Actual dev inputs, expected FID | 118.18570 | −0.14692 [−1.58069, +1.28684] | −1.31358 [−3.11923, +0.49207] |
| Actual dev inputs, earlier T5 | 118.37275 | +0.04012 [−1.30373, +1.38397] | −1.12654 [−2.63494, +0.38186] |

The original expected-FID rule's point estimate was above static unit under both references. With actual dev inputs it was below unit under both references, with uncertainty spanning zero each time. This analysis was specified after the target static high gain showed a fit-to-confirmation reversal. The pooled dev decision remains closed. No transferred policy has a measured online latency here. Each new FID uses one complete ordinary generated-image feature vector per prompt from the authenticated dev endpoint PNGs; no new generation was required.

## Reproduction

From the repository root with the registered native PNGs, real JPEGs, Inception archives and conditioning caches:

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python scripts/fid_research/flux_schnell_dev_transfer.py
.venv/bin/python -m unittest test_flux_schnell_dev_transfer
```

The design was written before the transferred route FIDs were evaluated. The result includes the immutable sources, text-word and file hashes, individual decisions and logits, all deleted estimates, and the independent unsquared factor SVD check. [Design](design.md) · [Results](result.json)
