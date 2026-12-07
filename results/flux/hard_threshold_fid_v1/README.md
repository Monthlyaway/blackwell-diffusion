# Calibrating a FLUX.1-schnell decision threshold with two measured image FIDs

The frozen six-component projected-T5 policy chooses either unit gain or 1.0625 feed-forward UP gain on the custom rank-32 Nunchaku checkpoint. Prior work optimized the expected FID of a stochastic routing policy, then used a positive logit to select the higher gain at deployment. This experiment optimized the deployed scalar threshold directly. Each objective evaluation computed two image FIDs, each on one complete selection of ordinary native PNG features from a separate physical run, against the same 2,500 real images. Threshold selection minimized their arithmetic mean. Optimization kept all slope, input, and checkpoint parameters fixed.

## Training and nested sensitivity

All 129 attainable routing patterns for the 128 original out-of-fold margins were evaluated. The winning interval was [−0.6190990992771539, −0.5977559833865040). The frozen strict comparison uses the greatest representable FP64 value below the upper endpoint, −0.5977559833865042. Moving from zero to this value changed 12 of the original 128 out-of-fold decisions from unit to high.

| Routing on 128 training prompts | Native run 1 FID | Native run 2 FID | Mean | High routes |
| --- | ---: | ---: | ---: | ---: |
| Original out-of-fold slope, threshold zero | 169.83060 | 170.89656 | 170.36358 | 54 |
| Threshold selected and evaluated on those margins | 169.10255 | 170.66712 | 169.88484 | 66 |
| Fully nested threshold evaluation | 171.38480 | 171.21871 | 171.30175 | 72 |

Within each of the four outer splits, each 64-row inner fit recomputed the input PCA, warm-start endpoint FID credits and expected-FID slope from its two training groups in native run 1. Predictions for the complementary 32 rows supplied the inner held-out margins. Threshold calibration used the two independent native runs for all 96 outer-training rows. The previously frozen outer slope made decisions for the 32 outer-validation rows using that fold's threshold. Pooling these physical image choices permits one FID per native run. All nested and original route scores agree with an independent unsquared factor SVD to within 5e−13.

The four inner calibrations chose thresholds −3.6985, +4.4504, −6.1554 and +0.0847, routing 31, 0, 32 and 9 of the outer 32 rows to high. Nested evaluation increased mean FID by 0.93817 relative to zero and by 1.41692 relative to tuning and evaluating on the same margins. These differences also reflect the smaller inner training sets and transfer of thresholds among raw margin scales.

At the full 128-row refit, raw margin standard deviation was 3.698 compared with 3.553 on the cross-fitted margins. Spearman correlation was 0.835, and the two margin sets disagreed on 16 of 128 decisions at the selected threshold (60 vs 66 high). On the full-fit margin, moving from zero to the selected threshold also increased the two training-bank FIDs, from 166.98459 and 170.17549 to 167.44573 and 170.83389. These full-fit comparisons reuse images that contributed to the original slope.

## Historical development panels

Each image FID below uses the corresponding matched real JPEGs. Both panels are disjoint from training and from each other. The wider research program had already used them for development. The decision threshold was frozen before applying it to either panel.

| Frozen gain rule | Primary 128 FID | Secondary 256 FID |
| --- | ---: | ---: |
| Static unit | 177.92695 | 135.13127 |
| Static high | 173.92103 | 134.68229 |
| Earlier T5 endpoint-credit policy | 173.75427 | 134.56960 |
| Expected-FID policy, threshold zero | 174.05576 | **134.16409** |
| Expected-FID policy, calibrated threshold | **173.67684** | 134.30475 |

The threshold changed 5/128 primary decisions and 15/256 secondary decisions. Its paired FID changes versus zero were −0.37893 on the primary panel and +0.14066 on the secondary panel. Eight matched delete groups gave approximate t95 ranges [−1.06583, +0.30798] and [−0.58698, +0.86830] respectively. These are finite-panel sensitivities conditional on the measured renders. The two panels give opposing directions and the nested experiment shows substantial threshold instability. Every FID above reuses measured image features. This experiment added zero GPU calls and has no new latency measurement. The prospective 2,000-image study still evaluates its original frozen policy.

## Reproduction

From the repository root, with the registered donor images, feature caches, and checkpoints available, run the following.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python scripts/fid_research/flux_hard_threshold.py register
.venv/bin/python scripts/fid_research/flux_hard_threshold.py fit
.venv/bin/python scripts/fid_research/flux_hard_threshold_nested.py
.venv/bin/python scripts/fid_research/flux_hard_threshold.py development
.venv/bin/python -m unittest test_flux_hard_threshold test_flux_hard_threshold_nested test_flux_repeat_expected_fid test_flux_policy_rb_math
```

The registration binds the physical source receipts, earlier selection, and fitting implementation. The selection stores every threshold interval, objective and decision mask. The nested receipt contains the 12 fit splits, seeds, margins, and separate physical FIDs. The development receipt stores signed masks and all paired comparisons.
