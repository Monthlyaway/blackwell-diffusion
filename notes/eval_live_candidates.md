# Live expansion shortlist (provisional)

Descriptive recommendations from verified search32 results only. Current top-two new configurations plus the matched native baseline merit independent128 confirmation. This ranking does not claim significant improvement and does not freeze the final candidates while expected runs remain missing.

The fresh first128/256 pool is artifacts/data/search_confirm256.json; it excludes the entire old search128, calibration128 and official test5000. Use BF16 alongside the native control. Current scores and intervals cannot substitute for fresh confirmation.

## pixart

| Candidate | ImageReward | Median seconds | Paired IR difference vs svd_iter_r32 (95% CI) |
| --- | ---: | ---: | --- |
| svd_iter_r32 | 1.06351 | 1.4845 | +0.00000 [+0.00000, +0.00000] |
| i3_output_mse | 1.06603 | 1.4922 | +0.00252 [-0.06094, +0.07158] |
| i4_group4 | 1.05729 | 3.3646 | -0.00621 [-0.07095, +0.05983] |

Still missing measured image scores: i4_group64, i5_magnitude, i5_temporal, i5_correlation, i6_spatial, svd_iter_r16, svd_iter_r8, i2_mixed_selected, i7_static_mse_mix, i7_combined_ff, i7_combined_outputs, i7_ridge_kv.

Candidates slower than BF16 in the measured pipeline: i4_group4, i4_group, i4_tensor, i4_token. Keep their quality evidence, but do not describe them as an inference speedup.

## flux

| Candidate | ImageReward | Median seconds | Paired IR difference vs official_native_v2 (95% CI) |
| --- | ---: | ---: | --- |
| official_native_v2 | 1.09046 | 0.7544 | +0.00000 [+0.00000, +0.00000] |

Still missing measured image scores: custom_svd_iter_r32, custom_i1_combined, custom_i3_output_mse.

## sana

| Candidate | ImageReward | Median seconds | Paired IR difference vs svd_iter_r32 (95% CI) |
| --- | ---: | ---: | --- |

Still missing measured image scores: naive, svd_iter_r32, i1_combined, i3_output_mse.

## Formal test readiness

All5000 official reference JPEGs fully decoded and all local evaluation asset hashes verified. Test embeddings remain a root-owned GPU prerequisite; final_readiness.json recorded0/5000 cached for each model. Freeze configurations before test generation. No held-out score participates here.
