# Measured search results

Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.

| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| official_native_v2 | 32 | 1.09046 | 28.9342 | 0.2155 | 0.7544 |
| custom_i1_combined | 32 | 1.07352 | 28.7436 | 0.2410 | 0.7444 |
| custom_i3_output_mse | 32 | 1.07139 | 28.7305 | 0.2455 | 0.7403 |
| custom_svd_iter_r32 | 32 | 1.07044 | 28.8335 | 0.2307 | 0.7431 |
| bf16 | 32 | 1.06609 | 28.5277 | 0.0000 | 1.8777 |

## Paired ImageReward differences

| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |
| --- | --- | ---: | --- | ---: | --- |
| official_native_v2 | custom_svd_iter_r32 | +0.02002 | [-0.03670, +0.08244] | 43.8% | none |
| official_native_v2 | official_native_v2 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| custom_i1_combined | custom_svd_iter_r32 | +0.00308 | [-0.04753, +0.05662] | 50.0% | none |
| custom_i1_combined | official_native_v2 | -0.01695 | [-0.08546, +0.05292] | 46.9% | none |
| custom_i3_output_mse | custom_svd_iter_r32 | +0.00095 | [-0.07921, +0.09329] | 46.9% | none |
| custom_i3_output_mse | official_native_v2 | -0.01907 | [-0.09510, +0.06751] | 43.8% | none |
| custom_svd_iter_r32 | custom_svd_iter_r32 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| custom_svd_iter_r32 | official_native_v2 | -0.02002 | [-0.08244, +0.03670] | 56.2% | none |
| bf16 | custom_svd_iter_r32 | -0.00434 | [-0.05870, +0.04721] | 53.1% | none |
| bf16 | official_native_v2 | -0.02437 | [-0.10403, +0.03850] | 59.4% | none |

Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.

