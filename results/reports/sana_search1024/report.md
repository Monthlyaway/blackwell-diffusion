# Measured search results

Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.

| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| i3_output_mse | 32 | 1.37450 | 29.3340 | 0.2171 | 0.8553 |
| bf16 | 32 | 1.37232 | 29.5877 | 0.0000 | 1.1675 |
| naive | 32 | 1.34875 | 29.5704 | 0.1960 | 0.8458 |
| svd_iter_r32 | 32 | 1.29968 | 29.4602 | 0.1929 | 0.8597 |
| i1_combined | 32 | 1.27387 | 29.4263 | 0.2124 | 0.8591 |

## Paired ImageReward differences

| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |
| --- | --- | ---: | --- | ---: | --- |
| i3_output_mse | svd_iter_r32 | +0.07482 | [+0.01291, +0.15691] | 62.5% | none |
| i3_output_mse | naive | +0.02575 | [-0.02824, +0.07779] | 65.6% | none |
| bf16 | svd_iter_r32 | +0.07264 | [+0.00557, +0.15811] | 62.5% | none |
| bf16 | naive | +0.02357 | [-0.02629, +0.07205] | 65.6% | none |
| naive | svd_iter_r32 | +0.04907 | [-0.01757, +0.13222] | 59.4% | none |
| naive | naive | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| svd_iter_r32 | svd_iter_r32 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| svd_iter_r32 | naive | -0.04907 | [-0.13222, +0.01757] | 40.6% | none |
| i1_combined | svd_iter_r32 | -0.02581 | [-0.09667, +0.05926] | 46.9% | none |
| i1_combined | naive | -0.07488 | [-0.13866, -0.01973] | 31.2% | none |

Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.

