# Measured search results

Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.

| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| official_native_v2 | 32 | 1.09046 | 28.9342 | 0.2155 | 0.7544 |
| bf16 | 32 | 1.06609 | 28.5277 | 0.0000 | 1.8777 |

## Paired ImageReward differences

| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |
| --- | --- | ---: | --- | ---: | --- |
| official_native_v2 | official_native_v2 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| bf16 | official_native_v2 | -0.02437 | [-0.10403, +0.03850] | 59.4% | none |

Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.

