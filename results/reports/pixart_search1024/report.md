# Measured search results

Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.

| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| i3_output_mse | 32 | 1.06603 | 29.2209 | 0.3127 | 1.4922 |
| svd_iter_r32 | 32 | 1.06351 | 28.8456 | 0.2933 | 1.4845 |
| i4_group4 | 32 | 1.05729 | 28.2195 | 0.3030 | 3.3646 |
| i4_group | 32 | 1.04861 | 28.5173 | 0.2973 | 3.3675 |
| svd_iter_r32+gptq | 32 | 1.03807 | 28.7652 | 0.3234 | 1.4814 |
| i4_group64 | 32 | 1.03801 | 28.8861 | 0.3078 | 3.3540 |
| i4_tensor | 32 | 1.03496 | 29.1400 | 0.3138 | 3.2933 |
| i4_token | 32 | 1.03137 | 28.5448 | 0.2992 | 3.3746 |
| bf16 | 32 | 1.02858 | 28.5851 | 0.0000 | 1.9980 |
| i3_four_over_six | 32 | 1.02629 | 29.1205 | 0.3079 | 1.4781 |
| i3_weight_mse | 32 | 1.01957 | 28.6075 | 0.2961 | 1.4827 |
| i1_activation | 32 | 1.01136 | 28.7854 | 0.3185 | 1.4817 |
| i1_combined | 32 | 0.98171 | 28.8982 | 0.3084 | 1.4879 |
| i1_error | 32 | 0.97766 | 28.6732 | 0.2983 | 1.4880 |
| naive | 32 | 0.86123 | 28.6522 | 0.5044 | 1.4568 |
| naive_unsmoothed | 32 | 0.79795 | 28.4194 | 0.5782 | 1.4569 |
| naive_gptq | 32 | 0.78154 | 28.1374 | 0.5252 | 1.4623 |
| i2_ridge | 32 | -0.89169 | 22.9809 | 0.6996 | 1.4883 |

## Paired ImageReward differences

| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |
| --- | --- | ---: | --- | ---: | --- |
| i3_output_mse | svd_iter_r32 | +0.00252 | [-0.06094, +0.07158] | 50.0% | none |
| i3_output_mse | svd_iter_r32+gptq | +0.02796 | [-0.06152, +0.13992] | 50.0% | none |
| svd_iter_r32 | svd_iter_r32 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| svd_iter_r32 | svd_iter_r32+gptq | +0.02544 | [-0.04590, +0.11269] | 53.1% | none |
| i4_group4 | svd_iter_r32 | -0.00621 | [-0.07095, +0.05983] | 46.9% | none |
| i4_group4 | svd_iter_r32+gptq | +0.01923 | [-0.07794, +0.12939] | 53.1% | none |
| i4_group | svd_iter_r32 | -0.01490 | [-0.07504, +0.04444] | 50.0% | none |
| i4_group | svd_iter_r32+gptq | +0.01054 | [-0.07692, +0.11497] | 53.1% | none |
| svd_iter_r32+gptq | svd_iter_r32 | -0.02544 | [-0.11269, +0.04590] | 46.9% | none |
| svd_iter_r32+gptq | svd_iter_r32+gptq | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| i4_group64 | svd_iter_r32 | -0.02550 | [-0.15733, +0.06955] | 53.1% | none |
| i4_group64 | svd_iter_r32+gptq | -0.00006 | [-0.07323, +0.06726] | 59.4% | none |
| i4_tensor | svd_iter_r32 | -0.02855 | [-0.10076, +0.04065] | 53.1% | none |
| i4_tensor | svd_iter_r32+gptq | -0.00311 | [-0.07479, +0.06264] | 59.4% | none |
| i4_token | svd_iter_r32 | -0.03214 | [-0.14154, +0.07389] | 40.6% | none |
| i4_token | svd_iter_r32+gptq | -0.00670 | [-0.14549, +0.13493] | 43.8% | none |
| bf16 | svd_iter_r32 | -0.03493 | [-0.09536, +0.02077] | 43.8% | none |
| bf16 | svd_iter_r32+gptq | -0.00949 | [-0.06680, +0.05531] | 53.1% | none |
| i3_four_over_six | svd_iter_r32 | -0.03722 | [-0.09938, +0.02377] | 40.6% | none |
| i3_four_over_six | svd_iter_r32+gptq | -0.01178 | [-0.09327, +0.07894] | 46.9% | none |
| i3_weight_mse | svd_iter_r32 | -0.04394 | [-0.11641, +0.02227] | 50.0% | none |
| i3_weight_mse | svd_iter_r32+gptq | -0.01850 | [-0.11766, +0.09343] | 53.1% | none |
| i1_activation | svd_iter_r32 | -0.05215 | [-0.13131, +0.01974] | 40.6% | none |
| i1_activation | svd_iter_r32+gptq | -0.02671 | [-0.11450, +0.07176] | 43.8% | none |
| i1_combined | svd_iter_r32 | -0.08180 | [-0.15594, -0.01249] | 43.8% | none |
| i1_combined | svd_iter_r32+gptq | -0.05636 | [-0.14340, +0.04740] | 25.0% | none |
| i1_error | svd_iter_r32 | -0.08584 | [-0.27851, +0.04564] | 40.6% | none |
| i1_error | svd_iter_r32+gptq | -0.06040 | [-0.18821, +0.04353] | 56.2% | none |
| naive | svd_iter_r32 | -0.20228 | [-0.32587, -0.07974] | 31.2% | none |
| naive | svd_iter_r32+gptq | -0.17684 | [-0.31928, -0.02177] | 31.2% | none |
| naive_unsmoothed | svd_iter_r32 | -0.26556 | [-0.45581, -0.08320] | 25.0% | none |
| naive_unsmoothed | svd_iter_r32+gptq | -0.24012 | [-0.45854, -0.03078] | 34.4% | none |
| naive_gptq | svd_iter_r32 | -0.28197 | [-0.42190, -0.14792] | 28.1% | none |
| naive_gptq | svd_iter_r32+gptq | -0.25653 | [-0.41435, -0.09556] | 21.9% | none |
| i2_ridge | svd_iter_r32 | -1.95520 | [-2.32454, -1.60013] | 0.0% | none |
| i2_ridge | svd_iter_r32+gptq | -1.92976 | [-2.28824, -1.58088] | 0.0% | none |

Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.

