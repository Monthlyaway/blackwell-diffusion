# Measured search results

Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.

| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| i2_discrete_ff_out | 32 | 1.07014 | 28.9432 | 0.3019 | 1.4955 |
| i3_output_mse | 32 | 1.06603 | 29.2209 | 0.3127 | 1.4922 |
| svd_iter_r32 | 32 | 1.06351 | 28.8456 | 0.2933 | 1.4845 |
| i2_mixed_selected | 32 | 1.06214 | 28.7603 | 0.3086 | 1.4857 |
| i7_combined_ff | 32 | 1.06163 | 29.0642 | 0.3043 | 1.4888 |
| i2_discrete_probe_v1 | 32 | 1.05781 | 29.0259 | 0.2932 | 1.4865 |
| i2_discrete_mixed | 32 | 1.05734 | 28.9703 | 0.2964 | 1.4930 |
| i4_group4 | 32 | 1.05729 | 28.2195 | 0.3030 | 3.3646 |
| i7_static_mse_mix | 32 | 1.05675 | 28.7803 | 0.3161 | 1.4862 |
| i4_group | 32 | 1.04861 | 28.5173 | 0.2973 | 3.3675 |
| i3_global_phase_1p25 | 32 | 1.04178 | 29.0284 | 0.2933 | 1.4890 |
| svd_iter_r32+gptq | 32 | 1.03807 | 28.7652 | 0.3234 | 1.4814 |
| i4_group64 | 32 | 1.03801 | 28.8861 | 0.3078 | 3.3540 |
| i3_global_phase_1p75 | 32 | 1.03692 | 28.8032 | 0.2956 | 1.4835 |
| i5_correlation | 32 | 1.03564 | 28.9807 | 0.2928 | 1.8535 |
| i4_tensor | 32 | 1.03496 | 29.1400 | 0.3138 | 3.2933 |
| i6_spatial | 32 | 1.03357 | 29.0871 | 0.3094 | 34.0861 |
| i4_token | 32 | 1.03137 | 28.5448 | 0.2992 | 3.3746 |
| i5_temporal | 32 | 1.02897 | 28.6762 | 0.3074 | 1.8491 |
| bf16 | 32 | 1.02858 | 28.5851 | 0.0000 | 1.9980 |
| i3_four_over_six | 32 | 1.02629 | 29.1205 | 0.3079 | 1.4781 |
| i3_global_phase_1p125 | 32 | 1.02155 | 28.8392 | 0.2890 | 1.4751 |
| i3_weight_mse | 32 | 1.01957 | 28.6075 | 0.2961 | 1.4827 |
| i7_combined_outputs | 32 | 1.01814 | 28.5767 | 0.3004 | 1.4908 |
| i4_token_text_kv | 32 | 1.01147 | 28.7352 | 0.2923 | 1.5410 |
| i1_activation | 32 | 1.01136 | 28.7854 | 0.3185 | 1.4817 |
| i7_mixed_best | 32 | 1.01129 | 28.8606 | 0.2945 | 1.4870 |
| i2_discrete_text_kv | 32 | 1.00791 | 28.7205 | 0.3001 | 1.4911 |
| i5_joint_exact_v2 | 32 | 1.00668 | 28.7979 | 0.3269 | 1.8283 |
| i3_reference_mixed_selected | 32 | 1.00614 | 28.9963 | 0.3067 | 1.4906 |
| i7_ridge_kv | 32 | 1.00135 | 28.6541 | 0.2853 | 1.4866 |
| i5_joint_output | 32 | 0.99686 | 28.6793 | 0.3264 | 1.8508 |
| i3_global_phase_1p5 | 32 | 0.99348 | 28.4640 | 0.3052 | 1.4931 |
| svd_iter_r16 | 32 | 0.98791 | 28.7682 | 0.3440 | 1.4605 |
| svd_iter_r8 | 32 | 0.98438 | 28.9367 | 0.3720 | 1.4597 |
| i1_combined | 32 | 0.98171 | 28.8982 | 0.3084 | 1.4879 |
| i5_magnitude | 32 | 0.97830 | 28.5377 | 0.3294 | 1.8548 |
| i1_error | 32 | 0.97766 | 28.6732 | 0.2983 | 1.4880 |
| i3_mixed_selected | 32 | 0.97188 | 28.5828 | 0.2980 | 1.4989 |
| naive | 32 | 0.86123 | 28.6522 | 0.5044 | 1.4568 |
| naive_unsmoothed | 32 | 0.79795 | 28.4194 | 0.5782 | 1.4569 |
| naive_gptq | 32 | 0.78154 | 28.1374 | 0.5252 | 1.4623 |
| i2_ridge | 32 | -0.89169 | 22.9809 | 0.6996 | 1.4883 |

## Paired ImageReward differences

| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |
| --- | --- | ---: | --- | ---: | --- |
| i2_discrete_ff_out | svd_iter_r32 | +0.00664 | [-0.03539, +0.04766] | 59.4% | none |
| i2_discrete_ff_out | svd_iter_r32+gptq | +0.03208 | [-0.04714, +0.13485] | 56.2% | none |
| i3_output_mse | svd_iter_r32 | +0.00252 | [-0.06094, +0.07158] | 50.0% | none |
| i3_output_mse | svd_iter_r32+gptq | +0.02796 | [-0.06152, +0.13992] | 50.0% | none |
| svd_iter_r32 | svd_iter_r32 | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| svd_iter_r32 | svd_iter_r32+gptq | +0.02544 | [-0.04590, +0.11269] | 53.1% | none |
| i2_mixed_selected | svd_iter_r32 | -0.00137 | [-0.05804, +0.05539] | 46.9% | none |
| i2_mixed_selected | svd_iter_r32+gptq | +0.02407 | [-0.06523, +0.13175] | 46.9% | none |
| i7_combined_ff | svd_iter_r32 | -0.00187 | [-0.06115, +0.06740] | 40.6% | none |
| i7_combined_ff | svd_iter_r32+gptq | +0.02357 | [-0.05935, +0.12139] | 50.0% | none |
| i2_discrete_probe_v1 | svd_iter_r32 | -0.00570 | [-0.05165, +0.03958] | 56.2% | none |
| i2_discrete_probe_v1 | svd_iter_r32+gptq | +0.01974 | [-0.06144, +0.12255] | 43.8% | none |
| i2_discrete_mixed | svd_iter_r32 | -0.00617 | [-0.05762, +0.04182] | 46.9% | none |
| i2_discrete_mixed | svd_iter_r32+gptq | +0.01928 | [-0.05796, +0.12410] | 50.0% | none |
| i4_group4 | svd_iter_r32 | -0.00621 | [-0.07095, +0.05983] | 46.9% | none |
| i4_group4 | svd_iter_r32+gptq | +0.01923 | [-0.07794, +0.12939] | 53.1% | none |
| i7_static_mse_mix | svd_iter_r32 | -0.00675 | [-0.06797, +0.05252] | 50.0% | none |
| i7_static_mse_mix | svd_iter_r32+gptq | +0.01869 | [-0.06772, +0.12249] | 50.0% | none |
| i4_group | svd_iter_r32 | -0.01490 | [-0.07504, +0.04444] | 50.0% | none |
| i4_group | svd_iter_r32+gptq | +0.01054 | [-0.07692, +0.11497] | 53.1% | none |
| i3_global_phase_1p25 | svd_iter_r32 | -0.02172 | [-0.09015, +0.04403] | 53.1% | none |
| i3_global_phase_1p25 | svd_iter_r32+gptq | +0.00372 | [-0.04355, +0.05297] | 53.1% | none |
| svd_iter_r32+gptq | svd_iter_r32 | -0.02544 | [-0.11269, +0.04590] | 46.9% | none |
| svd_iter_r32+gptq | svd_iter_r32+gptq | +0.00000 | [+0.00000, +0.00000] | 0.0% | none |
| i4_group64 | svd_iter_r32 | -0.02550 | [-0.15733, +0.06955] | 53.1% | none |
| i4_group64 | svd_iter_r32+gptq | -0.00006 | [-0.07323, +0.06726] | 59.4% | none |
| i3_global_phase_1p75 | svd_iter_r32 | -0.02659 | [-0.10414, +0.04703] | 50.0% | none |
| i3_global_phase_1p75 | svd_iter_r32+gptq | -0.00115 | [-0.09858, +0.10678] | 59.4% | none |
| i5_correlation | svd_iter_r32 | -0.02787 | [-0.11058, +0.04782] | 50.0% | none |
| i5_correlation | svd_iter_r32+gptq | -0.00243 | [-0.10428, +0.10731] | 46.9% | none |
| i4_tensor | svd_iter_r32 | -0.02855 | [-0.10076, +0.04065] | 53.1% | none |
| i4_tensor | svd_iter_r32+gptq | -0.00311 | [-0.07479, +0.06264] | 59.4% | none |
| i6_spatial | svd_iter_r32 | -0.02994 | [-0.08331, +0.02680] | 31.2% | none |
| i6_spatial | svd_iter_r32+gptq | -0.00450 | [-0.09099, +0.09872] | 37.5% | none |
| i4_token | svd_iter_r32 | -0.03214 | [-0.14154, +0.07389] | 40.6% | none |
| i4_token | svd_iter_r32+gptq | -0.00670 | [-0.14549, +0.13493] | 43.8% | none |
| i5_temporal | svd_iter_r32 | -0.03453 | [-0.12846, +0.06231] | 46.9% | none |
| i5_temporal | svd_iter_r32+gptq | -0.00909 | [-0.09641, +0.08028] | 46.9% | none |
| bf16 | svd_iter_r32 | -0.03493 | [-0.09536, +0.02077] | 43.8% | none |
| bf16 | svd_iter_r32+gptq | -0.00949 | [-0.06680, +0.05531] | 53.1% | none |
| i3_four_over_six | svd_iter_r32 | -0.03722 | [-0.09938, +0.02377] | 40.6% | none |
| i3_four_over_six | svd_iter_r32+gptq | -0.01178 | [-0.09327, +0.07894] | 46.9% | none |
| i3_global_phase_1p125 | svd_iter_r32 | -0.04196 | [-0.10882, +0.02296] | 50.0% | none |
| i3_global_phase_1p125 | svd_iter_r32+gptq | -0.01652 | [-0.10876, +0.09283] | 46.9% | none |
| i3_weight_mse | svd_iter_r32 | -0.04394 | [-0.11641, +0.02227] | 50.0% | none |
| i3_weight_mse | svd_iter_r32+gptq | -0.01850 | [-0.11766, +0.09343] | 53.1% | none |
| i7_combined_outputs | svd_iter_r32 | -0.04537 | [-0.10656, +0.01422] | 43.8% | none |
| i7_combined_outputs | svd_iter_r32+gptq | -0.01993 | [-0.09444, +0.06879] | 40.6% | none |
| i4_token_text_kv | svd_iter_r32 | -0.05204 | [-0.13687, +0.02543] | 53.1% | none |
| i4_token_text_kv | svd_iter_r32+gptq | -0.02660 | [-0.09720, +0.04026] | 43.8% | none |
| i1_activation | svd_iter_r32 | -0.05215 | [-0.13131, +0.01974] | 40.6% | none |
| i1_activation | svd_iter_r32+gptq | -0.02671 | [-0.11450, +0.07176] | 43.8% | none |
| i7_mixed_best | svd_iter_r32 | -0.05222 | [-0.10450, -0.00165] | 37.5% | none |
| i7_mixed_best | svd_iter_r32+gptq | -0.02678 | [-0.10852, +0.07841] | 34.4% | none |
| i2_discrete_text_kv | svd_iter_r32 | -0.05559 | [-0.13993, +0.01980] | 40.6% | none |
| i2_discrete_text_kv | svd_iter_r32+gptq | -0.03015 | [-0.09712, +0.03824] | 37.5% | none |
| i5_joint_exact_v2 | svd_iter_r32 | -0.05683 | [-0.14948, +0.03383] | 59.4% | none |
| i5_joint_exact_v2 | svd_iter_r32+gptq | -0.03139 | [-0.13849, +0.08517] | 40.6% | none |
| i3_reference_mixed_selected | svd_iter_r32 | -0.05737 | [-0.13915, +0.02467] | 46.9% | none |
| i3_reference_mixed_selected | svd_iter_r32+gptq | -0.03193 | [-0.12440, +0.07230] | 50.0% | none |
| i7_ridge_kv | svd_iter_r32 | -0.06216 | [-0.14709, +0.00441] | 53.1% | none |
| i7_ridge_kv | svd_iter_r32+gptq | -0.03672 | [-0.10266, +0.02366] | 50.0% | none |
| i5_joint_output | svd_iter_r32 | -0.06665 | [-0.15191, +0.01617] | 46.9% | none |
| i5_joint_output | svd_iter_r32+gptq | -0.04121 | [-0.14098, +0.07514] | 46.9% | none |
| i3_global_phase_1p5 | svd_iter_r32 | -0.07003 | [-0.25940, +0.06138] | 53.1% | none |
| i3_global_phase_1p5 | svd_iter_r32+gptq | -0.04459 | [-0.17019, +0.05654] | 50.0% | none |
| svd_iter_r16 | svd_iter_r32 | -0.07560 | [-0.16181, +0.00580] | 43.8% | none |
| svd_iter_r16 | svd_iter_r32+gptq | -0.05016 | [-0.14289, +0.05184] | 43.8% | none |
| svd_iter_r8 | svd_iter_r32 | -0.07913 | [-0.16087, -0.00110] | 43.8% | none |
| svd_iter_r8 | svd_iter_r32+gptq | -0.05369 | [-0.15554, +0.06593] | 46.9% | none |
| i1_combined | svd_iter_r32 | -0.08180 | [-0.15594, -0.01249] | 43.8% | none |
| i1_combined | svd_iter_r32+gptq | -0.05636 | [-0.14340, +0.04740] | 25.0% | none |
| i5_magnitude | svd_iter_r32 | -0.08521 | [-0.17259, +0.00635] | 43.8% | none |
| i5_magnitude | svd_iter_r32+gptq | -0.05977 | [-0.16042, +0.05754] | 34.4% | none |
| i1_error | svd_iter_r32 | -0.08584 | [-0.27851, +0.04564] | 40.6% | none |
| i1_error | svd_iter_r32+gptq | -0.06040 | [-0.18821, +0.04353] | 56.2% | none |
| i3_mixed_selected | svd_iter_r32 | -0.09162 | [-0.19867, -0.00278] | 53.1% | none |
| i3_mixed_selected | svd_iter_r32+gptq | -0.06618 | [-0.19644, +0.06550] | 40.6% | none |
| naive | svd_iter_r32 | -0.20228 | [-0.32587, -0.07974] | 31.2% | none |
| naive | svd_iter_r32+gptq | -0.17684 | [-0.31928, -0.02177] | 31.2% | none |
| naive_unsmoothed | svd_iter_r32 | -0.26556 | [-0.45581, -0.08320] | 25.0% | none |
| naive_unsmoothed | svd_iter_r32+gptq | -0.24012 | [-0.45854, -0.03078] | 34.4% | none |
| naive_gptq | svd_iter_r32 | -0.28197 | [-0.42190, -0.14792] | 28.1% | none |
| naive_gptq | svd_iter_r32+gptq | -0.25653 | [-0.41435, -0.09556] | 21.9% | none |
| i2_ridge | svd_iter_r32 | -1.95520 | [-2.32454, -1.60013] | 0.0% | none |
| i2_ridge | svd_iter_r32+gptq | -1.92976 | [-2.28824, -1.58088] | 0.0% | none |

Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.

