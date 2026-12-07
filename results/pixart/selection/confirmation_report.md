# Search128 confirmation

| Method | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| i7_combined_ff | 1.06163 | 0.96393 | 0.93136 | +0.02168 |
| i3_output_mse | 1.06603 | 0.95613 | 0.91950 | +0.00982 |
| i2_discrete_mixed | 1.05734 | 0.94969 | 0.91380 | +0.00412 |
| svd_iter_r32 | 1.06351 | 0.94814 | 0.90968 | +0.00000 |
| i2_discrete_ff_out | 1.07014 | 0.94396 | 0.90190 | -0.00779 |
| i2_mixed_selected | 1.06214 | 0.94024 | 0.89960 | -0.01008 |
| i2_discrete_probe_v1 | 1.05781 | 0.93618 | 0.89563 | -0.01405 |
| i4_group4 | 1.05729 | 0.93150 | 0.88958 | -0.02011 |

Matched controls (selection rule unchanged):

| Control | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 1.02858 | 0.96487 | 0.94364 | +0.03395 |
| svd_iter_r32+gptq | 1.03807 | 0.94852 | 0.91866 | +0.00898 |

Descriptive confirmation subset; configuration chosen on full128; independent5000 remains required.

Frozen choice: i7_combined_ff
