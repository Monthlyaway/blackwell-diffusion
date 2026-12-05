# Search128 confirmation

| Method | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| custom_svd_iter_r32 | 1.07044 | 0.98939 | 0.96238 | +0.00000 |
| custom_i3_output_mse | 1.07139 | 0.98026 | 0.94988 | -0.01250 |
| official_native_v2 | 1.09046 | 0.96501 | 0.92319 | -0.03919 |
| custom_i1_combined | 1.07352 | 0.94969 | 0.90842 | -0.05396 |

Matched controls (selection rule unchanged):

| Control | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 1.06609 | 0.94433 | 0.90374 | -0.05864 |
| official_native_v2 | 1.09046 | 0.96501 | 0.92319 | -0.03919 |

Descriptive confirmation subset; configuration chosen on full128; independent5000 remains required.

Frozen choice: custom_svd_iter_r32
