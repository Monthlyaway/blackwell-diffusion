# Search128 confirmation

| Method | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| i3_output_mse | 1.37450 | 1.17992 | 1.11507 | +0.01774 |
| naive | 1.34875 | 1.17405 | 1.11581 | +0.01848 |
| i1_combined | 1.27387 | 1.15234 | 1.11183 | +0.01450 |
| svd_iter_r32 | 1.29968 | 1.14791 | 1.09733 | +0.00000 |

Matched controls (selection rule unchanged):

| Control | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 1.37232 | 1.17704 | 1.11195 | +0.01462 |

Descriptive confirmation subset; configuration chosen on full128; independent5000 remains required.

Frozen choice: i3_output_mse
