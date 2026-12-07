# Full PixArt-Σ SVD32 rank gauge calibration

All 280 projections matched the original packed BF16 D and U fingerprints. The 8,960 training-fitted rank exponents range from 1 through 12 on the shared 2⁻¹² grid. On eight disjoint prompts, five cross-attention output projections exceeded the trained range and actually clipped at the mandatory integer cap. Their largest prompt-level relative low-rank output error reached 54.06% despite an aggregate relative RMS error of 0.01431% over all output elements.

The study extends the registered [12-projection pilot](../rank32_atomic_lattice_v1/report.md) with the same grid, training-only two-bit headroom, grouping, token sample and physical factor conversion. It used eight training and eight held-out QDiff trajectories. Each layer and split supplied 640 real BF16 activation rows from 20 steps and two interior sites in each of the two CFG slots per prompt. Repeated text inputs count at their observed frequency. The numerical comparison uses the original ascending FP32 tile order as its baseline. The held-out lattice sum equaled the int64 lattice reference at every sampled coordinate. Folding BF16 D/U, rescaling the modeled FP32 partials, undoing the fold across the BF16 hidden rounding boundary, and the resulting FP64 branch multiplication all passed exact checks. The 12 pilot projections reproduced their fitted exponents, BF16 changes, clipping counts and maximum prompt-wise relative RMS.

| Held-out quantity | Measurement |
|---|---:|
| Integer-capped partials / all partials | 90 / 67,092,480 |
| BF16 hidden words changed from ordinary ascending | 43,926 / 5,734,400 (0.7660%) |
| Scalar branch outputs compared | 268,369,920 |
| Aggregate post-UP relative RMS | 0.000143149 |
| Largest layer post-UP relative RMS | 0.384859, block 25 cross-attention output |
| Largest prompt/layer post-UP relative RMS | 0.540580, block 25 cross-attention output, qdiff:0081 |
| Largest scalar post-UP absolute change | 1.7578125, block 25 cross-attention query |
| Largest observed preclip magnitude / cap | 7.672043, block 27 cross-attention output |
| Largest layer relative RMS among the other 275 projections | 0.000465907, block 21 text value |

| Cross-attention output block | Clipped partials | Preclip maximum / cap | Layer relative RMS | Worst prompt relative RMS |
|---|---:|---:|---:|---:|
| 17 | 58 | 2.226 | 0.131394 | 0.148773 |
| 20 | 1 | 1.105 | 0.026320 | 0.063326 |
| 25 | 21 | 5.226 | 0.384859 | 0.540580 |
| 26 | 6 | 2.379 | 0.337006 | 0.479567 |
| 27 | 4 | 7.672 | 0.153993 | 0.363932 |

These five layers accounted for 36.62% of the total squared branch-output error. Each layer’s relative RMS uses its own branch-output energy. The aggregate relative RMS pools squared output and reference norms across all layers and therefore weights high-energy projections more heavily. The main NVFP4 projection, bias, later denoising steps, image FID and latency were outside this CPU calculation. Saturation guarantees exact accumulation order even when a finite input exceeds its calibrated range, at the cost of the modeled branch error shown here.

## Integrating the manifest

[gauges.json](gauges.json) contains the original and folded contiguous packed BF16 SHA-256 values for D and U, the 32 exponents, input/output widths, tile count and integer cap at every layer. [results.json](results.json) contains per-layer activation and source fingerprints, denominators, errors and clipping counts.

Load the manifest with `pixart_lattice_gauge.load_gauges()`. Supply a mapping from all 280 logical projection names to the corresponding native cores to `with pixart_lattice_gauge.installed(cores, gauges)`. The context verifies the full original and folded factor bank before writing any live words and restores originals after use. It does not enable a modified native epilogue. Callers performing inference must activate the matching 128-channel tile reduction with grid 2⁻¹² separately. When a search variant supplies a packed UP change, first build its entire BF16 UP matrix in the original basis. Then pass those packed words to `project_up(name, original_basis_packed_up, gauges)` and copy the returned matrix to the already-folded core. This preserves the candidate’s original BF16 rounding. Passing transformed variant words back as original input would transform them twice.

The calibration ran with a single low-priority CPU thread. The helper’s unit tests exercise original-basis candidate folding, restoration after exceptions, complete preflight and rejection of an already-folded baseline. The end-to-end CPU installation reproduced all 280 folded and restored D/U hashes. The measured cap exceedances come from the original frozen fit and held-out panel. Any adaptation informed by them requires a new independent panel to evaluate generalization.
