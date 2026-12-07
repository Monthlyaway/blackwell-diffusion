# Order-independent SVD32 rank-down accumulation on PixArt-Σ

A CPU model of the native rank-down path exhibited BF16 rounding disagreements on 26 of 245,760 held-out token/rank coordinates under eight tile orders. Snapping the tile partials to the registered lattice made their accumulated FP32 words identical to the int64 reference in every tested order. The lattice also changed the BF16 word relative to the ordinary ascending sum on 1,276 coordinates (0.519%). These changes survive the UP boundary. The largest prompt/layer relative RMS change in the resulting low-rank output was 0.0332%. The study contains no diffusion-image FID or latency measurement.

## Inputs and weighting

The scope covered self-attention Q, text K, FF expansion and FF output at blocks 0, 13 and 27, for 12 of the model’s 280 native linear projections. At each layer, 8 training and 8 disjoint held-out QDiff prompts contributed 20 steps × 2 CFG slots × 2 interior token sites. This gives 640 rows per layer per split. Both CFG slots, steps and prompts receive equal weight. Text K calls on repeated embeddings count once per occurrence. The activations came from recorded BF16 diffusion trajectories. A native quantized trajectory can visit different inputs.

For each projection, logical physical D is BF16(BF16(calibration D) / BF16(smooth)), and physical U is BF16(calibration U). The repacked BF16 words of both matrices matched the prior native baseline audit. Each selected BF16 activation slice and both physical factors have digests in [inputs.json](inputs.json). Whole large activation files were memory-mapped and only selected token words were hashed. The archived metadata matched the registered training/holdout capture manifests.

## Reduction mechanism

The fused quantize-and-down launcher rounds the activation width up to BLOCK_N, clears the rank buffer to zero and launches one grid column per padded 128 input channels. Each warp handles a separate group of token rows. For one output lane, the rank-down epilogue accumulates eight BF16 K=16 MMAs into FP32 registers, then issues one predicated global FP32 reduction per tile. Its rank buffer pointer includes the M-block, warp, rank tile, lane and fragment coordinates and omits the width tile. The subsequent UP epilogue loads the packed FP32 sum, applies the rank gain and rounds to BF16 before UP MMA. The experiment models unit gains. Widths 1,152 and 4,608 give 9 and 36 contributing tiles per logical rank element. Their input and output padding were zero. Source bindings in [design.json](design.json) cover the BF16/FP4 launch, base, LoRA epilogue, PTX reduction, wrapper and converter.

Let T denote the padded tile count, C = floor(2²⁴/T) and h = 2⁻¹². A single per-layer, per-rank exponent e is fitted on the 8 training prompts such that the largest absolute partial after folding D by 2ᵉ is at most C·h/4. U is folded inversely. All 384 rank axes had a bit-exact BF16 forward/inverse factor fold. The native UP input undergoes its ordinary BF16 round in folded coordinates. On the sampled data, undoing the fold after that round gave the same BF16 value as rounding after unfolding.

For a finite FP32 partial p in folded coordinates, clamp in physical units to [−C·h,C·h], round p/h to nearest integer with ties to even, normalize zero and emit that multiple of h for the existing FP32 reduction. The CPU code uses FP64 scaling followed by rounding and clipping before integer conversion, which gives the same integer. The cap guarantees that *any* intermediate sum contains at most 2²⁴ integer units in absolute value, including orders with large same-sign prefixes. All such FP32 multiples of h are exactly representable and lie in the FP32 normal range except zero. This also covers finite outliers beyond the calibration range. Saturation can change accuracy and is measured below. The lattice does not change the original floating-point buffer type or its packed addressing. It would require additional arithmetic in the epilogue. This experiment does not estimate its cost.

For the CPU partial, each group of 16 BF16 operands is multiplied and accumulated in FP64 with the current FP32 register before rounding to FP32. This approximates the tile geometry. The internal product ordering and truncation of Blackwell MMA can differ. The eight accumulation orders were ascending, descending and six seeded permutations, common across rank lanes; actual GPU scheduling may use a different order for each lane. For the projection after UP rounding, all output channels were multiplied with the physical BF16 U in FP64. This isolates branch differences and omits residual GEMM, bias and the hardware rounding of the final operator.

## Measured differences

Each split contains 3,870,720 tile partials across 245,760 token/rank coordinates. “Ordinary changed” is the union of coordinates that differed from ascending under at least one other order. Error extrema below are maxima over individual layer/prompt pairs and ordinary orders. Relative RMS is the ratio of Frobenius norms over one pair’s sampled rows. The high-precision down reference uses full-width FP64; its UP reference also omits BF16 hidden conversion.

| Quantity | Train | Held out |
|---|---:|---:|
| Ordinary changed, FP32 before UP cast | 238,275 | 238,560 |
| Ordinary changed, BF16 after UP cast | 26 | 26 |
| Lattice changed across orders, FP32 | 0 | 0 |
| Lattice BF16 differs from ordinary ascending | 1,207 | 1,276 |
| Clipped partials | 0 | 0 |
| Largest unsnapped magnitude / cap | 0.249286 | 0.503789 |
| Ordinary vs ascending, down relative RMS | 1.452e−7 | 1.482e−7 |
| Ordinary vs ascending, post-UP relative RMS | 2.936e−4 | 9.260e−5 |
| Lattice vs ascending, down relative RMS | 2.678e−5 | 2.606e−5 |
| Lattice vs ascending, post-UP relative RMS | 3.610e−4 | 3.320e−4 |
| Ordinary vs FP64 down, relative RMS | 1.163e−7 | 1.168e−7 |
| Lattice vs FP64 down, relative RMS | 2.678e−5 | 2.606e−5 |
| Ordinary vs unrounded FP64 post-UP, relative RMS | 2.127e−3 | 2.209e−3 |
| Lattice vs unrounded FP64 post-UP, relative RMS | 2.127e−3 | 2.209e−3 |

Block 13 FF output contributed the largest held-out lattice vs ascending post-UP relative RMS (prompt qdiff:0109) and the highest held-out cap utilization (prompt qdiff:0125). The same layer contributed 342 of the 1,276 changed BF16 coordinates, with five natural BF16 order crossings. The programmed fixture additionally produced ordinary BF16 values 1 and 1.0078125 at an exact midpoint under different orders, while the lattice returned 1 in both. The integer cap proof explains reproducibility of the modeled reduction. Whether this changes actual model FID or preserves throughput requires native paired inference.

[Full results and per-prompt absolute/relative errors](results.json)
