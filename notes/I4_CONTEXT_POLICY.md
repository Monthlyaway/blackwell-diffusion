# I4 true-context policy

`i4_token` applies per-token outer scales to all target layers. Row statistics commute exactly with selecting recorded tokens.

`i4_group{4,16,64}` and new `i4_tensor` apply to image-stream layers with complete actual captured frames. Text and mixed streams retain the baseline unit outer scale, explicitly recorded as activation_outer_scope and activation_outer_requested in each state. We do not group rows from the uniform random/token sampling buffer: those are not neighboring deployment tokens. This scope is an intentional candidate definition, not an implicit simulation of unavailable text context.

Tensor outer scale is computed separately for each original forward call, including its actual CFG batch. Concatenated frames from several timesteps/prompts must not share one tensor outer scale. Captured token_info.shapes supplies the batch size; the _activation helper splits full frames accordingly.

Row-local calibration now selects the frozen sample indices before transferring/quantizing source frames, when outer=unit or token group1 and spatial rounding is off. The complete source remains intact for group/tensor/I6. Actual PixArt32768-token context verified bit-identical for unit and token quantizers (results/calibration_row_selection_equivalence.json). This is a computational optimization, not a new quantization method. Baseline calibration was resumed with unchanged numerical settings and source signatures; already completed states remain valid. Offline timing records span the pre/post optimization implementations and must not be treated as an isolated calibration speed benchmark.

Current I7 composition restriction: I6 plus token/group outer scales is rejected before calibration. The present native spatial objective runs after row normalization, while the calibration objective is in original smoothed units; unequal outer scales within a2x2 tile change relative error weights. Unit outer and per-call tensor outer preserve that objective's minimizer. Standalone I4 and I6 remain supported; don't claim an unsupported combination ran.
