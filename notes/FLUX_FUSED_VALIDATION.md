# FLUX fused exporter audit (real checkpoint, 2026-12-06)

Audited the installed Nunchaku 1.0.2 Python code in `.venv/lib/python3.11/site-packages/nunchaku`, not just the newer vendor checkout. No existing runtime/calibration/export source files were changed. GPU remains owned by root.

## Concrete current findings

1. **304 fused groups exactly cover the official W4A4 module set.** Compared shapes from all three actual BF16 12B checkpoint shard headers with the actual official quantized checkpoint header. QKV output order is Q, K, V; 418 original dense target linears become 304 deployed groups. The standalone audit `scripts/validate_flux_fused.py schema` passed, with `torch.cuda.is_initialized() == False`. Full details: `results/flux_fused_schema.json`.
2. **Current shared-smoothing design is correct.** Each QKV is calibrated jointly after concatenating its output rows. This guarantees one common input smoothing vector, one shared down projection, and a correctly concatenated up projection. Combining independently calibrated Q/K/V smoothers would not be valid, but current `prepare_flux_groups` does not do that and checks exact shared input tensors.
3. **Single-block output split and bias assignment match actual V2.** The original `[attention, GELU(MLP)]` 15360-channel projection is sliced at 3072, with zero bias on the attention slice and the original bias once on the MLP slice. V2 sums these two outputs before applying the gate/residual. Independent smoothing on the two disjoint slices is legal. Floating BF16 rounding makes two separate accumulations slightly different from the original single BF16 GEMM; this is a backend difference to retain in comparisons.
4. **Low-rank coordinate handling agrees with the converter.** Saved factors live in the smoothed coordinate system, while the native down-projection receives raw X. The official converter turns BF16 down into BF16(down / smooth), dividing in FP64. Both standalone `core.forward` and `fused_gelu_mlp` consume that same packed convention. Fused MLP passes the second layer's smoothing and down projection into the first GEMM's GELU epilogue, so merely checking standalone linears is insufficient; the new numeric mode checks the fused pair too.
5. **The official checkpoint uses per-output-channel weight scales.** All inspected real official W4A4 weights have BF16 `wcscales` plus group-16 E4M3 `wscales`; `wtscale` is absent and V2 defaults it to 1.0. Our custom candidates use a global FP32 `wtscale` and identity channel scales. The current exporter initializes channel scales to ones through a fresh SVDQ core, so there is no accidental leftover official channel scaling. However, official vs custom is a stronger baseline comparison with multiple quantizer differences, not an isolated test of low-rank direction alone. Candidate-vs-custom-SVD is the clean algorithm comparison.
6. **Weight global scale serialization is preserved.** Bare V2 cores normally omit the Python `wtscale` from state_dict. Current exporter registers hooks for saving and reloading it. Numeric mode explicitly mutates/restores that scalar and checks zero-input bias.
7. **Ranks should be compared using real bytes.** Exact low-rank elements per logical rank: fused = 3,735,552; generic original linears = 4,085,760. At rank32 this is 228 MiB vs 249.375 MiB in BF16 (9.375% more generic). QKV sharing reduces rank budget while the split output adds a second pair. Physical rank rounds up to multiples of 16, including rank0 -> a zero rank16 branch. A nominal rank8 vs rank16 comparison therefore has the same physical branch dimensions.

8. **All 168 preserved common BF16 weight/bias tensors match the source checkpoint exactly.** This includes Q/K RMSNorm and the non-quantized transformer components. Deliberately replaced W4A4 biases and official W4A16 adaptive-norm projections are excluded. The actual value comparison passed with zero mismatches and no CUDA initialization; `results/flux_non_w4a4_reference_alignment.json`. Reproduce with `scripts/validate_flux_fused.py nontargets`. This removes the concern that retaining official RMSNorm/other BF16 components leaves an unaccounted smoothing transform behind.

## Ready validation procedure

After `prepare_flux_groups.py` produces real groups:

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_flux_fused.py structure \
  --source artifacts/calibration/flux/activations \
  --groups artifacts/calibration/flux_fused/activations
```

This validates every full real matrix, bias, shared calibration tensor, sliced input tensor, and provenance record against the original BF16 capture. It uses CPU and bounded per-group memory. It can also validate candidate factor/config structure using `--states`.

After at least one custom candidate is calibrated, schedule this **on the GPU** before image scoring:

```bash
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/validate_flux_fused.py numeric \
  --groups artifacts/calibration/flux_fused/activations \
  --holdout artifacts/calibration/flux_fused/heldout_activations \
  --states artifacts/calibration/flux_fused/svd_iter_r32 \
  --all-groups --output results/flux_fused_numeric_svd_r32.json
```

This loads the actual official V2 transformer, calls the actual `install_flux_groups` for all 304 groups, and compares real held-out layer activations against the explicit saved-state numerical reference. It separately checks each Q/K/V output slice, scale serialization, exact zero-input bias, QKV RMSNorm plus identity RoPE against explicit normalization, and fused GELU MLP against explicit native fc1 -> GELU -> native fc2. Default without `--all-groups` checks 36 groups from early/middle/late dual and single blocks. The actual numerical mode has not yet run because captures and calibrated custom states are pending; do not report it as passed.

The RoPE fixture is identity, applied to real activations to isolate fusion layout/norm mechanics. It does not claim to validate original sampled spatial positions. Fused and explicit MLP may differ from intermediate BF16 rounding and CUDA GELU approximation; numeric report retains these differences and uses a separate fusion tolerance (default relative MSE 3e-3) rather than pretending equality.

## Generic native I4/I5/I6 feasibility and comparison policy

Existing `runtime.replace_layers` supports all 418 original FLUX linears and applies the generic CUDA wrapper progressively, releasing replaced dense modules. The BF16 transformer has approximately 22.14 GiB of weight tensors plus biases; encoding is cached separately. This fits a 32 GiB 5090 with sequential conversion and prompt batch1 in principle; peak conversion and 1024 attention/decoder memory still require actual measurement. Each maximum source matrix is approximately 90 MiB BF16, and conversion can temporarily hold multiple FP32/FP64 copies. The standalone SVDQ final model is far smaller.

For an interpretable generic I4/I5/I6 result, run a matched generic custom-SVD control with the same 418 matrices, rank convention and BF16 norm policy. The fused path retains official W4A16 adaptive norms, whereas generic wrappers retain BF16 adaptive norms; it also changes QKV/split low-rank budget. A fused-SVD vs generic-I4 result alone cannot isolate I4.

I6 applies only to genuine image-only dual-stream layers. Single-stream mixed text/image sequences stay baseline by the explicit `image_token_layer` policy. The current native I6 implementation has real FP4 GEMM but expensive PyTorch unpack/round/repack transforms (previous measured 22–24x complete-layer slowdown on width3072). It is viable to test quality at 12B but must retain actual end-to-end latency and may justify selective deployment if quality signal appears. I4 token mode applies to all layer streams; grouped/tensor configurations intentionally use complete image frames as recorded in `notes/I4_CONTEXT_POLICY.md`.

## 02:00 continuation readiness check

The 12B BF16 calibration and independent holdout captures are now complete: 418 original layers each, 40.116 GiB each. Both prepared fused directories contain all 304 groups, 34.765 GiB each. The existing full training structure check was retained; the missing heldout structure check was run and passed for all 304 groups, saved in `results/flux_fused_structure_holdout.json`. No GPU work was launched.

`results/flux_capture_readiness.json` confirms disjoint calibration/holdout prompt IDs, prompt text and seeds (8 each); BF16/1024/four-step settings; matching encoder/runtime fingerprints; current runtime and exporter source; and current source/output size+mtime signatures for both prepared directories. The current custom state directories do not exist yet, so calibration remains the sole prerequisite for the numerical export validation.

The official native and BF16 search baselines both have all 32 generated and scored images. Last observed GPU process was the root-owned PixArt calibration PID 1422277, using approximately 12.9 GiB; do not start a parallel GPU worker. `scripts/continue_crossmodels.py` is already alive (PID 1412232), waiting for PixArt rank8 completion, and queues the exact FLUX calibration -> numeric validation -> custom image generation steps. No duplicate GPU job is required.

Shortest direct sequence once root schedules the GPU (all input data already present):

```bash
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/calibrate_layers.py \
  --activations artifacts/calibration/flux_fused/activations \
  --heldout-activations artifacts/calibration/flux_fused/heldout_activations \
  --model flux_fused --device cuda --methods svd_iter_r32 --fail-fast --compact-artifacts
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/validate_flux_fused.py numeric \
  --groups artifacts/calibration/flux_fused/activations \
  --holdout artifacts/calibration/flux_fused/heldout_activations \
  --states artifacts/calibration/flux_fused/svd_iter_r32 --all-groups \
  --output results/flux_fused_numeric_svd_r32.json
```

The existing cross-model queue additionally calibrates I1-combined and I3-output in the first command; retaining that queue preserves shared smoothing/baseline cache reuse. Numerical validation loads only the quantized transformer plus one dense reconstructed group/reference at a time. Official complete generation already measured 9.158 GiB peak allocated; BF16 generation measured 24.699 GiB. Numeric validation's exact peak is still unmeasured, but it does not need to load a full BF16 transformer or text encoder. Schedule it with the whole 32 GiB card free; disk currently has approximately 578 GiB free and CPU available memory is approximately 115 GiB.
