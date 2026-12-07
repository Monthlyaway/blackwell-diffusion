# Nunchaku / SM120 NVFP4 deployment notes

## Verified artifacts and compatibility

- Source checkout `vendor/nunchaku`: `302e0e97024ebd68688fe890e5df83731edf7b54`.
- Source checkout `vendor/deepcompressor`: `69f3473f5e1c1504bae35cc50c7858ef900a9b17`.
- GPU observed by read-only `nvidia-smi`: NVIDIA GeForce RTX 5090, 32607 MiB.
- Downloaded and ZIP-integrity-checked wheel: `artifacts/nunchaku-1.0.2+torch2.7-cp311-cp311-linux_x86_64.whl`.
- Wheel SHA256: `998e8d4e2057b904896ff218c5a2696d6bc8e15d19137a4ee8163c544d20ef10`.
- Wheel metadata requires `diffusers>=0.35.1`, `transformers>=4.54,<4.57`, `accelerate>=1.9`, `peft>=0.17`, `huggingface-hub>=0.34`, torchvision, einops, protobuf, sentencepiece.
- Use Python 3.11, PyTorch 2.7.x **CUDA 12.8**, torchvision 0.22.x. CUDA 12.6 builds are insufficient for SM120. Current upstream's newer 1.2 series needs newer diffusers and the newest 1.2.1 release has no torch2.7 wheel; therefore this experiment pins 1.0.2.
- The vendor source is newer than the installed wheel. Do not put `vendor/nunchaku` first in `PYTHONPATH` when running the wheel. The script intentionally imports the installed package.

Upstream wheel URL:
`https://github.com/nunchux-ai/nunchaku/releases/download/v1.0.2/nunchaku-1.0.2%2Btorch2.7-cp311-cp311-linux_x86_64.whl`

Public, ungated full FLUX.1-schnell transformer checkpoint:

```text
repo: nunchaku-ai/nunchaku-flux.1-schnell
revision: b18e8e6333da55835f6ce16c04b13c543c0954b1
file: svdq-fp4_r32-flux.1-schnell.safetensors
```

The repository API response is saved to `artifacts/nunchaku_flux_schnell_hf.json`. It also provides an INT4 checkpoint; **do not select that file for NVFP4 experiments**. The quantized checkpoint includes only the transformer, not text encoders/tokenizers/VAE/scheduler. Full generation loads those components from FLUX.1-schnell or an equivalent local diffusers directory.

Installation after PyTorch/cu128 is ready, without allowing pip to replace the environment:

```bash
uv pip install --python .venv/bin/python --no-deps \
  'artifacts/nunchaku-1.0.2+torch2.7-cp311-cp311-linux_x86_64.whl'
```

Install missing ordinary Python dependencies through the supplied internal PyPI URL without a proxy. Use the supplied `http://127.0.0.1:7897` proxy for GitHub/Hugging Face downloads. The backend investigation did not modify `.venv` or start GPU computation; installation and measured execution are coordinated by the main experiment.

## What is genuinely native here

The call chain is:

```text
NunchakuFluxTransformer2DModelV2
  -> SVDQW4A4Linear(precision="nvfp4")
     -> svdq_quantize_w4a4_act_fuse_lora_cuda(..., fp4=True)
     -> svdq_gemm_w4a4_cuda(..., fp4=True)
        -> nunchaku._C.ops
           -> gemm_w4a4_fp4_kernel
```

`vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh` explicitly uses
`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`.
This is block-scaled FP4 Tensor Core MMA, with FP32 accumulation. The NVFP4 group size is 16; the group scales are E4M3. Weights have an additional tensor/channel scale. Activation quantization uses the custom CUDA kernel and the residual low-rank branch uses higher precision; not every operation in the model is FP4. Norm projections use the separate W4A16/AWQ path and attention/nonlinearities have their own implementations.

This source inspection establishes that a native implementation exists. Successful CUDA execution plus the profiler's named FP4 kernel establishes the selected runtime path. Source code alone is **not a measured speedup**, and CUDA event elapsed time is **not summed kernel time**. Claims about Tensor Core instruction counts/utilization require Nsight Compute or SASS evidence in addition to this smoke test.

## Runnable smoke and benchmark

`scripts/native_smoke.py` has no fake-quantization/BF16 fallback. It verifies SM120/SM121, PyTorch CUDA >=12.8, checkpoint metadata, packed INT8 storage with FP8 scales, and that every SVDQ W4A4 module selects `nvfp4`.

Read checkpoint metadata without loading tensor storage or initializing CUDA:

```bash
.venv/bin/python scripts/native_smoke.py --mode inspect \
  --checkpoint /absolute/path/svdq-fp4_r32-flux.1-schnell.safetensors
```

Full 12B transformer, 1024x1024, 256 text tokens, one denoising forward per timing sample:

```bash
.venv/bin/python scripts/native_smoke.py --mode transformer \
  --checkpoint /absolute/path/svdq-fp4_r32-flux.1-schnell.safetensors \
  --height 1024 --width 1024 --warmup 2 --repeats 10 --profile \
  --output-dir results/native_transformer_1024
```

Synthetic Gaussian inputs in this mode validate the backend and full-model execution/latency only. They are not a generative-quality experiment. To use real denoising activations, supply `--inputs captured_forward.pt`, a CPU tensor dictionary with `hidden_states`, `encoder_hidden_states`, `pooled_projections`, `timestep`, `img_ids`, `txt_ids`, and optional `guidance`. Use `weights_only=True` loadable primitives/tensors, and retain BF16 input dtypes. The script records actual input shapes so they can be matched to BF16 benchmarks.

Full prompt-to-image generation, including text encoders, scheduler, four transformer forwards, VAE and PIL conversion, excluding model loading and file saving:

```bash
.venv/bin/python scripts/native_smoke.py --mode pipeline \
  --checkpoint /absolute/path/svdq-fp4_r32-flux.1-schnell.safetensors \
  --base-model /absolute/path/FLUX.1-schnell --local-files-only \
  --height 1024 --width 1024 --steps 4 --warmup 1 --repeats 5 \
  --output-dir results/native_pipeline_1024
```

Omit `--checkpoint` to fetch the pinned public FP4 file automatically, through normal Hugging Face environment configuration. Local paths and pinned revisions should be preferred for repeatable experiments. The base model defaults to `black-forest-labs/FLUX.1-schnell`; pass a pinned `--base-revision` when using the remote base model.

Outputs: `report.json` contains versions, GPU/process snapshots, model/block/quantized-layer counts, shape and provenance, every timing sample, memory peaks and failure reason; transformer mode also saves `output.pt`, pipeline mode saves PNGs. `--profile` performs one **additional untimed** pass and saves `trace.json`, failing if the expected `gemm_w4a4_fp4` kernel is absent. The event elapsed span can include host launch gaps; it must not be described as pure kernel time. Running processes are recorded, not automatically terminated or suppressed. Coordinate exclusive GPU use before timing.

For a fair BF16 comparison use the same prompts/seed, scheduler/steps, height/width, number of text tokens, batch, input activations and timing scope. Report both BF16 and native quantized latency, quality relative to matched BF16 outputs, and packed model size. Do not equate simulated Q/DQ reconstruction improvements with deployable speedups.

## Exporting custom quantization results

There are two usable interfaces; neither requires changing the native GEMM kernel merely to change weight codes/scales/low-rank factors.

### Whole checkpoint conversion

DeepCompressor PTQ `--save-model` produces `model.pt`, `scale.pt`, optionally `smooth.pt`, `branch.pt`. Its exporter accepts FP4 explicitly:

```bash
PYTHONPATH=vendor/deepcompressor CUDA_VISIBLE_DEVICES='' \
.venv/bin/python -m deepcompressor.backend.nunchaku.convert \
  --quant-path /absolute/path/custom_ptq_checkpoint \
  --output-root /absolute/path/exported \
  --model-name flux-custom-nvfp4 --float-point
```

Using an empty `CUDA_VISIBLE_DEVICES` makes packing CPU-only; the exporter otherwise selects CUDA automatically. Always supply `--model-name`: the current fallback refers to an undefined `args.model_path`. The script supports FLUX and writes `transformer_blocks.safetensors` plus `unquantized_layers.safetensors`; **these two files alone are not a modern self-contained Nunchaku checkpoint**.

Merge the two dictionaries and attach the original diffusers transformer config plus quantization metadata. This explicit merge avoids version-dependent `nunchaku.merge_safetensors` requirements (`comfy_config.json` and, in some releases, a newer torch float8 attribute):

```python
import json
from pathlib import Path
from safetensors.torch import load_file, save_file

root = Path("/absolute/path/exported/flux-custom-nvfp4")
sd = load_file(str(root / "unquantized_layers.safetensors"), device="cpu")
blocks = load_file(str(root / "transformer_blocks.safetensors"), device="cpu")
assert not (sd.keys() & blocks.keys())
sd.update(blocks)
rank = next(v.shape[1] for k, v in blocks.items() if k.endswith(".lora_down"))
quant = {
    "method": "svdquant",
    "weight": {"dtype": "fp4_e2m1_all", "scale_dtype": [None, "fp8_e4m3_nan"], "group_size": 16},
    "activation": {"dtype": "fp4_e2m1_all", "scale_dtype": "fp8_e4m3_nan", "group_size": 16},
    "rank": rank,
}
metadata = {
    "config": Path("/absolute/path/FLUX.1-schnell/transformer/config.json").read_text(),
    "model_class": "NunchakuFluxTransformer2dModel",
    "quantization_config": json.dumps(quant),
}
save_file(sd, str(root / "custom.safetensors"), metadata=metadata)
```

This is a serialization interface; it is not evidence that an arbitrary PTQ checkpoint is valid. Confirm every exported layer against a reference linear computation before the full model test, then run `native_smoke.py` with the resulting file. The existing exporter relies on DeepCompressor's module naming, smoothing and branch conventions.

### Per-layer intervention

`deepcompressor.backend.nunchaku.convert.convert_to_nunchaku_w4x4y16_linear_state_dict` accepts BF16/FP16 residual `weight`, tensor/channel `scale`, `[N,1,K/16,1]` `subscale`, optional `bias`, `smooth`, and `(lora_down, lora_up)` factors; use `float_point=True`. It divides by the supplied scales, converts E2M1 codes, and calls `NunchakuWeightPacker` for the nontrivial MMA layout. Low-rank factors and scales are also packed, so a raw reshape is incorrect.

The Python runtime layer `nunchaku.models.linear.SVDQW4A4Linear` exposes:

| Field | Runtime representation |
|---|---|
| `qweight` | INT8 packed nibbles, `[N,K/2]` |
| `wscales` | E4M3 group-16 microscale, storage view `[K/16,N]` |
| `wtscale` | Tensor scalar used as GEMM alpha; **not registered in `state_dict()`** |
| `wcscales` | Packed per-output-channel higher-precision scale, optional |
| `smooth_factor` / `_orig` | Packed smoothing vector |
| `proj_down` / `proj_up` | Packed low-rank factors; BF16/FP16 |

The legacy export keys are `smooth`, `smooth_orig`, `lora_down`, `lora_up`; V2's `convert_flux_state_dict` maps them to the names above when loading a full checkpoint. `from_linear` only allocates dummy tensors and does **not** quantize/initialize an ordinary dense layer. Likewise, directly saving V2 `model.state_dict()` will lose `wtscale` and use a different key convention; preserve it explicitly or export from the legacy packing interface.

The runtime selects precision from GPU capability, rather than reliably deriving it from arbitrary checkpoint filenames; validate checkpoint metadata before loading. Changing per-layer rank requires consistent tensor shapes and kernel-supported rank, and global checkpoint `rank` metadata alone does not implement mixed per-layer ranks. Per-step alternative scale schedules would require explicit runtime interventions and measurement of switching/quantization overhead; weight-only edits already fit the current packed representation.

## Validation performed in this investigation

- Read native CUDA dispatch/PTX source and Python API/packer implementation.
- Queried public checkpoint metadata and GitHub releases; downloaded and ZIP-verified the compatible wheel and recorded its SHA256.
- Ran `python3 -m py_compile scripts/native_smoke.py` and CLI help.
- The initial backend investigation did not start GPU work. Subsequently, the main experiment authorized exclusive GPU use for the native layer checks below. Full-model/profiler results are tracked separately from these synthetic layer checks.

## Implemented custom native layer and measured numeric validation

`src/blackwell_quant/native.py` implements `NativeQuantLinear` and `build_native(residual, down, up, *, smooth=None, bias=None, scales=None, global_scale=None, permutation=None, outer='unit', token_group=1)`.

The coordinate convention is explicit: `residual`, `down`, and `up` represent the smoothed operator, with reference

```text
Q(X / smooth) @ residual.T + (X / smooth) @ down.T @ up.T + bias.
```

If `permutation` is supplied, residual/down/smooth **must already have their columns permuted before quantization**. The module only applies `X[..., permutation]`. Reordering an already quantized matrix would change the intended block grouping and is not performed internally.

The standard native low-rank down projection sees raw X; the official converter divides its supplied down factors by smooth, producing `BF16(down/smooth)`. Thus it uses the unquantized branch as intended, with the expected BF16 factor-rounding difference from an explicit `(X/smooth) @ down.T`. The low-rank accumulation is FP32, but the CUDA up-projection converts its intermediate to the layer dtype. Residual activations encode using unrounded block max/6 and save rounded E4M3 scales.

I3 scale arrays are validated as exactly representable E4M3, packed without changing the selected codes, and supplied FP32 outer scale is retained as GEMM alpha. This overrides the official converter's BF16 cast of the returned scalar. The module stores that scalar in a buffer and restores native alpha when loading its state dict.

I4 tensor/token/group scaling explicitly forms BF16 `X/smooth`, computes FP32 g, supplies BF16 `(X/smooth)/g` to native kernels with unit smoothing and unchanged down factors, then multiplies the combined output by g and adds bias afterward. This avoids erroneously scaling the original bias. Groups preserve batch boundaries; tensor mode deliberately shares one g over the whole input batch. I4's transforms incur runtime overhead and must be included when benchmarking it.

Dimensions are padded to multiples of 128 and output columns trimmed; logical rank 8 uses physical rank 16. Rank 0 uses an all-zero physical rank-16 branch. All logical and physical dimensions/ranks are recorded in `module.metadata` rather than presenting logical rank as the hardware cost. Native execution supports 2D and 3D inputs of the layer's BF16/FP16 dtype; it does not silently cast floating input dtype or fall back to simulation.

Actual command on the RTX 5090, torch 2.7.0+cu128, Nunchaku 1.0.2:

```bash
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/check_native_layers.py --packing-probe
```

Results are in `results/native_layers.json`. All eight numeric cases passed the relative-MSE guard of `1e-3`; the observed range was `1.0586e-5` to `6.0564e-5` against the documented native-convention reference.

| Case | Native/reference relative MSE |
|---|---:|
| Rank-zero residual baseline | 3.1226e-5 |
| Nonzero low-rank and bias | 1.0754e-5 |
| Smoothing, rank 8 and irregular dimensions | 2.6058e-5 |
| Permutation with smoothing and low-rank | 2.6908e-5 |
| Per-token outer scale | 5.4667e-5 |
| Groups of 7 tokens, padding and permutation | 6.0564e-5 |
| Tensor outer scale | 2.2355e-5 |
| I3-selected E4M3 scales and FP32 outer scale | 1.0586e-5 |

Checks additionally assert exact equality of packed scale bytes to the selected scales, preservation of global scale, exact bias output for all-zero token rows under I4, logical/physical rank, and 2D/3D consistency. These are synthetic numerical tests, not speed measurements or image-quality evidence.

The remaining activation-code discrepancy was localized with a reproducible midpoint probe: **46 / 131072 codes** differed between native CUDA and the FP32 reference, all within `1e-6` of E2M1 midpoints (`0.75`, `1.25`, `2.5`, `5.0`). Native code uses an approximate reciprocal/multiply while the reference uses division, so exact midpoint tie direction can differ. In addition, reference dequantization to BF16 rounds values that native FP4 MMA represents as codes/scales through FP32 accumulation. Bitwise equality is therefore not the numerical requirement.

### I6 activation-packing layout

The test includes a byte-level packing probe using arbitrary E2M1 values and independently varying dyadic E4M3 scales. It matches both the native activation data and microscale bytes exactly:

1. Codes: use `NunchakuWeightPacker(4, warp_n=256).pack_weight(codes)`; view INT32 words as `[M/256,K/64,16,32,2,2]`, transpose the final two register axes, make contiguous, then reinterpret UINT8 `[M,K/2]`.
2. Scales: use `NunchakuWeightPacker(4, warp_n=32).pack_scale(scales,16)`; view `[M/256,8,K/64,32,4]`, permute `(0,2,1,3,4)`, then view `[K/16,M]`.

The unmodified weight packer matched only 50.63% of activation bytes; the register transpose reached **100%**, and the separate scale packing reached **100%**. The packed token count M is divisible by 256 and padded K by 128. Public helpers `pack_native_activation` / `unpack_native_activation` now implement the exact layout, enabling the complete forward below.

### Verified complete native I6 forward (2026-12-06)

Enable a known image-only layer with:

```python
module = build_native(residual, down, up, smooth=smooth, bias=bias,
                      scales=scales, global_scale=global_scale,
                      permutation=permutation, outer="unit",
                      spatial=True, spatial_strength=4., image_tokens=True)
```

`image_tokens` deliberately defaults to **False**. A shape of 256 tokens could mean a 16x16 image or 256 text tokens; shape alone cannot establish image semantics. The caller must classify layers. The native module additionally requires a 3D input with a square even-sided grid; mixed/non-square sequences, odd-sided grids, 2D inputs, and explicitly non-image layers execute the unchanged baseline native path. `last_execution` records which path ran.

Execution is: original native activation-quantization/low-rank-down kernel → unpack exact native E2M1 codes and E4M3 scales → coordinate rounding over 2x2 image neighborhoods → pack selected codes/scales → `native.forward_quant` → **`gemm_w4a4_fp4`**. The original FP32 low-rank activation buffer is reused. The initial FP4 codes are taken from native CUDA itself, so midpoint conventions cannot confound the baseline/I6 comparison.

Shared reference function `spatial_balanced_nvfp4` gained optional `round_scale_first`, `return_metadata`, and `initial_metadata`. Existing defaults remain accepted; reference experiments comparing to native baseline should set **`round_scale_first=False`**. `initial_metadata` permits the exact unpacked native baseline. Initialization now retains legal code × scale values in FP32 rather than prematurely rounding them to BF16; otherwise the coordinate optimization could start from values that have no native representation. Strength zero preserves baseline codes exactly.

Validation:

```bash
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/check_native_layers.py \
  --packing-probe --spatial-check --output results/native_layers_i6.json
```

All prior eight cases and three I6 cases passed. I6 checks jointly cover nonzero smoothing, permutation, logical rank 8 / physical rank 16, input/output padding, bias, and unit/token/group outer scaling. Native-versus-explicit-spatial-reference relative MSE was **1.0736e-5**, **1.0628e-5**, and **7.9228e-6** respectively. The test observes custom packed codes at the actual native GEMM call, verifies the low-rank intermediate is unchanged, and asserts that non-image fallbacks exactly match baseline.

`results/native_spatial_trace.json` contains a real FP4 GEMM kernel. It contains no `aten::mm`, `aten::addmm`, or `aten::bmm`, excluding a hidden dequantized PyTorch matmul path in this forward. Rounding/unpacking/packing themselves are still PyTorch CUDA tensor operations, not fused custom kernels.

For the unit-outer synthetic activation case, the 2x2 tile-mean squared error decreased from **0.002746** to **0.000600**, while elementwise MSE increased from **0.010971** to **0.013156**. The weighted objective fell from **0.021955** to **0.015556**. This measures the intended error redistribution; whether that benefits final image quality still requires full-model experiments.

Measured complete-layer overhead on RTX 5090, BF16 input, input/output width 3072, rank 32 (2 warmups, 8 samples, including all transforms and synchronization):

| Batch × tokens | Baseline median wall ms | I6 median wall ms | I6 / baseline |
|---|---:|---:|---:|
| 1 × 256 | 0.0720 | 1.6244 | 22.56× |
| 1 × 1024 | 0.0730 | 1.7678 | 24.20× |

This implementation is a deployable numerical prototype for testing I6's quality hypothesis. Its current overhead is a negative performance result; native FP4 GEMM alone does not make the overall method fast. Fused coordinated rounding/packing would be required before any acceleration claim. All samples and separately measured CUDA-event spans are retained in the JSON report.

## Installed-runtime provenance check (2026-12-06)

The read-only check recorded at `2026-12-06T06:11:18+08:00` in [native_installation_provenance.json](../results/native_installation_provenance.json) completed with `status: ok`. The runtime package is the installed wheel **Nunchaku `1.0.2+torch2.7`**. Its saved wheel SHA256 is `998e8d4e2057b904896ff218c5a2696d6bc8e15d19137a4ee8163c544d20ef10`; all **72 Python/extension files (71 `.py` files and one `.so`)** were individually matched to the installed files under `.venv/lib/python3.11/site-packages/nunchaku/`. The evidence retains each member's path, byte count and SHA256, including the native `_C.cpython-311-x86_64-linux-gnu.so` extension.

The 12 recorded key package versions match `configs/python_freeze.txt` (`versions_match_saved_lock: true`; saved-lock SHA256 `da6bf521085380b497b69f93206930c04e77d07ec48cb083f2ba1813bd3a7de8`). Both vendor checkouts were clean: DeepCompressor at `69f3473f5e1c1504bae35cc50c7858ef900a9b17`, and Nunchaku at `302e0e97024ebd68688fe890e5df83731edf7b54`. The latter is the newer source checkout used for inspection; it is **not the running Nunchaku version**, and must not precede the installed wheel on `PYTHONPATH`. This check changed no packages and started no GPU work; it establishes installation provenance, not image quality or performance.
