# SANA official SVDQuant INT4 comparison

The original Nunchaku release stores a rank-32, group-64 W4A4 SANA-1.6B checkpoint. Its model card identifies the SVDQuant authors' implementation, the NVIDIA license and the upstream SANA-1.6B 1024 model. We pinned the Hugging Face revision, verified the LFS SHA-256 of the 1,464,252,024-byte checkpoint, and verified the Git blob and SHA-256 of its model card. The cache resides under `artifacts/models/sana_official_int4`. [Upstream release](https://huggingface.co/nunchaku-ai/nunchaku-sana/tree/437e41b979ec875f63c18e67d55373aa5230c308)

## Static measurements

The CPU audit checks all 956 tensor names, shapes and dtypes. Each of 20 blocks stores seven packed projections. Six are active at inference with PAG disabled, covering 160 of 200 logical linear or pointwise projections. The other 40 text K/V projections use BF16. The main W4A4 path packs two nibbles per byte, uses one BF16 scale per group of 64 elements, and includes BF16 rank-32 factors. Both the INT4 release and the public third-party NVFP4 release declare identical transformer architecture. The latter uses FP8 E4M3 microscales for groups of 16. All 46,049,952 outer FP32 values match the third-party release exactly. Converting them to BF16 reproduces the local BF16 checkpoint's outer tensors exactly. [Audit](audit.json)

The two releases differ even within the retained BF16 projections. Across the 20 blocks, all K weights and biases agree with the local teacher. The public NVFP4 V weights and biases also match it. The official INT4 checkpoint changes 100,263,196 of 100,352,000 BF16 V-weight values and 44,758 of 44,800 V-bias values. A least-squares multiplier fitted separately to each V output channel ranges from 0.859 to 273.51 across the model. After applying it to the teacher V weight, each block's relative Frobenius residual lies between 0.00164 and 0.00166. Applying those same weight-derived gains to the biases gives relative residuals between 0.00155 and 0.00185. These measurements describe model tensors before inference. Their downstream compensation and influence on FID require additional evidence. The registered contrast therefore measures whole checkpoint performance.

The original `1.0.2+torch2.7` extension contains 168 BF16/INT4 GEMM specializations in its SM120a cubin, including 24 with the LiteLA epilogue. Disassembling a general specialization and a LiteLA specialization yielded 6,032 and 3,504 instructions respectively. Both contain `IMMA.16832.S8.S8` and `HMMA.16816.F32.BF16`. The scientific label is **SVDQuant packed W4A4 INT4, S8 MMA on SM120a**. Native NVFP4 has a different numerical format and execution path. [Full kernel symbols and instruction counts](audit.json)

The upstream card recommends pre-50-series GPUs. The wheel's general hardware compatibility helper rejects INT4 on SM120, yet its SANA single-file loader uses its own path. Explicit `precision='int4'` flows to `use_fp4=False`. The loader creates a BF16 model from checkpoint metadata, initializes the compiled SANA module, and calls its dictionary loader with the original tensors. The distributed loader, extension and model remain intact. Successful execution on an RTX 5090 requires the registered smoke test. [Pinned loader and extension hashes](protocol.json)

## Development evaluation

The protocol uses 400 previously evaluated MJHQ prompts, 40 per category, with fixed seeds and real JPEGs. It binds the same 1024 px BF16 VAE, batch size 1, 20 DPM-Solver steps, CFG 4.5, cached embeddings, generation TF32 settings and Clean-FID extractor as the completed NVFP4 studies. A CPU replay authenticated both prior ordinary feature banks against the original generated PNGs, matched all sample IDs, and verified identical real-feature arrays. The public NVFP4 donor has FID 103.03051 and the exact-half NVFP4 donor has FID 102.85877. These are existing development scores. The protocol records official INT4 FID only after real RTX 5090 execution. [Registered protocol](protocol.json)

The isolated smoke process profiles the first native transformer forward and checks the trajectory for 20 steps on the first panel row. It requires 120 INT4 GEMM launches including 20 LiteLA launches, zero FP4 GEMM launches, valid cached CFG branches, finite tensor values, and a nonconstant RGB image. A process crash or failed check records the exit status and diagnostic log. Successful smoke permits 400 ordinary official images. The primary contrast is public NVFP4 minus official INT4. The secondary contrasts cover exact-half minus each released checkpoint. All three use the same ten balanced delete-groups and a paired approximate t(9) interval. Original-wheel INT4 and public NVFP4 timings use one interleaved three-warmup, ten-measurement session. Exact-half uses its previously verified timing from a separate rebuilt-extension session.

From the repository root, use the installed original Nunchaku wheel and exclude the isolated rebuilt Nunchaku source from `PYTHONPATH`.

```bash
export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_official_int4_download.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_official_int4_audit.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_official_int4_fid.py prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -v test_sana_official_int4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/fid_research/sana_official_int4_fid.py smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/fid_research/sana_official_int4_fid.py run
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/fid_research/sana_official_int4_fid.py verify
```

`confirmation.json` holds the measured FIDs, contrast intervals and timing-session identities. `latency.json` holds synchronized raw timing samples. CPU verification replays the image and feature receipts before writing `verified.sha256`.
