# Single-image interruption recovery repair

Implemented by `final_pipeline_audit`, CPU-only. Root owns committing these files; no commit was made here.

Changed `scripts/run_experiments.py` only at the single-image output loop, and added pure I/O helper `scripts/single_image_io.py`. No `src/blackwell_quant` source, scoring implementation, running process, existing research image, or existing timing file was edited.

- PNGs are saved with explicit `format="PNG"` to a sibling temporary file and atomically renamed into place. Failed save/publication cannot expose a partial destination.
- A generation row is skipped only if its timing filename/seed match, it has a finite positive elapsed time and no capture hooks, and PIL both verifies and fully decodes the PNG.
- Missing/corrupt images and images without matching timing are regenerated. Existing keyed timing entries are atomically replaced, preventing duplicate rows during recovery or repeated capture.
- Fresh timing entries append in O(1) per image. Only repairs rewrite the full keyed JSONL; ordinary5000-image generation does not incur O(N²) rewrites. Interrupted legacy appends are recovered only when the malformed JSON is the unterminated final line. Malformed middle or newline-terminated records fail explicitly.
- Valid existing JSONL lines preserve their original bytes; an entirely skipped valid run never rewrites its timing file. Sampling and the measured generation timing scope are unchanged. Capture continues to execute every requested image and marks its timing records as capture.

Validation: `CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_single_image_recovery.py --output results/single_image_recovery_validation.json` passed **13 CPU synthetic fault-injection checks**. They cover missing/corrupt images, orphan/missing timing, seed mismatch, interrupted PNG publication (both existing and new destinations), interrupted atomic timing replacement, successful retry, duplicate-free keyed restoration, preservation of unrelated original bytes, truncated-tail recovery, rejection of malformed middle/complete final lines, newline-less valid legacy records, capture handling, and5000 append operations without whole-file rewrites. All synthetic images and JSONLs were confined to an automatically removed temporary directory.

Read-only compatibility check additionally decoded the first two existing BF16 images from each of PixArt, SANA, and FLUX using copied timing files. All six images were accepted; original PNG hashes, original timing bytes, and copied timing bytes remained unchanged. AST parsing passed for all three changed/added Python files; the targeted `git diff --check -- scripts/run_experiments.py` passed. A workspace-wide whitespace check reported existing generated CSV CRLF/nvidia-smi formatting outside this task; none was changed.

Evidence: `results/single_image_recovery_validation.json`, including helper/runner hashes and unchanged hashes for all five frozen generation runtime files plus `evaluation.py`. These checks establish output recovery behavior only, not image-generation quality or final5000 completion.

Root follow-up: lossless PNG compress_level=1 selected after actual18-search-image CPU probe (results/png_encoding_probe.json). Mean save time0.06592s versus0.17293s atlevel6; all decoded RGB exact; about7.2% larger files in this sample. Existing valid images remain unchanged. All13 recovery checks reran successfully after this I/O-only change. Do not count this as model inference speedup.
