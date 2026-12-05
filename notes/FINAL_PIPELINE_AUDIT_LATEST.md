# Final pipeline read-only audit

2026-12-06, agent `final_pipeline_audit`. No GPU work, no experiment restart, no process termination, and no source/evaluation/runtime edits were performed. The only tool cell terminated was the hanging app running-summary call. This note is an audit, not final test evidence.

## Result

I found no deterministic startup/configuration error in the current **batch1** `after_confirmation → freeze_confirmed_campaign → execute_frozen_campaign` path. A complete128 confirmation is still required before execution. The checked source configs currently share matching generation protocols and unchanged runtime hashes. One concrete interruption/recovery defect remains in the generator invoked by the final runner.

## Actionable recovery defect

**P2 — Interrupted single-image writes are permanently accepted as complete on resume.** `scripts/run_experiments.py:181–197` skips an existing PNG based only on `Path.exists()` and writes each new PNG directly to that final path. A process interruption while `image.save(destination)` is writing leaves a truncated PNG which every later `run_frozen_evaluation.py --execute` skips. Scoring then fails when PIL decodes it, and rerunning the otherwise resumable final driver does not repair it. A related recovery path, deleting/regenerating a previously timed image, appends another timing record; `plot_campaign.py:29–31` can then reject duplicate measured filenames even though final latency comes from the separate benchmark.

The minimal repair is in the orchestration/generation script, not frozen `src/blackwell_quant` runtime: publish PNGs with a temporary file plus atomic rename; resume only a decodable image with its matching timing record; replace timing records by filename atomically rather than appending duplicates when regenerating. An interrupted image/timing pair should be regenerated together. This does not require changing model outputs, quantizer code, evaluation code, or their frozen hashes. No corrupt final PNG was observed: test5000 has not started, so this is a reproducible code-path defect triggered by interruption, not a claim that existing evidence is invalid.

## Checks completed

- AST parsing passed for the six final driver/report scripts and `after_confirmation.py` was read in full.
- Read the final runner, selection validation, `score_runs.py`, `benchmark_frozen_runs.py`, `plot_campaign.py`, batching identity checks, the called generator, and relevant evaluation/runtime code.
- Existing PixArt BF16/SVD/GPTQ configs and SANA/FLUX planned controls have matching model/resolution/steps/encoder/runtime/package/timing protocols within each model. All inspected source runtime hashes match the current files.
- Test manifest contains 5000 unique IDs and all 5000 MJHQ reference paths exist. The existing `results/final_readiness.json` additionally records prior full decode and pinned-archive hash verification; this audit did not redo that expensive check.
- Freeze source ordering is stable on execute/resume: BF16, SVD baseline, winner, extra controls, deduplicated. The strongest confirmed novel method remains included if I7 chooses a control. Explicit FLUX `official_native_v2` control is retained.
- Original128 search determines selection; final score files do not enter the selection code. The full plan binds selection, test manifest, source inference identity, CUDA validation and scorer hash before generating test images.
- PixArt encoder override is preserved; FLUX fused checkpoint and activation-group arguments are passed through. Batch1 avoids the known unsupported FLUX batch path.
- CUDA scorer disables TF32 in both matmul and cuDNN, and final reporting rejects another numerical policy. It validates generated/reference image hashes and exact5000 metric IDs/counts.
- FID uses real MJHQ references. LPIPS/PSNR use paired BF16. Self-PSNR `Infinity` is a string and does not break strict JSON serialization.
- FID plotting now obtains sample IDs from scoring provenance. Dedicated latency matches the final inference identity, rather than using batch throughput.

## Interpretation limits to preserve

The final paired confidence-interval table currently compares against the SVD baseline only (`report_final.py:70–73`). Stronger controls are present in the raw table; before asserting a method advantage, explicitly compute/interpret the paired comparison against PixArt GPTQ, SANA naive, and FLUX official native as applicable. SVD-only significance would not establish superiority to those controls.

No actual5000 result, final latency, or final quality improvement has been established by this audit. No need to repeat batching, alter metric numerics, or rerun valid search images was identified.
