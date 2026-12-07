# Final status read-only audit — 2026-12-06

Agent `final_status_audit`; no GPU work, no process interruption, and no source, frozen plan, configuration, or metric changes. Only this note and `results/report_assembly_search128_probe.json` were written.

## Findings

The suspected strict-JSON failure from BF16 PSNR is **not present**. The evaluator `_summary` saves nonfinite PSNR as the literal string `"Infinity"`; `report_final.py` copies that string into each record. The separate float conversion is used only for comparison inputs, where nonfinite pairs are skipped before bootstrapping. All three actual BF16 search128 metric files use the string representation.

A CPU probe used the real source runs of all 13 frozen configurations, their actual 128-image metrics, and the unchanged comparison loop extracted from the AST of `scripts/report_final.py`. The probe executed 137 metric comparisons, checked the LPIPS preferred direction and exclusion of nonfinite PSNR differences, then successfully serialized the full assembled records with `allow_nan=False`. The SANA records matched the actual dedicated single-image benchmark. FLUX and PixArt dedicated benchmarks do not exist yet; their probe timing fields therefore use their actual search generation timings. Those fields are only assembly-test inputs and are not final latency evidence. Search FID is absent; no value was fabricated, and the complete final report entry point was not bypassed or presented as tested5000. Evidence: `results/report_assembly_search128_probe.json`, including the report source hash and each actual metric-file hash. No `report_final.py` repair is warranted for the suspected Infinity issue.

All three current frozen plans pass direct manifest, selection, 13 source-config, runtime and CUDA validation/scorer hash checks. Plan hashes checked:

- SANA `88fe5aa8ea74f8f3e571957da9747716192dde5fd8c395df2fd0c53b9fccec07`
- FLUX `5ea2a99a1cc41b37cc357ccf46242e6090bc9d81f006e2a087647829459041a8`
- PixArt `22ffed90046dceac3afbe3cb3bc2c3b046e712d8b339d2a55206ff06447cf21b`

The current final path preserves the required controls and matches the planned batch1 inference identities to dedicated timings. Final report validation requires all five metrics to have count5000; all per-image metrics must contain the exact unique test IDs, and scored generated/BF16 image hashes are rechecked. Final quality files were still absent during this audit, so this is not evidence that final scoring or its full report has completed.

## Remaining interruption boundary

The previous image/timing atomic-write issue is fixed. A distinct, smaller metadata boundary remains: `run_experiments.py:123–124` overwrites existing `config.json` and `manifest.json` directly on every resume. An interruption during either write can truncate metadata, after which the next run fails while reading it at lines105/111, before the new image-recovery helper is reached. `state_fingerprint` likewise directly rewrites its reusable JSON cache at line41 and parses it unconditionally at line31. No corrupted current metadata was observed. This does not silently invalidate quality, and it does not prevent uninterrupted completion; it limits automatic recovery after an interruption at these specific writes. A future safe repair would atomically replace these JSON files, with a cache-only rehash fallback for malformed fingerprint caches. Do not discard or silently reconstruct scientific generation provenance.

## Scope

Read `notes/LIVE_HANDOFF.md` newest entry, the previous final-pipeline audit, frozen/execute/report/benchmark/score orchestration, generation metadata and the single-image recovery helper. No reason to restart the sole GPU queue, regenerate valid images, change a frozen configuration, or modify scorer/runtime numerics was found. Full5000 FID, actual final reports, FLUX/PixArt dedicated latency and result interpretation remain pending with the root agent.
