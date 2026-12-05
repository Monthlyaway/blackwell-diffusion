# Independent runtime review (CPU only)

Reviewed current runtime, run_experiments, campaign, calibration API, and installed Diffusers PixArt/SANA source. No GPU use.

Confirmed API matches: PixArt and SANA encode_prompt return (prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask), which runtime caches correctly. SANA complex_human_instruction must match __call__ default; runtime does this. SANA FFN pointwise convolution conversion preserves NCHW→NHWC token order and excludes depthwise convolution. Text-stream FLUX and cross-attention K/V are excluded from I6 by explicit names.

Actionable issues reported to root (root owns these files):

1. `scripts/campaign.py` capture resume checks only existence of manifest.json. Old capture from another encoder/runtime/protocol survives changes and goes into new calibration. Verify capture metadata (encoder provenance, runtime fingerprint, resolution, steps, exact prompt/seed rows, token/spatial budgets), all recorded layer files, and expected call counts before skip; refuse stale data or regenerate to a new location.
2. `scripts/run_experiments.py` replaces the saved manifest with only the current row subset while retaining all previous images. A later run can accept an existing image whose filename is absent from the truncated previous manifest, then skip it without verifying prompt/seed. Preserve a complete immutable generated-row registry, or reject every pre-existing PNG unless its exact row can be verified. Also reject PNGs lacking config/manifest provenance.
3. Campaign defaults omit the newly implemented `naive_unsmoothed`, `naive_gptq`, `svd_iter_r32+gptq` strong baselines. Add these before real comparisons; rank16/rank8 and I4 group sweep can be explicitly scheduled afterward.

Encoder provenance was added concurrently by root and is now included in generation resume immutables; this is correct.

4. Runtime silently ignores supported calibration configuration overrides: `activation_round_scale_first=True` is allowed by `--config-json`, but reference always passes False and native has the fixed unrounded convention. `spatial_tile` similarly calibrates configurable tiles but runtime hardcodes tile=2. Reference should honor exported settings; native should explicitly reject unsupported settings, rather than run a different algorithm. Defaults (False, tile2) are aligned, so the current planned default campaign is unaffected.

Follow-up verification: root has now fixed issues 1–3 (capture protocol validation, persistent generated-row registry with orphan-PNG rejection, stronger default baselines). The configurable activation-rounding/spatial-tile mismatch in item 4 still needs an explicit runtime guard or honoring the settings; default campaign remains aligned.
