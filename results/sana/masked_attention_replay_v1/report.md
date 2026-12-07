# SANA masked K/V attention replay

Per-prompt centering reduced positive-branch, K-only attention-output MSE by 26.35% against the native SVD32 baseline, compared with 21.76% for the equal-CFG fit. The centered fit improved on the equal-CFG fit for 6 of 8 prompts and 18 of 20 denoising steps. These measurements use fixed queries from pretrained BF16 trajectories. Image FID is evaluated in the separate native generation experiment.

| Counterfactual, opposite projection held at BF16 teacher | Baseline MSE | Candidate MSE | Change | Blocks improved | Prompts improved | Steps improved | Range across prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Positive K, equal-CFG fit | 6.24868e-5 | 4.88868e-5 | −21.76% | 16/20 | 7/8 | 20/20 | −55.76% to +6.66% |
| Positive K, per-positive-prompt centered fit | 6.24868e-5 | 4.60239e-5 | −26.35% | 18/20 | 7/8 | 20/20 | −64.70% to +4.04% |
| Positive V, equal-CFG fit | 1.87769e-6 | 1.63956e-6 | −12.68% | 20/20 | 8/8 | 20/20 | −18.55% to −6.22% |
| Empty-negative V, equal-CFG fit | 3.70786e-7 | 1.23846e-7 | −66.60% | 20/20 | 8/8 | 20/20 | −66.60% for every prompt |

The empty negative caption has one active token, giving it softmax weight 1 for every query and head. The BF16 teacher V, baseline-K replay and both fitted-K replays yielded exactly the same attention output on all 22,400 sampled negative queries. The largest absolute difference was zero before rounding. Positive captions had 10–13 active tokens and contributed 19,200 sampled queries.

## Inputs and numerical scope

The eight pre-existing QDiff holdout prompts are disjoint by ID and normalized text from the 250 fitting and 60 diagnostic prompts. Each of 160 archived denoiser calls per block provided 13 uniformly spaced image rows, seven from the negative CFG branch and six from the positive branch. Replay computes BF16 teacher Q from the corresponding archived block, prompt, denoising step, and image row. It applies each branch's true caption mask, projects K and V with the authenticated BF16 teacher or the CPU-decoded native NVFP4 candidate, and computes scaled dot-product attention independently in 20 heads of 112 channels. Accumulation uses FP32 on CPU followed by BF16 rounding, before the output projection. MSE is averaged equally across blocks, prompts and steps, with the same query rows across counterfactuals.

The replayed teacher matches the separately captured GPU BF16 input to the output projection with pooled relative L2 error of 0.0249% on the negative branch and 0.1332% on the positive branch. The largest per-block positive discrepancy is 0.3083%. Quantized-query error, feedback into subsequent denoising steps, divergent student trajectories and kernel latency are outside this replay. Earlier raw projection-error diagnostics used a different 60-prompt population.

The stage registrations bind the specific query/output archives, encoder caches, teacher, factor bank, branch ordering and CPU implementation. Full per-block, per-prompt, per-step and per-branch MSE arrays are in [centered_mse.safetensors](centered_mse.safetensors). Percentage ranges, paired counts and teacher agreement are in [centered.json](centered.json). After updating the centered bank's filename binding, the separately repeated equal-CFG replay returned bit-identical MSE arrays. Its original registration is preserved in [original_registration](original_registration/).
