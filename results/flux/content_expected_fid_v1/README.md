# Expected image FID with content-token T5 pooling

Excluding padding from the gain router's T5 mean reduced cross-model decision disagreements from **80 to 31 of 256 prompts**. After fitting the router with the same expected whole-image FID objective, its matched-reference FID increased from **134.16409 to 135.41150** on FLUX.1-schnell and from **131.67521 to 133.52799** on FLUX.1-dev. The smaller discrepancy between the two models' inputs and decisions did not translate into better observed image FID on either historical panel. Both FID differences have paired intervals spanning zero.

## Fixed inputs and objective

The prior source policy pooled all 256 schnell or 512 dev hidden positions. The variant averaged only the positions enabled by the physical local T5TokenizerFast attention mask, including EOS. It used the same ordinary cached BF16 hidden values and an FP64 reduction. Original Diffusers generation fed padded token IDs to the T5 encoder without an attention mask. The intervention changes which contextualized outputs the gain router averages. The image generator still receives the complete unmodified conditioning.

The pretrained schnell context projection precedes fold-local PCA and endpoint-credit initialization. All three are folded where applicable into the final raw-mean 4,096-weight linear rule and intercept. The decision uses the original positive-logit threshold. Training used the original 128 schnell custom rank-32 native unit/high PNG pairs and 2,500 independent real references. One physical PNG per prompt formed each hard-bank FID. Each Bernoulli update queried two such whole-bank FIDs that differ by one actual endpoint replacement. All 40 updates, optimizer settings, sampling counts, seeds, folds and warm-start procedure match the full-position experiment. Each 96-prompt training subset supplied its own image bank, endpoint-credit fit and PCA. The final head was fitted on all 128 and frozen before either 256-prompt evaluation.

## In-sample and out-of-fold fit

All values in this table use 128 actual native image selections against the same independent 2,500 real features.

| Hard routing rule | Pooled out-of-fold FID | High / 128 | All-128 fit FID | High / 128 |
| --- | ---: | ---: | ---: | ---: |
| Unit | 170.34985 | 0 | 170.34985 | 0 |
| High | 170.70677 | 128 | 170.70677 | 128 |
| Original full-position T5 endpoint credit | 169.68552 | 60 | 167.15169 | 60 |
| Original full-position expected FID | 169.83060 | 54 | 166.98459 | 55 |
| Content-position expected FID | 169.95151 | 71 | 165.04760 | 69 |

Against the original expected-FID head, the content model's hard FID change was **−1.93700** on the 128 prompts used to fit its final coefficients and **+0.12092** for the pooled out-of-fold decisions. Their approximate delete-group ranges were [−3.87313, −0.00086] and [−3.06911, +3.31094]. Deletions keep the full real2500 fixed. Each estimate conditions on the fitted policies and these eight equal groups of prompts.

On the fitting prompts, 128 paired Monte Carlo draws estimated the content policy's expected FID before and after optimization as 167.40314 and 165.72394 (change −1.67920, paired MC SE .05081). Full-position equivalents were 169.05160 and 167.88540 (change −1.16620, SE .06213). These errors reflect the random choices of actual endpoint images conditional on the observed fit panel and the policies.

## Historical holdouts

Both models were scored on the same 256 disjoint historical prompts and matched real JPEGs. Schnell used four denoising steps on a custom iterative rank-32 native checkpoint; dev used 50 steps on official native rank-32 weights. Each rule chose between unit and 1.0625 feed-forward UP gain. Dev used exactly the schnell-trained 4,096 weights and intercept with its own native cached hidden states. All FIDs are computed from complete ordinary PNG endpoint selections. Numeric point estimates for the static endpoints and previous full-position policies reproduce the physical donor studies.

| Policy | Schnell FID / high count | Dev FID / high count |
| --- | ---: | ---: |
| Unit | 135.13127 / 0 | 131.98156 / 0 |
| High | 134.68229 / 256 | 133.02644 / 256 |
| Earlier full-position T5 | 134.56960 / 135 | 131.82287 / 119 |
| Original full-position expected FID | 134.16409 / 128 | 131.67521 / 112 |
| Content-position expected FID | 135.41150 / 134 | 133.52799 / 143 |

The following paired differences are content minus comparator. Each of the eight paired deletion groups removes the same 32 generated prompts and their real JPEGs, seed 20261208.

| Comparator | Schnell ΔFID [approx. t95] | Dev ΔFID [approx. t95] |
| --- | --- | --- |
| Full-position expected FID | +1.24741 [−0.68332, +3.17815] | +1.85278 [−1.18909, +4.89464] |
| Earlier full-position T5 | +0.84190 [−0.99356, +2.67737] | +1.70511 [−1.20456, +4.61479] |
| Unit | +0.28023 [−2.22757, +2.78804] | +1.54643 [−0.54218, +3.63504] |
| High | +0.72921 [−1.49799, +2.95641] | +0.50155 [−2.03415, +3.03725] |

## What changed in the router

The schnell training examples averaged 47.67 enabled positions, with three truncated to 256 including EOS. The historical schnell examples averaged 43.30 enabled positions, range 3–256 with four truncated. Dev averaged 45.14, range 3–433 with no truncation. Every row receipt binds the tokenizer and vocabulary, original prompt and cache file, raw BF16 hidden values, all-position and content means, actual input IDs, mask identity and valid length.

Across native model caches on identical historical prompts, the mean cosine between pooled T5 vectors rose from .96131 with all positions to .98472 with content positions. Their mean relative L2 discrepancy (using dev norm) fell from .29798 to .17376. Despite this greater agreement, the fitted content rule changed **116** schnell decisions and **123** dev decisions from their respective full-position baselines. As a count-only control, feeding content means to the *original* full-position coefficients produced only 8 cross-model switches; refitting those coefficients for the new input changed 114 schnell and 109 dev decisions. No additional FID candidate was selected from this control.

The predeclared secondary 2,000 comparison **closed**. Both gains were used and cross-model switches fell below 80, but content did not improve on unit, high or the original full-position expected-FID rule on schnell256. No prospective 2,000/5,000 image bank, new GPU generation, or latency measurement entered this analysis.

## Reproduction

From the repository root, with the registered tokenizer, conditioning caches, physical image/feature sources, and native context projection available:

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor
unset MKL_NUM_THREADS
.venv/bin/python scripts/fid_research/flux_content_expected_fid.py register
.venv/bin/python scripts/fid_research/flux_content_expected_fid.py train
.venv/bin/python scripts/fid_research/flux_content_expected_fid.py development
.venv/bin/python -m unittest test_flux_content_mask test_flux_content_expected_fid
```

[Preregistered design](design.md) · [Exported classifier, training folds and FIDs](selection.json) · [Paired holdout FIDs and decisions](development.json)
