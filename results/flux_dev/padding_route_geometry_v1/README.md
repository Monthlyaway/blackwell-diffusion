# Which T5 terms moved the frozen FLUX routers?

On the same 256 historical MJHQ prompts, the padding hidden-state term alone moved the expected-FID logit across its original threshold on **76 of 80** observed switches. It moved the older projected-T5 cost across its threshold on **69 of 72**. Changing only the active-token fraction in the symmetric decomposition crossed on 8 and 7 switched prompts, respectively. Changing only the active-token hidden-state term crossed once for each head. [Original transfer](../schnell_policy_transfer_v1/README.md)

| Frozen head | High endpoints at 256 → 512 | Unit → high / high → unit | Switches | Also switches for other head |
| --- | --- | --- | ---: | ---: |
| Expected-FID | 128 → 112 | 32 / 48 | 80 | 68 |
| Older projected T5 | 135 → 119 | 28 / 44 | 72 | 68 |

The expected-FID logit chooses high above zero, with intercept −3.7730189157. The older cost chooses high below zero, with intercept +4.3881703531. There were no zero ties. Original margins and scores reconstructed from partition means agreed within 2.5 × 10⁻¹⁴. There were 12 expected-FID-only switches, four older-T5-only switches, and 172 prompts retained both decisions.

## Paired terms

For each head let f be the fraction of positions that carry text or EOS, c the mean projection onto its weight among those positions, and p the corresponding mean at pad positions. The original score is f c + (1−f)p + intercept. The 512-minus-256 change splits exactly into Δf × (average c − average p), average f × Δc, and (1−average f) × Δp. The averages use the two endpoints with equal weights, equivalent to averaging all six factor replacement orders. Each table cell gives the signed mean / mean absolute contribution in that head's own units. Shares use the sum of absolute values of all three terms across the indicated rows.

| Head and rows | Identified rows | Active fraction | Text + EOS mean | Pad mean | Pad share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expected-FID, switched | 80 | −0.635 / 0.637 | +0.011 / 0.063 | +0.419 / 4.362 | 86.2% |
| Expected-FID, stable | 172 | −0.188 / 0.256 | +0.009 / 0.038 | +0.008 / 1.921 | 86.7% |
| Older T5, switched | 72 | +0.554 / 0.555 | −0.011 / 0.058 | −0.300 / 3.472 | 85.0% |
| Older T5, stable | 180 | +0.271 / 0.291 | −0.012 / 0.042 | −0.360 / 1.510 | 81.9% |

The pad term agreed with the direction of the complete shift on 77/80 and 71/72 switched rows. On unit-to-high switches its mean was +5.791 for expected-FID and −4.755 for older T5. On the reverse switches these were −3.162 and +2.534. Its 10th, 50th and 90th percentiles over switches were [−5.279, −1.496, +8.307] for expected-FID and [−6.507, +1.309, +3.937] for older T5. Among the 172 and 180 identified stable rows, the pad term alone would also have crossed on two and four, respectively. Individual term crossing counts can overlap.

## Token support and interpretation

Untruncated lengths ranged from 3 to 433 tokens including EOS, with median 31. For expected-FID, median length was 45.5 among switches and 26.5 among stable prompts. For older T5 these medians were 38.5 and 27.5. Across all 256 prompts, Spearman correlations between length and absolute full-score drift were 0.285 and 0.205. On 252 prompts with pad positions at both lengths, length correlations with the magnitude of the fraction term reached 0.672 and 0.736.

A tokenizer-only preflight identified four long prompts before any scalar decomposition ran. Their untruncated lengths were 271, 373, 433 and 417. At length 256 the input retained the first 255 token IDs followed by EOS, leaving no pad position. At length 512 all four fit. Across the other 252 prompts, the entire 256-token prefix, including right padding, matched at both lengths. All 256 had matching mask prefixes. All four truncated prompts kept the high decision under both heads. Their margins and exact changes in active and pad mass per sequence position are present in the data. A conditional pad-state mean cannot be estimated in their 256-token representation, so the three-way attribution uses the 252 supported prompts, which include every switch. [Frozen design](design.md) · [Token support clarification](token_support.md)

Both tokenizers were instantiated from the authenticated local T5TokenizerFast assets. Their byte hashes agree, and the cache provenance receipts give the same T5 encoder shard hashes. All 512 embedding files and raw BF16 hidden-state tensors were rehashed. The installed eager FluxPipeline passes the token IDs to T5 without the tokenizer attention mask. In the installed T5 encoder, an omitted mask becomes all ones. Pad positions therefore both participate in encoder self-attention and enter the full-mean router readout. A change in their projected hidden-state mean can reflect content and length effects anywhere upstream. The algebra cannot establish what would happen if the encoder itself masked those positions.

The JSON records ordered per-prompt hashes, scores, active and pad projections, the exact two-term mass split, summaries and seven quantiles for each direction. Reproduction uses CPU with CUDA hidden, HF_HUB_OFFLINE=1, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, TOKENIZERS_PARALLELISM=false and PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor. Run the analysis from the repository root, then run its unit tests alongside test_flux_schnell_dev_transfer. [Result](result.json) · [Analysis](../../../scripts/fid_research/flux_padding_route_geometry.py) · [Tests](../../../scripts/fid_research/test_flux_padding_route_geometry.py)
