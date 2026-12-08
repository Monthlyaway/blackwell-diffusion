# FLUX.1-schnell conditional routing and image FID

Each of 128 training prompts has two ordinary 1024-pixel images from the custom rank-32 Nunchaku deployment, captured at unit and 1.0625 feed-forward UP gain. Attention gain is one. Each routed bank includes exactly one physical PNG feature row per prompt. All training FIDs below use the same 2,500 real reference images. The prior T5 policy was fitted on these same training prompts.

| Context for the other 127 prompts | Realized image FID of the full 128-row bank | Single-prompt gain preferences differing from the T5 context | Spearman correlation of single-prompt FID changes with T5 context |
| --- | ---: | ---: | ---: |
| All unit | 170.34985 | 8/128 | 0.9772 |
| All high | 170.70677 | 8/128 | 0.9779 |
| Prior T5 hard route | 167.15169 | 0/128 | 1.0000 |
| Eight category-balanced random hard routes | 169.59255–171.34804 | 6–12/128 | 0.9705–0.9834 |

For each context and prompt we exchanged just that prompt's image and measured the full image-bank FID difference, always high minus unit. The signed cost changed on average by 0.01917 FID between all-unit and T5 contexts and by 0.01866 between all-high and T5 contexts. The median absolute cost in the T5 context was 0.07678. The balanced contexts reversed the preferred gain for a mean 6.45% of prompts. Across all eleven contexts, 20 distinct prompts changed sign at least once. In the T5 context 52 of 128 individual single-image comparisons favored a gain different from the fitted text policy's choice. These individual changes do not add to the FID of a joint route.

Before measuring switch costs, we registered an 8% mean reversal criterion for pursuing context-dependent policy updates. The observed fractions were 6.25% for each static comparison and 6.45% across random contexts. The study closed at the training diagnostic. The table gives realized image FIDs from existing PNGs. The expected-FID method has no measured win, deployment latency, or independent 2,000-prompt result in this study.

The estimator computes the exact conditional derivative with respect to one Bernoulli logit while sampling the other choices from the current policy. Small-bank enumeration, differentiation of the exact expectation, central finite differences, zero-credit controls, and an independent Gaussian FID implementation verify the arithmetic. The frozen training protocol and per-prompt responses are in `protocol.json` and `diagnostic.json`. The zero-promotion decision is in `selection.json`.
