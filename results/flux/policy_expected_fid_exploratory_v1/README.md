# FLUX.1-schnell gain routing trained on expected image FID

A frozen text-dependent rule scored **134.16409** on 256 previously studied MJHQ prompts. Each prompt selected its existing unit-gain or high-gain native PNG. Compared with fixed high gain, FID fell by 0.51821. The paired 95% interval spanned −2.30306 to +1.26664. The previous projected-T5 rule scored 134.56960. The new rule changed 11 of its 256 decisions and used high gain on 128 prompts. These are exploratory results on the historical panel.

| Frozen policy | Hard routed FID256 vs 256 real JPEGs | New policy minus comparator | Paired 95% interval |
| --- | ---: | ---: | ---: |
| Expected-FID policy | 134.16409 | | |
| Prior projected-T5 rule | 134.56960 | −0.40551 | [−1.28475, +0.47373] |
| Fixed feed-forward gain 1.0625 | 134.68229 | −0.51821 | [−2.30306, +1.26664] |
| Fixed gain 1 | 135.13127 | −0.96718 | [−2.60378, +0.66942] |
| Prior pooled-CLIP rule | 135.28706 | −1.12297 | [−3.27311, +1.02717] |
| Official Nunchaku checkpoint | 135.72293 | −1.55884 | [−6.54395, +3.42626] |

Both gain endpoints use the custom rank-32 Nunchaku FLUX.1-schnell deployment at four denoising steps and 1024 pixels. For each gradient estimate, other prompts choose between their two actual generated images according to the current Bernoulli text policy. Switching one sampled prompt gives two complete routed image banks. Their FID difference is multiplied by the derivative of that prompt's probability. The optimizer uses six fit-only principal components of projected T5 text and a seventh direction from the previous FID credit model. The hard deployment selects high gain at strictly positive logit. The training and confirmation rules were fixed before the empirical fit; the earlier switch-sign experiment remains archived separately.

On the 128 fitting prompts against 2,500 independent real images, 128 common random draws estimated the stochastic training FID at **169.05160 before optimization and 167.88540 afterward**. The paired Monte Carlo change was −1.16620 with standard error 0.06213. This error measures random route sampling conditional on the fitting images. The deterministic full-fit rule scored 166.98459. Four-fold cross-fitting gave 169.83060 for the new policy, 169.68552 for the old T5 policy, 170.34985 for fixed unit and 170.70677 for fixed high. Each validation prompt used a PCA, warm start and policy fitted on the other 96 prompts.

The measured historical rule beat both static gain endpoints and uses both choices, satisfying the registered criterion for a prospective 2,000-prompt comparison. The FIDs above combine pre-existing ordinary PNGs. They provide no direct observation of fresh adaptive-generation latency or run-to-run variance.
