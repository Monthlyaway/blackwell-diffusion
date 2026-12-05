# Cross-model search signal, 2026-12-06 03:45

Verified existing32-image scores: SANA I3output1.374499 vs SVD1.299677, naive1.348746, BF161.372319. PixArt I2 discreteFFout1.070143 is above SVD1.063514 by only .00663; it should enter128 alongside I3 and other close candidates. No heldout-test claim.

Across original per-layer calibration manifests, I3 heldout-MSE ratio medians are PixArt .931315 (229/280 improving), FLUX .921713 (251/304), SANA1.004419 (92/200). Image-level signal ordering differs: SANA has largest search IR difference, FLUX and PixArt little mean change. This is evidence to treat local MSE as a proxy for proposing candidates, not a reliable ranking of final generation quality. Per-layer sums/medians ignore differing scales, network sensitivity and trajectory drift, so they are not a substitute network error metric.

Root inspected fixed first6 SANA comparisons at results/reports/sana_search1024/i3_comparison.png. Semantic scenes stable across configurations; I3 palm-leaf sample has conspicuously brighter background/composition. No visible broad collapse and no basis to conclude all I3 images superior. Selection indices were fixed independently of reward.

Next finite decision: finish predeclared phase/I5 followups, confirm promising candidates on original128, freeze, evaluate official5000. Do not chase more MSE refinements without a new image-quality signal.
