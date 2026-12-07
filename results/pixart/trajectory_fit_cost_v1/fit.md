# PixArt FID40 optimization cost

Training used 40 common prompts, 20 denoising steps and 2,500 real reference images. The terminal STE readout shares the full STE reverse pass.

| Trainer | Fit queue seconds | New full images | Reverse sweeps | Denoiser reverse steps | Local K/V endpoint calls | Reused image-side VJPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full STE + terminal readout | 373.89 | 40 | 40 | 800 | 0 | 0 |
| Physical FID finite differences | 291.22 | 160 | 0 | 0 | 0 | 0 |
| Local K/V output secants | 292.69 | 0 | 40 | 800 | 4480 | 40 |

Queue stage START through COMPLETE, including model construction, source verification, scoring, passive observers and intermediate writes; bounded failed attempts are charged. The later plot, other scheduled jobs and gaps between attempts are excluded. Truncated/missing timing is null. Counts describe completed unique outputs and audited reverse sweeps; discarded work on a retry may only be visible in queue time.

The full STE stage produced the center images, feature bank, traces and image-side cotangent archives. The physical FD stage used the endpoint FIDs for its update and recomputed the center feature cotangent for its slope diagnostic. The local secant stage consumed the center traces and used archived image-side VJPs where available. Its fit gate also used the physical-FD comparison. These queue times measure incremental costs in this shared execution order.

Local FID40 direction gate: closed.

| Separate prerequisite | Queue seconds |
| --- | ---: |
| pixart-trajectory-gain-pilot | 33.62 |
| pixart-trajectory-secant-comparison | 2.39 |

| Trainer | FID100 stage | New search images | Ordinary deployment |
| --- | --- | ---: | --- |
| Full STE + terminal readout | measured | 600 | svd32 1.527 s/image · grid_center 1.537 s/image · full 1.533 s/image · terminal 1.525 s/image · svd32_kv_bf16 1.526 s/image |
| Physical FID finite differences | measured | 200 | secant 1.524 s/image · grid_center 1.520 s/image · full 1.520 s/image |
| Local K/V output secants | fit_gate_closed | 0 | fit_gate_closed |

[Fit receipts and queue boundaries](fit.json)
