# Final quality–latency summary renderer

Implemented `scripts/plot_final_summary.py` as a CPU-only matplotlib renderer.
After `report_final.py` has produced a real completed report, run:

```bash
.venv/bin/python scripts/plot_final_summary.py \
  --report results/reports/final5000/report.json
```

The output directory defaults to the report directory; `--output` can override it.
Outputs are `quality_latency_summary.png`, `.pdf`, and `.json`. The figure has one
row per complete included model, three quality columns (FID, ImageReward,
CLIPScore), and separate method legends to avoid overlapping point labels.
Within a model, method colors and marker shapes agree across all three columns.
All plotted coordinates preserve the exact report values. Horizontal lines show
the observed minimum and maximum of the 10 dedicated single-image calls; they
are explicitly labeled descriptive ranges, not confidence intervals. The figure
does not construct a frontier or infer FID uncertainty or meaningful speedups
from tiny timing differences. Timing exclusions and GPU identity are visible.

Before rendering, the script rejects exploratory scope, missing or duplicate
models/methods, incomplete frozen configurations, counts other than 5,000,
reference execution, batched latency, and changed source hashes. It checks each
quality mean against its hashed metrics file, all 5,000 scored IDs and individual
ImageReward/CLIPScore IDs, and exact latency statistics against the matching
10-call hashed benchmark. The adjacent JSON retains original report records,
source/report/renderer/figure SHA256 values, plotting coordinates and style keys.
The upstream full image/protocol audit remains the responsibility of
`report_final.py`; this renderer does not read or rescore images.

Validation used disposable, explicitly synthetic fixtures under `/tmp`, with
"SYNTHETIC LAYOUT CHECK ONLY" watermarks on every rendered test figure. A
three-model/13-method layout (39 exact plotted points), single-model layout,
PNG/PDF output, CLI provenance output and 16 invalid-input rejection cases
passed. Both layouts were visually inspected: method labels and axes do not
overlap. Python syntax compilation passed. All synthetic files were removed
after inspection. No partial test metrics or actual test images were read; no
GPU work ran.

At implementation time `results/reports/final5000/report.json` did not exist.
Thus these checks establish renderer and validation behavior only. The real
5000-image output still needs to be generated and visually inspected after the
campaign produces its actual report. No synthetic result was stored as research
evidence, and the final-only CLI has no exploratory or fixture bypass.

Root integration: `report_final.py` now invokes the renderer after completing its actual5000 checks and writing the real report. It also renders all frozen methods on the first six canonical test rows, chosen in `results/final_visual_examples_policy.json` before any final metric file existed. `render_comparison.py` validates the fixed policy and each run's prompt/seed manifest, and preserves full prompts plus source hashes. The policy/rendering path passed a CPU check using six already generated SANA BF16 images; wrong indices were rejected and temporary preview files were removed (`results/final_example_renderer_validation.json`). No partial aggregate quality was scored. The live queue will load the updated report script when its first model completes; no GPU process was restarted.
