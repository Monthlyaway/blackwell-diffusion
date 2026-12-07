Standalone optional I5 refinement under development by research_design; no changes to existing default calibration configuration. It starts from an already calibrated I5 magnitude state, freezes its low-rank factors, and searches channel swaps using the actual joint activation+weight output residual. All source/seed/training indices remain fixed. Only native unit activation outer scale and max/6 residual quantization are accepted in this candidate. Calibration subset proposals are accepted only if the full calibration output objective also improves; no heldout selection. Exports ordinary runtime state with reordered smooth/down/residual/scales and composed permutation. No GPU work by research_design.

Implemented and CPU checked:

- `src/blackwell_quant/permutation.py`: `joint_output_permutation(R, X, trials=64, search_tokens=256, search_outputs=256, seed=0)`. Shared block swaps recompute activation and weight encoding, preserving full cross-block output terms. Final all-training-token check can revert subset-overfit proposals.
- `scripts/refine_permutation.py`: accepts existing `i5_magnitude` artifacts (or another compatible I5 grouping), composes saved permutation/smooth/down, exports native-compatible candidate and independent holdout scores. Requires exact baseline source file stat signatures. Existing baseline stays unchanged. Explicitly rejects unsupported I4/I6/GPTQ/compensated baselines.
- `scripts/check_permutation.py`: CPU synthetic independent complete-output oracle, legal FP4 export, composed transform identity, saved independent holdout score, unsupported-protocol guard. Passed with CUDA disabled. No real-model result claimed.

Example after normal I5 calibration:

```bash
PYTHONPATH=src .venv/bin/python scripts/refine_permutation.py \
  --states artifacts/calibration/pixart/i5_magnitude \
  --activations artifacts/calibration/pixart/activations \
  --heldout-activations artifacts/calibration/pixart/heldout_activations \
  --output artifacts/calibration/pixart/i5_joint_output --device cuda
```

Then generate through the same native runtime `--state-dir .../i5_joint_output`. This candidate leaves smoothing and low-rank calibration fixed to its starting I5 method; it does not claim a jointly reoptimized low-rank factorization. Extra offline seconds are recorded. Actual online gather and native timing remain required.
