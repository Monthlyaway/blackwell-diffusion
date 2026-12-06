"""CPU-only provenance reconstruction for three existing calibration records.

No activations are recalculated and no numerical loss is evaluated. Reconstruct
row provenance only when the saved runtime hash and constant input shape agree.
Branch slots are indices, not asserted conditional/unconditional semantics.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def summarize(labels, steps):
    calls = [row[0] for row in labels]
    return {"rows": len(labels), "distinct_prompt_step_pairs": len(set(calls)),
            "prompt_slots": sorted({i // steps for i in calls}),
            "step_slots": sorted({i % steps for i in calls}),
            "rows_per_prompt_slot": dict(sorted(Counter(i // steps for i in calls).items())),
            "rows_per_step_slot": dict(sorted(Counter(i % steps for i in calls).items())),
            "rows_per_branch_slot": dict(sorted(Counter(row[1] for row in labels).items())),
            "distinct_call_branch_token_sites": len(set(labels)),
            "repeated_sites": len(labels) - len(set(labels))}


def inspect(model, layer, include_i2):
    folder = ROOT / "artifacts/calibration" / model
    source_path = folder / "activations" / (layer + ".pt")
    baseline_path = folder / "svd_iter_r32" / (layer + ".pt")
    source, baseline = load(source_path), load(baseline_path)
    meta = source["metadata"]
    runtime_hash = sha(ROOT / "src/blackwell_quant/runtime.py")
    assert meta["runtime_sha256"]["runtime.py"] == runtime_hash
    shapes = source["token_info"]["shapes"]
    assert len(shapes) == 1 and len(shapes[0]) == 3
    batch, tokens, width = shapes[0]
    steps = source["token_info"]["steps"]
    calls = source["token_info"]["calls"]
    assert calls == steps * len(meta["prompts"])
    per_call = min(max(1, math.ceil(meta["tokens"] / calls)), batch * tokens)
    assert source["x"].shape == (calls * per_call, width)
    # This mirrors the saved runtime's row index construction, not its tensors.
    row_positions = torch.linspace(0, batch * tokens - 1, per_call,
                                   dtype=torch.float32).long().tolist()
    assert per_call > 1
    rational_positions = [Fraction((batch * tokens - 1) * k, per_call - 1)
                          for k in range(per_call)]
    assert row_positions == [int(p) for p in rational_positions]
    interior_margins = [min(p - math.floor(p), math.ceil(p) - p)
                        for p in rational_positions[1:-1]]
    spatial = baseline["split"]["spatial"]
    selected_calls = []
    if spatial:
        n = max(1, meta["spatial_tokens"] // (batch * tokens))
        selected_calls = sorted({round(i * (calls - 1) / max(1, n - 1)) for i in range(n)})
        assert tuple(source["spatial_x"].shape) == (len(selected_calls) * batch, tokens, width)
    source_key = "spatial_x" if spatial else "x"
    assert list(source[source_key].shape) == baseline["split"]["source_shape"]
    source_count = source[source_key].numel() // width

    def allcall(index):
        call, offset = divmod(index, per_call)
        branch, token = divmod(row_positions[offset], tokens)
        return call, branch, token

    def original(index):
        if not spatial:
            return allcall(index)
        frame, token = divmod(index, tokens)
        slot, branch = divmod(frame, batch)
        return selected_calls[slot], branch, token

    def state_evidence(path, state, mixed=False):
        indices = state["calibration_indices"].tolist()
        labels = [allcall(i - source_count) if mixed and i >= source_count else original(i)
                  for i in indices]
        return {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                "declared_train_tokens": state["split"]["train_tokens"],
                "coverage": summarize(labels, steps)}

    result = {"model": model, "layer": layer,
              "capture_record": {"path": str(source_path.relative_to(ROOT)),
                                 "bytes": source_path.stat().st_size,
                                 "content_hash_checked": False,
                                 "runtime_sha256_verified": runtime_hash,
                                 "manifest_sha256": sha(folder / "activations/manifest.json"),
                                 "input_shape": list(shapes[0]), "calls": calls, "steps": steps,
                                 "prompt_ids": [r["id"] for r in meta["prompts"]],
                                 "per_call_sampled_rows": per_call,
                                 "linspace_reconstruction": {
                                     "cpu_dtype": "float32",
                                     "capture_default_dtype_recorded": False,
                                     "capture_dtype_assumption": "ordinary float32 default; not authenticated by capture metadata",
                                     "integer_positions_match_exact_rationals": True,
                                     "minimum_interior_distance_to_integer": str(min(interior_margins)),
                                     "backend_boundary_review": "results/calibration_coverage_independent_review.json",
                                     "scope": "Current three shapes only; no universal CPU/CUDA equivalence claim"},
                                 "spatial_selected_global_calls": selected_calls,
                                 "spatial_selected_prompt_step": [[i // steps, i % steps] for i in selected_calls]},
              "svd": state_evidence(baseline_path, baseline)}
    if include_i2:
        path = folder / "i2_discrete_mixed" / (layer + ".pt")
        state = load(path)
        assert state["split"]["source_shape"] == [source_count + len(source["x"]), width]
        result["i2_discrete_mixed"] = state_evidence(path, state, mixed=True)
    return result


def main():
    records = [inspect("pixart", "transformer_blocks.0.attn1.to_q", True),
               inspect("pixart", "transformer_blocks.0.attn2.to_k", True),
               inspect("sana", "transformer_blocks.0.attn1.to_q", False)]
    result = {"scope": "Three existing representative layers; structural provenance only, not a new calibration or quality experiment",
              "records": records,
              "assumptions": ["Prompt-major generation order, exactly saved steps transformer calls per prompt",
                              "Recorded runtime hash matches current inspected capture source",
                              "Single constant saved input shape; branch slots are positional indices",
                              "Capture linspace assumed ordinary float32 default; original default dtype was not recorded"],
              "limitations": ["No whole-network coverage claim", "No claim that this coverage caused quality differences",
                              "Distinct token sites are correlated, not independent experimental units",
                              "Large activation payload values/content hashes not read or validated",
                              "No method has been recalibrated on matching coverage and token budget in this audit"]}
    output = ROOT / "results/calibration_coverage_provenance.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for row in records:
        print(row["model"], row["layer"],
              {k: row[k]["coverage"] for k in ("svd", "i2_discrete_mixed") if k in row})
    print("Saved", output)


if __name__ == "__main__":
    main()
