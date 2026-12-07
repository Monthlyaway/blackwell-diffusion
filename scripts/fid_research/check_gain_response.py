"""Measure whether symmetric native perturbations have a locally linear terminal feature response."""
import argparse
import json
from pathlib import Path

import numpy as np

from search_fid_features import digest, fid_terms
from search_gains import record


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return data["features"].astype(np.float64), data["ids"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    selection = json.loads((a.run / "selection.json").read_text())
    features = {}
    real, ids = load(a.run / "search/real.npz")
    for point in selection["realized_search"]:
        point = tuple(point["gains"])
        path = a.run / "search" / ("a%.6f_f%.6f" % point) / "features.npz"
        matrix, generated_ids = load(path)
        if not np.array_equal(ids, generated_ids):
            raise ValueError("Prompt order differs")
        features[point] = matrix
    base = features[1., 1.]
    step = json.loads((a.run / "design.json").read_text())["step"]
    results = {}
    for label, plus, minus in [("attention", (1+step,1.), (1-step,1.)),
                               ("feedforward",(1.,1+step), (1.,1-step))]:
        up, down = features[plus] - base, base - features[minus]
        lengths = np.linalg.norm(up, axis=1) * np.linalg.norm(down, axis=1)
        cos = np.sum(up * down, axis=1) / np.maximum(lengths, 1e-20)
        secant = (up + down) / 2
        common = (up - down) / 2
        results[label] = {
            "median_signed_slope_cosine": float(np.median(cos)),
            "fraction_opposing_slopes": float((cos < 0).mean()),
            "median_prompt_even_component_l2": float(np.median(np.linalg.norm(common, axis=1))),
            "median_prompt_odd_component_l2": float(np.median(np.linalg.norm(secant, axis=1))),
            "relative_symmetric_endpoint_prediction_error": float(np.linalg.norm(common) /
                   np.sqrt((np.linalg.norm(up)**2 + np.linalg.norm(down)**2)/2)),
            "fid": {k: fid_terms(x, real)["fid"] for k, x in
                    (("actual_plus", features[plus]), ("actual_minus", features[minus]),
                     ("predicted_plus", base + secant), ("predicted_minus", base - secant))}}
    record(a.run / "local_feature_response.json", {"count": len(base), "step": step, "axes": results,
           "selection_sha256": digest(a.run / "selection.json"),
           "definition": "odd=(Fplus-Fminus)/2; even=(Fplus+Fminus)/2-Fbase; signed slopes compare Fplus-Fbase to Fbase-Fminus"})
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
