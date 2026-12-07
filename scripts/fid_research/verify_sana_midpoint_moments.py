"""Verify SANA history fits and update scores using the two published prompt-moment archives."""
from pathlib import Path
import hashlib
import json

import numpy as np

from sana_midpoint_moments import fit_step, score


OUT = Path(__file__).resolve().parents[2] / "results/sana/midpoint_history_fd_v1"


def read(path):
    return json.loads(path.read_bytes())


def archive(split, ids, checksum):
    path = OUT / (split + "_moments.npz")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Changed {split} moments")
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != ids or len(ids) != len(set(ids)) or len(ids) != 8:
            raise ValueError(f"Changed {split} prompt IDs")
        return {k: data[k].mean(axis=0) for k in data.files if k != "ids"}


def two_realizations(data, i):
    return [{key: value[i, p] for key, value in data.items()} for p in range(2)]


def verify():
    fit, result = (read(OUT / name) for name in ("fit.json", "result.json"))
    training = archive("fit", fit["fit"], fit["fit_moments_sha256"])
    heldout = archive("heldout", result["heldout_ids"], result["heldout_moments_sha256"])
    if set(fit["fit"]) & set(result["heldout_ids"]):
        raise ValueError("Overlapping splits")
    for i in range(20):
        chosen, traces = fit_step(two_realizations(training, i), fit["grid"])
        for objective in ("fd", "mse"):
            if chosen[objective] != fit["schedules"][objective][i]:
                raise ValueError(f"Mismatched {objective} fit at call {i+1}")
            np.testing.assert_allclose(traces[objective], fit["losses"][i][objective], rtol=0, atol=1e-10)
        for r, stats in zip(("native", "native_repeat"), two_realizations(heldout, i), strict=True):
            for arm, weights in fit["schedules"].items():
                estimate = score(stats, weights[i])
                actual = result["per_realization"][r][arm]["steps"][i]
                for key in ("mean", "covariance", "fd", "mse"):
                    np.testing.assert_allclose(estimate[key], actual[key], rtol=0, atol=1e-6)
    print("Two schedules, all 65 search points and 120 held-out update metric records verified.")


if __name__ == "__main__":
    verify()
