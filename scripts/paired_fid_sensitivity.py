"""Paired delete-group sensitivity of a finite-sample Clean-FID difference.

Consumes the feature caches created by search_fid_features.py or search_gains.py.
Groups are equal sized and shared by candidate, control and corresponding MJHQ row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigvalsh
from scipy.stats import t

from atomic_metadata import atomic_write_text
from search_fid_features import digest, fid_terms


def feature_data(file):
    with np.load(file, allow_pickle=False) as data:
        features = data["features"]
        ids = data["ids"]
        provenance = json.loads(str(data["provenance"]))
    if (features.shape != (len(ids), 2048) or not np.isfinite(features).all()
            or len(np.unique(ids)) != len(ids)):
        raise ValueError(f"Invalid feature cache {file}")
    return ids, features, provenance


def _psd_eigenvalues(values):
    tolerance = 64 * np.finfo(float).eps * len(values) * max(1., abs(values[-1]))
    if values[0] < -tolerance:
        raise ValueError(f"Covariance kernel has a negative eigenvalue {values[0]:g}")
    return np.maximum(values, 0)


def paired_difference(candidate, baseline, real):
    if len(real) <= real.shape[1]:
        ca = fid_terms(candidate, real)["fid"]
        cb = fid_terms(baseline, real)["fid"]
    else:
        mean_real = real.mean(0, dtype=np.float64)
        cov_real = np.cov(real, rowvar=False)
        values, vectors = eigh(cov_real, check_finite=False)
        root = (vectors * np.sqrt(_psd_eigenvalues(values))) @ vectors.T

        def fid(x):
            mu = x.mean(0, dtype=np.float64) - mean_real
            cov = np.cov(x, rowvar=False)
            symmetric = root @ cov @ root
            eig = eigvalsh((symmetric + symmetric.T) * .5, check_finite=False)
            return float(mu @ mu + cov.trace() + cov_real.trace() - 2 * np.sqrt(_psd_eigenvalues(eig)).sum())

        ca, cb = fid(candidate), fid(baseline)
    return {"candidate": ca, "control": cb, "difference": ca - cb}


def paired_sensitivity(candidate, control, real, groups, seed):
    n = len(real)
    if len(candidate) != n or len(control) != n or n % groups or not 3 <= groups <= n // 2:
        raise ValueError("Use >=3 equal-sized groups and at least 2 rows per group")
    buckets = np.random.default_rng(seed).permutation(n).reshape(groups, -1)
    full = paired_difference(candidate, control, real)
    estimates = []
    for held in buckets:
        retained = np.ones(n, dtype=bool)
        retained[held] = False
        estimate = paired_difference(candidate[retained], control[retained], real[retained])
        estimates.append(estimate["difference"])
    standard_error = np.sqrt((groups - 1) / groups * np.square(estimates - np.mean(estimates)).sum())
    margin = float(t.ppf(.975, groups - 1) * standard_error)
    return {"full": full, "leave_group_out_delta": estimates, "delete_group_se": float(standard_error),
            "approximate_t95": [full["difference"] - margin, full["difference"] + margin],
            "groups": groups, "group_size": n // groups, "seed": seed, "count": n,
            "omitted_indices": buckets.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("candidate", "control", "real", "output"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261206)
    args = p.parse_args()
    paths = [args.candidate, args.control, args.real]
    triples = [feature_data(path) for path in paths]
    ids, _, _ = triples[0]
    policies = [{k: v for k, v in prov.items() if k not in ("source", "config_sha256", "image_hashes", "gains")}
                for _, _, prov in triples]
    if not all(np.array_equal(ids, b) for b, _, _ in triples):
        raise ValueError("Caches have different ordered prompt IDs")
    if not all(p == policies[0] for p in policies):
        raise ValueError("Inconsistent FID extraction settings")
    res = paired_sensitivity(*(v for _, v, _ in triples), args.groups, args.seed)
    res.update({"cache_sha256": {str(path.resolve()): digest(path) for path in paths},
                "ids_sha256": hashlib.sha256("\n".join(ids.tolist()).encode()).hexdigest(),
                "target": "Candidate minus control, same prompt, fixed generation seed, corresponding real reference. Negative favors candidate.",
                "interpretation": "Descriptive delete-group sensitivity and an approximate t interval across prompt triples. Does not remove plug-in FID bias, adjust for adaptive method selection, or measure sensitivity to diffusion seeds. At N much smaller than 2048 treat the interval as exploratory."})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.output, json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: res[k] for k in ("count", "full", "delete_group_se", "approximate_t95")}, indent=2))


if __name__ == "__main__":
    main()
