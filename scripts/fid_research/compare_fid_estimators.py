"""Cross-fit small-query delta-FID estimators using previously generated prompt pairs.

All methods get the same candidate query images. Anchored estimators additionally
reuse frozen SVD32 and real features on independent anchor rows. No feature PCA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import helmert
from scipy.stats import spearmanr

from atomic_metadata import atomic_write_text
from search_fid_features import BASELINE, ROOT, fid_terms


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Anchor:
    """Exact, and two different directional derivatives of, paired replacement."""

    def __init__(self, baseline, real):
        self.n = len(real)
        self.b = baseline
        self.mb = baseline.mean(0)
        self.mr = real.mean(0)
        self.bc = baseline - self.mb
        self.btr = np.square(self.bc).sum() / (self.n - 1)
        # Project only the real *sample* axis off its exact centering null vector.
        # This keeps every nonzero component of the empirical real covariance.
        self.z = helmert(self.n) @ real / np.sqrt(self.n - 1)
        self.rc_trace = np.square(self.z).sum()
        self.vb = self.bc @ self.z.T
        self.u, self.s, self.vt = np.linalg.svd(self.vb / np.sqrt(self.n - 1), full_matrices=False)
        if self.s[-1] <= self.s[0] * np.finfo(float).eps * self.n:
            raise ValueError("Extra rank loss makes the unregularized mass derivative undefined")
        self.basefid = np.square(self.mb - self.mr).sum() + self.btr + self.rc_trace - 2 * self.s.sum()

    def independent_mass(self, base_q, cand_q):
        # Difference of two contamination derivatives at the independent anchor.
        # Both query distributions use mass 1/q, with fixed a/(a-1) correction.
        center_b, center_c = base_q - self.mb, cand_q - self.mb
        v_b = center_b @ self.z.T @ self.vt.T
        v_c = center_c @ self.z.T @ self.vt.T
        mean = 2 * (self.mb - self.mr) @ (cand_q - base_q).mean(0)
        tr = np.square(center_c).sum() - np.square(center_b).sum()
        root = np.sum((np.square(v_c).sum(0)-np.square(v_b).sum(0)) / self.s)
        return float(mean + (tr-root)*self.n/((self.n-1)*len(base_q)))

    def variations(self, q, cand):
        n = self.n
        diff = cand - self.b[:q]
        dm = diff.sum(axis=0) / n
        cc = cand - self.mb
        tc = (np.square(cc).sum() - np.square(self.bc[:q]).sum()) / (n - 1)
        dmean = 2 * (self.mb - self.mr) @ dm
        vc = cc @ self.z.T
        # Derivative w.r.t. mass along (1-t)*base + t*hybrid. The covariance
        # trace and projected covariance use the same n/(n-1) finite-sample factor.
        vv_c, vv_b = vc @ self.vt.T, self.vb[:q] @ self.vt.T
        root_mass = np.sum((np.square(vv_c).sum(0) - np.square(vv_b).sum(0)) / self.s) / (n - 1)
        mass = dmean + tc - root_mass
        # Distinct derivative along x_i(t) = base_i + t*(cand_i-base_i).
        d_cross = (vc - self.vb[:q]) / np.sqrt(n - 1)
        droot = np.sum((self.u[:q] @ self.vt) * d_cross)
        path = dmean + 2 * np.sum(self.bc[:q] * diff) / (n - 1) - 2 * droot
        # Exact finite replacement. The mean shift also centers all untouched rows.
        projected = self.vb.copy()
        projected[:q] = vc
        projected -= projected.mean(0)
        tr = self.btr + tc - n * (dm @ dm) / (n - 1)
        val = np.square(self.mb + dm - self.mr).sum() + tr + self.rc_trace
        val -= 2 * np.linalg.svd(projected / np.sqrt(n - 1), compute_uv=False).sum()
        return {name: float(value * n / q) for name, value in
                (("anchor_exact", val - self.basefid), ("anchor_feature_derivative", path),
                 ("anchor_mass_derivative", mass))}


def validate():
    rng = np.random.default_rng(501)
    n, q = 14, 5
    real, base = rng.normal(size=(2, n, 32))
    candidate = rng.normal(size=(q, 32))
    anchor = Anchor(base, real)
    def exact(x):
        return fid_terms(x, real)["fid"]
    hybrid = base.copy()
    hybrid[:q] = candidate
    values = anchor.variations(q, candidate)
    np.testing.assert_allclose(values["anchor_exact"], (exact(hybrid) - exact(base)) * n/q, atol=2e-12)
    eps = 1e-5
    got = (exact(base+eps*(hybrid-base)) - exact(base-eps*(hybrid-base))) * n / (2*eps*q)
    np.testing.assert_allclose(values["anchor_feature_derivative"], got, rtol=2e-7, atol=1e-7)

    def mixture(t):
        # Empirical mixtures, with the same Bessel factor as full-N covariance.
        mu = base.mean(0)*(1-t) + hybrid.mean(0)*t
        cov = ((base-mu).T @ (base-mu)*(1-t) + (hybrid-mu).T @ (hybrid-mu)*t) / (n-1)
        gram = anchor.z @ cov @ anchor.z.T
        root = np.sqrt(np.linalg.eigvalsh(gram)).sum()
        return np.square(mu-anchor.mr).sum() + cov.trace() + anchor.rc_trace - 2*root

    got = (mixture(eps*.1)-mixture(-eps*.1)) * n / (2*eps*.1*q)
    np.testing.assert_allclose(values["anchor_mass_derivative"], got, rtol=2e-6, atol=2e-6)
    # When query rows are from this baseline, the two derivative formulae agree.
    np.testing.assert_allclose(anchor.independent_mass(base[:q], candidate), got, rtol=2e-6, atol=2e-6)


def aggregate(records, metrics):
    errors, signs, correlations, regrets = [], [], [], []
    for block in records:
        truth = np.array([r["target"] for r in block])
        pred = np.array([r[metrics] for r in block])
        errors.extend(np.abs(pred-truth))
        signs.extend(np.sign(pred) == np.sign(truth))
        if np.ptp(pred) > 0:
            correlations.append(spearmanr(pred, truth).statistic)
        # Baseline remains an eligible fallback in this diagnostic.
        augmented = np.r_[truth, 0.]
        # Retain SVD32 on a tie with zero.
        selected = len(pred) if pred.min() >= 0 else int(np.argmin(pred))
        regrets.append(augmented[selected] - augmented.min())
    return {"mae": float(np.mean(errors)), "median_abs_error": float(np.median(errors)),
            "sign_accuracy": float(np.mean(signs)) if metrics != "predict_zero" else None,
            "mean_within_split_spearman": float(np.mean(correlations)) if correlations else None,
            "mean_selection_regret": float(np.mean(regrets))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/fid_features/search128")
    p.add_argument("--output", type=Path, default=ROOT / "results/reports/fid_estimators_search128")
    p.add_argument("--repeats", type=int, default=64)
    args = p.parse_args()
    validate()
    cache_paths = [args.cache / "real.npz"]
    cache_paths.extend(sorted(args.cache.glob("*/*.npz")))
    data = {}
    ids = None
    for path in cache_paths:
        with np.load(path, allow_pickle=False) as f:
            if ids is None:
                ids = f["ids"].tolist()
            if ids != f["ids"].tolist() or f["features"].shape != (128, 2048):
                raise ValueError(f"Expected identical ordered search128 IDs at {path}")
            data[path] = f["features"].astype(np.float64)
    real = data[args.cache / "real.npz"]
    estimators = ["query_raw", "query_shared_real", "anchor_exact", "anchor_feature_derivative",
                  "anchor_mass_derivative", "independent_mass_derivative", "predict_zero"]
    seed = 20261207
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(128) for _ in range(args.repeats)]
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    summary = {}
    for model, method in BASELINE.items():
        base_path = args.cache / model / (method + ".npz")
        base = data[base_path]
        candidates = {path.stem: a for path, a in data.items() if path.parent.name == model and path != base_path}
        summary[model] = {}
        for count in (16, 32):
            subsets = {k: [] for k in ("target64_all", "targetQ_all", "target64_quant")}
            for split, permutation in enumerate(permutations):
                train, held = permutation[64:], permutation[:64]
                query = train[:count]
                anchor = Anchor(base[train], real[train])
                independent = Anchor(base[train[count:]], real[train[count:]])
                base_q = fid_terms(base[query], real[query])["fid"]
                base_shared = fid_terms(base[query], real[train])["fid"]
                base_targets = [fid_terms(base[h], real[h])["fid"] for h in (held, held[:count])]
                by_target = {k: [] for k in subsets}
                for cname, cand in candidates.items():
                    estimates = anchor.variations(count, cand[query])
                    estimates["predict_zero"] = 0.
                    estimates["independent_mass_derivative"] = independent.independent_mass(base[query], cand[query])
                    estimates["query_raw"] = fid_terms(cand[query], real[query])["fid"] - base_q
                    estimates["query_shared_real"] = fid_terms(cand[query], real[train])["fid"] - base_shared
                    targets = [fid_terms(cand[h], real[h])["fid"] - b for h, b in zip((held, held[:count]), base_targets)]
                    records.append(dict(model=model, query_count=count, split=split, method=cname, target64=targets[0],
                                        targetQ=targets[1], anchor_cross_condition=float(anchor.s[0]/anchor.s[-1]), **estimates))
                    for label in subsets:
                        if label.endswith("_quant") and cname == "bf16":
                            continue
                        target = targets[1] if label.startswith("targetQ") else targets[0]
                        by_target[label].append(dict(target=target, **estimates))
                for k in subsets:
                    subsets[k].append(by_target[k])
            summary[model][str(count)] = {k: {e: aggregate(v, e) for e in estimators} for k, v in subsets.items()}
            print(model, count, summary[model][str(count)]["target64_all"], flush=True)
    csv_path = args.output / "splits.csv"
    with csv_path.with_suffix(".csv.tmp").open("w") as f:
        out = csv.DictWriter(f, records[0].keys())
        out.writeheader()
        out.writerows(records)
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    output = {"seed": seed, "rng": "NumPy PCG64", "repeats": args.repeats, "ids": ids,
              "source_hashes": {str(path): sha(path) for path in cache_paths},
              "split_csv_sha256": sha(csv_path), "script_sha256": sha(Path(__file__)),
              "sampling": "Each permutation: first64 held out; next Q candidate query; last (64-Q) disjoint control anchor. Same split across methods and models. Matched-size target uses first Q held-out IDs.",
              "estimators": {"query_raw": "paired FID difference on Q generated/control and Q corresponding real images",
                             "query_shared_real": "paired FID difference on Q generated/control with all 64 working real references",
                             "anchor_exact": "(64/Q) times FID change from replacing query SVD rows by candidate in 64-row SVD set",
                             "anchor_feature_derivative": "scaled analytic tangent along linear interpolation of the Q matched feature vectors",
                             "anchor_mass_derivative": "scaled analytic tangent along an empirical probability mixture of control and hybrid empirical measures; unregularized on full real sample span",
                             "independent_mass_derivative": "contamination derivative evaluated wholly on A=64-Q anchor rows; score paired query outside anchor with full real sample-span covariance differential and fixed A/(A-1) correction",
                             "predict_zero": "predict zero change and retain control; no candidate samples, no directional/rank prediction"},
              "budget": "All estimators use Q new candidate rows. Anchored methods also use 64 cached control/real rows versus Q for raw. Shared-real uses 64 cached real, Q cached control.",
              "limitations": "Repeated overlapping random splits of 128 search prompts, one fixed generation seed per prompt, preselected methods. Held-out delta is itself noisy and sample-size dependent. Summary across repeats is descriptive, not 64 independent replications or population FID. BF16 is included in _all; _quant excludes it.",
              "summary": summary}
    atomic_write_text(args.output / "summary.json", json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
