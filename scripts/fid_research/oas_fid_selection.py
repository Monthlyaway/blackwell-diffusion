"""Small-panel Gaussian feature distance with OAS covariances and an ordinary held-out FID endpoint."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigvalsh

from pixart_poll_winner import store_result
import selector_rank_audit as audit
from paired_fid_sensitivity import feature_data
from search_fid_features import fid_terms

OUT = audit.ROOT / "results/reports/oas_fid_selection"
PIX = audit.ROOT / "results/pixart"
PAIR = ("secant_0", "poll")


def oas_coefficient(trace, frobenius_squared, dimension, samples):
    """Chen et al., Eq. 23, with samples-1 centered Wishart degrees of freedom."""
    if dimension < 1 or samples < 2 or trace < 0 or frobenius_squared < 0:
        raise ValueError("Invalid sample covariance")
    anisotropy = frobenius_squared - trace**2 / dimension
    if dimension == 1 or anisotropy <= 0:
        return 1.0
    correction = 2.0 / dimension
    numerator = (1 - correction) * frobenius_squared + trace**2
    return float(np.clip(numerator / ((samples - correction) * anisotropy), 0, 1))


def gaussian_covariance_distance(a, b):
    vals, vecs = eigh(a, check_finite=False)
    root = (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T
    sandwich = root @ b @ root
    eigen = eigvalsh((sandwich + sandwich.T) * .5, check_finite=False)
    return float(a.trace() + b.trace() - 2 * np.sqrt(np.maximum(eigen, 0)).sum())


def oas_terms(xx, yy, xy, width):
    """Exact shrunk distance on the joint sample span and its isotropic complement."""
    n, m = xy.shape
    if min(n, m) < 2 or xx.shape != (n, n) or yy.shape != (m, m) or width < 1:
        raise ValueError("Incompatible sample Gram matrices")
    mean = float(xx.mean() + yy.mean() - 2 * xy.mean())

    def centered(g, scale):
        return (g - g.mean(1, keepdims=True) - g.mean(0) + g.mean()) / scale

    cx = centered(xx, n-1)
    cy = centered(yy, m-1)
    cross = centered(xy, np.sqrt((n-1) * (m-1)))
    ga, gb = max(float(cx.trace()), 0), max(float(cy.trace()), 0)
    ax = oas_coefficient(ga, float(np.vdot(cx, cx)), width, n)
    ay = oas_coefficient(gb, float(np.vdot(cy, cy)), width, m)
    vx, vy = ax * ga / width, ay * gb / width
    gram = np.block([[cx, cross], [cross.T, cy]])
    vals, vecs = eigh(gram, check_finite=False)
    cutoff = np.finfo(float).eps * max(width, n+m) * max(float(vals[-1]), 0)
    if vals[0] < -max(cutoff, np.finfo(float).eps * max(1, float(np.max(np.abs(xx))), float(np.max(np.abs(yy)))) * (n+m)):
        raise ValueError("Sample Gram matrix is not positive semidefinite")
    keep = vals > cutoff
    rank = int(keep.sum())
    if rank > width:
        raise ValueError("Joint centered rank exceeds feature width")
    complement = (width - rank) * (np.sqrt(vx) - np.sqrt(vy))**2
    in_span = 0.
    if rank:
        coords = np.sqrt(vals[keep])[:, None] * vecs[:, keep].T
        gx, gy = coords[:, :n], coords[:, n:]
        a = (1-ax) * (gx @ gx.T) + vx * np.eye(rank)
        b = (1-ay) * (gy @ gy.T) + vy * np.eye(rank)
        in_span = gaussian_covariance_distance(a, b)
    covariance = max(0., float(in_span + complement))
    return dict(distance=mean+covariance, mean=mean, covariance=covariance,
                alpha_generated=ax, alpha_reference=ay, joint_rank=rank, complement=float(complement))


def registered():
    design = audit.read(OUT / "design.json")
    if any(audit.digest(audit.ROOT / p) != h for p,h in design["sources"].items()):
        raise ValueError("An input bound before the OAS comparisons changed")
    return audit.digest(OUT / "design.json")


def forecast():
    path = OUT / "pixart_choice.json"
    if not path.exists() and any((PIX / name / "confirm/completion.json").is_file() for name in
                                 ("trajectory_gain_finite_difference_v1", "trajectory_poll_winner_v1")):
        raise ValueError("An independent candidate result already exists")
    query = audit.read(PIX / "trajectory_query_map_v1/result.json")
    ids = [r["id"] for r in audit.read(PIX / "trajectory_gain_fid_v1/search.json")]

    def load(p, checksum):
        ids_in_file, x, _ = feature_data(p)
        if audit.digest(p) != checksum or ids_in_file.tolist() != ids or x.shape != (100, 2048) or not np.isfinite(x).all():
            raise ValueError(f"Changed feature bank {p}")
        return x.astype(np.float64)

    real = load(PIX / "trajectory_gain_fid_v1/search/features/reference.npz", query["reference_sha256"])
    rr = real @ real.T
    scores = {}
    for name in PAIR:
        src = query["points"][name]
        x = load(audit.ROOT / src["source"], src["feature_sha256"])
        ordinary = fid_terms(x, real)["fid"]
        if abs(src["scores"]["matched100"] - ordinary) > 1.e-7:
            raise ValueError("Ordinary training FID differs from its query receipt")
        scores[name] = dict(oas=oas_terms(x @ x.T, rr, x @ real.T, x.shape[1]), ordinary=ordinary,
                            packed=src["physical"], features=src["feature_sha256"])
    picks = dict(ordinary=min(PAIR, key=lambda k:scores[k]["ordinary"]),
                 oas=min(PAIR, key=lambda k:scores[k]["oas"]["distance"]))
    result = dict(design=registered(), implementation=audit.digest(Path(__file__)), n=100, scores=scores,
                  picks=picks, reference=query["reference_sha256"], new_images=0)
    store_result(path, result)
    print("FID100 choices", picks, flush=True)


def historical(model):
    design = registered()
    certificate = audit.OUT / (model + "_rank.json")
    old = audit.read(certificate)
    rows = audit.load_manifest(audit.DATA / "test5000.json")
    variant, baseline = audit.METHODS[model]
    names = [baseline, variant, *audit.EXTRA[model][:-1]]
    real, sha = audit.source("mjhq", rows)
    if sha != old["archive_sha256"]["reference"]:
        raise ValueError("Different historical real features")
    banks = {}
    for name in names:
        banks[name], sha = audit.source(model + "_" + name, rows)
        if sha != old["archive_sha256"][name]:
            raise ValueError("Different native feature bank")
    prior = {(d["fold"],d["rep"]): d["estimates"] for d in old["draws"] if d["n"] == 128}
    draws, folds = [], []
    for fold, (_, query, test) in enumerate(audit.split_rows(rows)):
        rng = np.random.default_rng(audit.SEED + fold + 100)
        target = {k:fid_terms(x[test], real[test])["fid"] for k,x in banks.items()}
        if any(abs(target[k] - old["fold_targets"][fold][k]) > 1.e-6 for k in names):
            raise ValueError("Opposite-fold FID changed")
        best = min(names, key=target.get)
        real_query = real[query].astype(np.float64)
        rr = real_query @ real_query.T
        gram = {k:audit.OnQuery(x[query].astype(np.float64), real_query, rr) for k,x in banks.items()}
        for rep in range(64):
            ix = rng.choice(len(query), max(audit.BUDGETS), replace=False)[:128]
            subset = np.ix_(ix, ix)
            raw = {k:g(ix)["fid"] for k,g in gram.items()}
            shrunk = {k:oas_terms(g.xx[subset], rr[subset], g.xr[subset], real.shape[1]) for k,g in gram.items()}
            if any(abs(raw[k]-raw[baseline]-prior[fold,rep][k]["FID"]) > 1.e-7 for k in names):
                raise ValueError("Query rows no longer reproduce the direct FID decisions")
            picks = dict(ordinary=min(names, key=raw.get), oas=min(names, key=lambda k:shrunk[k]["distance"]))
            errors = {k:dict(ordinary=raw[k]-raw[baseline]-(target[k]-target[baseline]),
                             oas=shrunk[k]["distance"]-shrunk[baseline]["distance"]-(target[k]-target[baseline]))
                      for k in names if k != baseline}
            draws.append(dict(fold=fold, rep=rep, query_ids_sha256=hashlib.sha256(
                "\n".join(rows[i]["id"] for i in query[ix]).encode()).hexdigest(), ordinary=raw, shrunk=shrunk,
                picks=picks, regret={p:target[a]-target[best] for p,a in picks.items()}, error=errors))
        folds.append(dict(fold=fold, target=target, best=best, summary=summarize(draws[-64:])))
    summary = summarize(draws)
    if abs(summary["ordinary"]["mean_regret"] - old["summary"]["native"]["128"]["FID"]["mean_heldout_regret"]) > 1.e-6:
        raise ValueError("Historical mean regret differs from the direct FID audit")
    result = dict(design=design, implementation=audit.digest(Path(__file__)), source=audit.digest(certificate),
                  model=model, n=128, heldout=2499, folds=folds, summary=summary, draws=draws, new_images=0)
    store_result(OUT / (model + ".json"), result)
    print(model, json.dumps(summary, ensure_ascii=False), flush=True)


def summarize(draws):
    result = {}
    for policy in ("ordinary", "oas"):
        errors = [abs(e[policy]) for d in draws for e in d["error"].values()]
        result[policy] = dict(mean_regret=float(np.mean([d["regret"][policy] for d in draws])),
                              mean_absolute_delta_error=float(np.mean(errors)), choices=dict(Counter(d["picks"][policy] for d in draws)))
    result["different_picks"] = sum(d["picks"]["ordinary"] != d["picks"]["oas"] for d in draws)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("forecast", "sana", "flux"))
    stage = parser.parse_args().stage
    if stage == "forecast":
        forecast()
    else:
        historical(stage)


if __name__ == "__main__":
    main()
