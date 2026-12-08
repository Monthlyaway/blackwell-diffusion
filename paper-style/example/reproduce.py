"""A deterministic, synthetic retrieval experiment for the SplitScale writing specimen."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import numpy as np

BASE = Path(__file__).resolve().parent
D = 32
T = 128
Q = 64
C = 256
SEEDS = range(20)
METHODS = ("one", "fixed", "split", "oracle")


def select_group(calibration, count):
    return np.argsort(np.sqrt(np.mean(np.square(calibration), axis=0)), kind="stable")[
        -count:
    ]


def quantize(keys, groups, bits):
    output = np.zeros_like(keys)
    levels = 2 ** (bits - 1) - 1
    for group in groups:
        scale = (
            (np.amax(np.abs(keys[:, group]), axis=1) / levels)
            .astype(np.float16)
            .astype(np.float64)
        )
        scale = np.maximum(scale, np.finfo(np.float16).tiny)
        codes = np.clip(np.rint(keys[:, group] / scale[:, None]), -levels, levels)
        output[:, group] = codes * scale[:, None]
    return output


def evaluate(seed, ratio=8.0, drift=False, bits=4, cal_n=C):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(D)
    hot = perm[:4]
    scales = np.ones(D)
    scales[hot] = ratio
    cal = rng.normal(size=(C, D)) * scales
    test_scales = np.ones(D)
    actual = perm[4:8] if drift else hot
    test_scales[actual] = ratio
    keys = rng.normal(size=(T, D)) * test_scales
    # Queries are whitened by the test covariance so rare channels do not overwhelm the dot product.
    queries = rng.normal(size=(Q, D)) / test_scales
    choose = select_group(cal[:cal_n], 4)
    groups = {
        "one": [np.arange(D)],
        "fixed": [np.arange(D // 2), np.arange(D // 2, D)],
        "split": [choose, np.setdiff1d(np.arange(D), choose)],
        "oracle": [actual, np.setdiff1d(np.arange(D), actual)],
    }
    target = queries @ keys.T / math.sqrt(D)
    rows = []
    for method in METHODS:
        approx = quantize(keys, groups[method], bits)
        scores = queries @ approx.T / math.sqrt(D)
        error = scores - target
        centered = lambda s: np.exp(s - s.max(axis=1, keepdims=True)) / np.exp(
            s - s.max(axis=1, keepdims=True)
        ).sum(axis=1, keepdims=True)
        att_error = np.abs(centered(scores) - centered(target)).sum(axis=1).mean() / 2
        rows.append(
            dict(
                seed=seed,
                ratio=ratio,
                drift=drift,
                bits=bits,
                cal_n=cal_n,
                method=method,
                rmse=float(np.sqrt(np.mean(error**2))),
                agreement=float((scores.argmax(1) == target.argmax(1)).mean()),
                tv=float(att_error),
                overlap=len(set(choose) & set(actual)) / 4,
                bytes_per_key=D * bits // 8 + 2 * len(groups[method]),
            )
        )
    return rows


def run():
    out = []
    settings = (
        [(r, False, 4, C) for r in (1, 2, 4, 8, 16)]
        + [(8, True, 4, C)]
        + [(8, False, b, C) for b in (3, 6, 8)]
        + [(8, False, 4, n) for n in (1, 4, 16, 64)]
    )
    for ratio, drift, bits, n in settings:
        for seed in SEEDS:
            out.extend(evaluate(seed, ratio, drift, bits, n))
    with (BASE / "trials.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    summary = []
    for ratio, drift, bits, n in settings:
        for method in METHODS:
            group = [
                r
                for r in out
                if (r["ratio"], r["drift"], r["bits"], r["cal_n"], r["method"])
                == (ratio, drift, bits, n, method)
            ]
            g = {
                k: group[0][k]
                for k in ("ratio", "drift", "bits", "cal_n", "method", "bytes_per_key")
            }
            for field in ("rmse", "agreement", "tv", "overlap"):
                vals = np.array([r[field] for r in group])
                g[field] = round(float(vals.mean()), 6)
                g[field + "_se"] = round(
                    float(vals.std(ddof=1) / math.sqrt(len(vals))), 6
                )
            summary.append(g)
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def measure_diagnostics():
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(D)
        sigma = np.ones(D)
        sigma[perm[:4]] = 8
        cal = rng.normal(size=(C, D)) * sigma
        rawkeys = rng.normal(size=(T, D))
        rawquery = rng.normal(size=(Q, D))
        alt = np.random.default_rng(10000 + seed).permutation(D)[:4]
        for shift in range(5):
            hot = perm[shift : shift + 4]
            s = np.ones(D)
            s[hot] = 8
            k = rawkeys * s
            for policy in ("matched", "isotropic"):
                if policy == "isotropic" and shift not in (0, 4):
                    continue
                q = rawquery / s if policy == "matched" else rawquery
                target = q @ k.T / math.sqrt(D)
                ordered = np.sort(target, axis=1)
                margins = ordered[:, -1] - ordered[:, -2]
                bins = np.array_split(np.argsort(margins, kind="stable"), 4)
                selected = select_group(cal, 4)
                for name, indices in (
                    ("fixed", np.arange(16)),
                    ("random", alt),
                    ("split", selected),
                    ("oracle", hot),
                ):
                    reconstructed = quantize(
                        k, [indices, np.setdiff1d(np.arange(D), indices)], 4
                    )
                    sc = q @ reconstructed.T / math.sqrt(D)
                    top = sc.argmax(1) == target.argmax(1)
                    stats = dict(
                        agreement=top.mean(), rmse=np.mean((sc - target) ** 2) ** 0.5
                    )
                    for i, b in enumerate(bins):
                        stats["bin" + str(i + 1)] = top[b].mean()
                    out.append(
                        {
                            "seed": seed,
                            "shift": shift,
                            "query": policy,
                            "method": name,
                            **stats,
                        }
                    )
    fields = list(out[0])
    with (BASE / "diagnostic-trials.csv").open("w") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(out)
    groups = defaultdict(list)
    for r in out:
        groups[(r["shift"], r["query"], r["method"])].append(r)
    summ = []
    for (shift, query, m), g in groups.items():
        r = {"shift": shift, "query": query, "method": m}
        for attr in fields[4:]:
            arr = [v[attr] for v in g]
            r[attr] = round(float(np.mean(arr)), 6)
            r[attr + "_se"] = round(float(np.std(arr, ddof=1) / len(g) ** 0.5), 6)
        summ.append(r)
    with (BASE / "diagnostic-summary.csv").open("w") as f:
        w = csv.DictWriter(f, list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    return summ


def contributions():
    rows = {name: [] for name in ("one", "fixed", "split")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(D)
        high = perm[:4]
        sig = np.ones(D)
        sig[high] = 8
        cal = rng.normal(size=(C, D)) * sig
        keys = rng.normal(size=(T, D)) * sig
        select = select_group(cal, 4)
        groups = {
            "one": [np.arange(D)],
            "fixed": [np.arange(16), np.arange(16, 32)],
            "split": [select, np.setdiff1d(np.arange(D), select)],
        }
        for name, g in groups.items():
            err = ((quantize(keys, g, 4) - keys) / sig) ** 2
            mse = err.mean()
            moment = err[:, np.setdiff1d(np.arange(D), high)].sum() / err.size
            rows[name].append([mse, moment])
    return {
        k: (
            np.sqrt(np.array(v)[:, 0]).mean(),
            sum(r[1] for r in v) / sum(r[0] for r in v),
        )
        for k, v in rows.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Reproduce the SplitScale synthetic measurements."
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    BASE = parser.parse_args().output
    BASE.mkdir(parents=True, exist_ok=True)
    run()
    measure_diagnostics()
    print("Predicted RMSE and share of squared score error from ordinary coordinates:")
    for name, pair in contributions().items():
        print(name, *(float(x) for x in pair))
