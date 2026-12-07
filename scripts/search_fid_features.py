"""Clean-FID features and paired, finite-sample FID diagnostics on a fixed search manifest.

PYTHONPATH=src OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/search_fid_features.py
Explicit runs can use another manifest and cache directory. All images are evaluated on CPU.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import spearmanr
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, _image_path, load_manifest
from atomic_metadata import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("sana", "pixart", "flux")
BASELINE = {"sana": "svd_iter_r32", "pixart": "svd_iter_r32", "flux": "custom_svd_iter_r32"}
FOLD_SEED = 20261206


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fid_terms(generated: np.ndarray, real: np.ndarray) -> dict:
    """Exact plug-in FID via the nuclear norm of the cross-sample centered Gram matrix."""
    if len(generated) < 2 or len(real) < 2:
        raise ValueError("FID needs at least two examples in each set")
    x, y = np.asarray(generated, dtype=np.float64), np.asarray(real, dtype=np.float64)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    a, b = (x - mx) / np.sqrt(len(x) - 1), (y - my) / np.sqrt(len(y) - 1)
    cross = float(np.linalg.svd(a @ b.T, compute_uv=False).sum())
    trace_x, trace_y = float(np.vdot(a, a)), float(np.vdot(b, b))
    mean = float(np.vdot(mx - my, mx - my))
    covariance = trace_x + trace_y - 2 * cross
    return {"fid": mean + covariance, "mean_squared_distance": mean,
            "covariance_distance": covariance, "generated_trace": trace_x,
            "reference_trace": trace_y, "cross_root_trace": cross}


def cache_features(path, evaluator, rows, images, policy, metadata):
    source = dict(policy, **metadata, image_hashes=[digest(p) for p in images])
    identity = json.dumps(source, sort_keys=True)
    ids = [r["id"] for r in rows]
    if path.exists():
        with np.load(path, allow_pickle=False) as record:
            if (str(record["provenance"]) == identity and record["ids"].tolist() == ids
                    and record["features"].shape == (len(rows), 2048)
                    and np.isfinite(record["features"]).all()):
                return record["features"]
    features = evaluator.fid_features(images)
    if features.shape != (len(rows), 2048) or not np.isfinite(features).all():
        raise ValueError(f"Invalid Inception features for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            np.savez(out, ids=np.array(ids), features=features, provenance=identity)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return features


def render_partial(args, rows, records, skipped, folds, complete, policy):
    rankings = {}
    for model in MODELS:
        subset = {r["run"]: r for r in records if r["model"] == model}
        if not subset:
            continue
        controls = [r for r in subset.values() if r["method"] == BASELINE[model]]
        orders = {k: sorted(subset, key=lambda run: subset[run]["partitions"][k]["fid"]) for k in folds}
        if len(controls) == 1:
            for r in subset.values():
                r["delta_vs_svd"] = {k: r["partitions"][k]["fid"] - controls[0]["partitions"][k]["fid"] for k in folds}
        rho = None
        if len(subset) >= 2:
            rho = float(spearmanr([orders["half0"].index(i) for i in subset],
                                  [orders["half1"].index(i) for i in subset]).statistic)
        rankings[model] = {"ascending_fid": orders, "half_rank_spearman": rho}
    result = {"complete": complete, "manifest": str(args.manifest.resolve()), "manifest_sha256": digest(args.manifest),
              "count": len(rows), "feature_policy": policy, "seed": FOLD_SEED,
              "split": "Two disjoint halves from a fixed NumPy PCG64 permutation of the shared manifest.",
              "partition_ids": {name: [rows[i]["id"] for i in ix] for name, ix in folds.items()},
              "interpretation": "Search-set plug-in FID; different N have different bias. Halves give descriptive rank stability; neither half is an independent confirmatory test after full-set selection.",
              "rankings": rankings, "runs": records, "skipped_incomplete_or_different_manifest": skipped}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.output, json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/data/search.json")
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts/fid_features/search128")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reports/search128_fid.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    if len(rows) < 4 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Need four or more unique prompt IDs")
    torch.set_num_threads(args.threads)
    evaluator = ImageEvaluator(device="cpu", batch_size=args.batch_size)
    policy = {"device": "cpu", "batch_size": args.batch_size, "threads": args.threads,
              "manifest_sha256": digest(args.manifest), "extractor": "Clean-FID clean InceptionV3W 2048D",
              "weights_sha256": digest(DEFAULT_ASSETS / "inception-2015-12-05.pt"),
              "evaluation_py_sha256": digest(ROOT / "src/blackwell_quant/evaluation.py"),
              "packages": {p: version(p) for p in ["torch", "torchvision", "numpy", "scipy", "Pillow", "clean-fid"]}}
    real = cache_features(args.cache / "real.npz", evaluator, rows,
                          [Path(row["reference_image"]) for row in rows], policy, {"source": "MJHQ"})
    print("REFERENCE", len(real), flush=True)
    permutation = np.random.default_rng(FOLD_SEED).permutation(len(rows))
    folds = dict(full=np.arange(len(rows)), half0=permutation[:len(rows)//2], half1=permutation[len(rows)//2:])
    runs = args.runs or [d for m in MODELS for d in sorted((ROOT / "results" / m / "search1024").iterdir()) if d.is_dir()]
    records, skipped = [], []
    for run in runs:
        manifest = run / "manifest.json"
        if not manifest.exists() or load_manifest(manifest) != rows:
            if args.runs:
                raise ValueError(f"Run manifest must match requested rows exactly: {run}")
            skipped.append(str(run))
            continue
        config = json.loads((run / "config.json").read_text())
        model, method = config["model"], run.name
        path = args.cache / model / f"{method}.npz"
        images = [_image_path(run / "images", row) for row in rows]
        generated = cache_features(path, evaluator, rows, images, policy,
                                   {"source": str(run.resolve()), "config_sha256": digest(run / "config.json")})
        parts = {name: fid_terms(generated[ix], real[ix]) for name, ix in folds.items()}
        records.append({"model": model, "method": method, "run": str(run.resolve()),
                        "feature_cache": str(path.resolve()), "feature_cache_sha256": digest(path), "partitions": parts})
        render_partial(args, rows, records, skipped, folds, False, policy)
        print("SCORED", model, method, {key: round(v["fid"], 5) for key, v in parts.items()}, flush=True)
    render_partial(args, rows, records, skipped, folds, True, policy)


if __name__ == "__main__":
    main()
