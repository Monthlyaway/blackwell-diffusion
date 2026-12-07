"""Re-extract historical MJHQ5000 Clean-FID features and measure paired delete-group sensitivity."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import torch
from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, _image_path, load_manifest
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import ROOT, cache_features, digest

METHODS = {"sana": ("i3_output_mse", "svd_iter_r32"),
           "flux": ("custom_i3_output_mse", "custom_svd_iter_r32")}
METRICS = "inception-2015-12-05.pt"


def json_file(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def extract_source(evaluator, policy, rows, images, expected, source, outdir, cache_path):
    tic = time.perf_counter()
    ids = [r["id"] for r in rows]
    metadata = {**policy, **source, "image_hashes": expected}
    full_provenance = json.dumps(metadata, sort_keys=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as f:
            if (str(f["provenance"]) != full_provenance or f["ids"].tolist() != ids
                    or f["features"].shape != (len(rows), 2048)):
                raise ValueError(f"Full cache differs from requested inputs: {cache_path}")
            if [digest(p) for p in images] != expected:
                raise ValueError(f"Current image bytes differ from cache: {cache_path}")
            features = f["features"]
    else:
        parts = []
        for lo in range(0, len(rows), 200):
            chunk_path = cache_path.with_suffix("") / f"{lo:04d}.npz"
            sl = slice(lo, lo + 200)
            features = cache_features(chunk_path, evaluator, rows[sl], images[sl], policy, source)
            with np.load(chunk_path, allow_pickle=False) as f:
                if json.loads(str(f["provenance"]))["image_hashes"] != expected[sl]:
                    raise ValueError(f"Historical image hashes differ from current bytes: {chunk_path}")
            parts.append(features)
            print("FEATURES", source["label"], lo + len(features), f"{time.perf_counter()-tic:.1f}s", flush=True)
        features = np.vstack(parts)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(f, features=features, ids=ids, provenance=full_provenance)
                f.close()
                tmp.replace(cache_path)
            finally:
                tmp.unlink(missing_ok=True)
    if not np.isfinite(features).all():
        raise ValueError(f"Nonfinite features: {cache_path}")
    row = {"source": source, "count": len(ids), "sha256": digest(cache_path),
           "cache": str(cache_path.relative_to(ROOT)), "wall_seconds": time.perf_counter() - tic,
           "image_hashes_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest()}
    write_json(outdir / (source["label"] + ".json"), row)
    return features, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/fid_features/historical5000")
    p.add_argument("--output", type=Path, default=ROOT / "results/reports/historical5000_fid_sensitivity")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    evaluator = ImageEvaluator(device="cpu", batch_size=8)
    datadir = ROOT / "artifacts/data"
    manifest = datadir / "test5000.json"
    rows = load_manifest(manifest)
    sha = digest(manifest)
    if len(rows) != 5000 or len({r["id"] for r in rows}) != 5000:
        raise ValueError("Historical split requires 5000 unique IDs")
    evaluator_hash = digest(ROOT / "src/blackwell_quant/evaluation.py")
    weights_hash = digest(DEFAULT_ASSETS / METRICS)
    policy = {"extractor": "Clean-FID clean InceptionV3W 2048D", "device": "cpu", "threads": 3,
              "batch_size": 8, "manifest_sha256": sha, "evaluation_source_sha256": evaluator_hash,
              "weights_sha256": weights_hash,
              "packages": {p: version(p) for p in ["torch", "torchvision", "numpy", "scipy", "Pillow", "clean-fid"]}}
    registry = json_file(datadir / "image_assets.json")
    archive = datadir / "sources/mjhq/mjhq30k_imgs.zip"
    if digest(archive) != registry["files"][0]["sha256"]:
        raise ValueError("Pinned MJHQ ZIP archive changed")
    with zipfile.ZipFile(archive) as z:
        real_hashes = [hashlib.sha256(z.read(f"{r['category']}/{r['filename']}.jpg")).hexdigest() for r in rows]
    artifacts = {}
    real, artifacts["mjhq"] = extract_source(evaluator, policy, rows, [Path(r["reference_image"]) for r in rows],
                                             real_hashes, {"label": "mjhq", "archive_sha256": registry["files"][0]["sha256"]},
                                             args.output, args.cache / "real.npz")
    comparisons = {}
    for model, methods in METHODS.items():
        folder = ROOT / "results" / model / "test5000"
        plan = json_file(folder / "frozen_plan.json")
        if plan["test_manifest_sha256"] != sha or plan["count"] != 5000:
            raise ValueError("Frozen plan disagrees with manifest")
        features, historical = [], []
        for method in methods:
            run = folder / method
            metrics = json_file(run / "metrics.json")
            request = metrics["scoring_request"]
            historical_source = next(s for s in request["sources"] if s["run"] == str(run))
            if (load_manifest(run / "manifest.json") != rows or rows != request["rows"]
                    or request["evaluation_source_sha256"] != evaluator_hash or request["device"] != "cuda"
                    or request["numeric_policy"]["cuda_matmul_allow_tf32"] or request["numeric_policy"]["cudnn_allow_tf32"]
                    or digest(run / "config.json") != historical_source["config_sha256"]
                    or metrics["metrics"]["fid"]["count"] != 5000 or metrics["metrics"]["fid"]["status"] != "ok"
                    or metrics["evaluation_assets"][METRICS]["files"][0]["sha256"] != weights_hash):
                raise ValueError(f"Historical scorer provenance mismatch: {run}")
            label = model + "_" + method
            fps = [historical_source["images"][r["filename"]] for r in rows]
            source = {"label": label, "metrics_sha256": digest(run / "metrics.json"),
                      "config_sha256": historical_source["config_sha256"], "plan_sha256": digest(folder / "frozen_plan.json")}
            feature, artifacts[label] = extract_source(evaluator, policy, rows,
                [_image_path(run / "images", r) for r in rows], fps, source, args.output, args.cache / model / (method + ".npz"))
            features.append(feature)
            historical.append(metrics["metrics"]["fid"]["mean"])
        t0 = time.perf_counter()
        result = paired_sensitivity(*features, real, groups=20, seed=20261206)
        for name, value in zip(("candidate", "control"), historical):
            result.setdefault("gpu_historical", {})[name] = value
            result.setdefault("cpu_minus_historical", {})[name] = result["full"][name] - value
        result["gpu_historical"]["difference"] = historical[0]-historical[1]
        result["cpu_minus_historical"]["difference"] = result["full"]["difference"] - result["gpu_historical"]["difference"]
        result["sensitivity_wall_seconds"] = time.perf_counter() - t0
        result["method_order"] = list(methods)
        result["manifest_sha256"] = sha
        result["feature_hashes"] = {k:v["sha256"] for k,v in artifacts.items() if k.startswith(model+"_") or k == "mjhq"}
        write_json(args.output / (model + "_paired.json"), result)
        comparisons[model] = {k:v for k,v in result.items() if k != "omitted_indices"}
        print("PAIRED", model, result["full"], result["approximate_t95"], flush=True)
    write_json(args.output / "summary.json", {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter()-tic, "feature_provenance": policy, "artifacts": artifacts,
        "source_sha256": {str(f.relative_to(ROOT)): digest(f) for f in
                          [Path(__file__).resolve(), ROOT / "scripts/paired_fid_sensitivity.py", ROOT / "scripts/search_fid_features.py"]},
        "comparisons": comparisons, "interpretation":
        "I3 minus SVD32, matched prompt/seed/reference, one historical panel. Twenty equal random groups of 250 rows. "
        "Each group is removed from all three feature matrices before recomputing FID. SE is sqrt((G-1)/G sum((delta_g-avg)^2)). "
        "Full CPU difference +/- t(0.975,19)*SE is an unadjusted approximate interval, conditional on this generator seed scheme. "
        "Does not remove high-dimensional finite-sample FID bias, prove population coverage, or quantify new diffusion seeds."})


if __name__ == "__main__":
    main()
