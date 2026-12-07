"""Fit two native compensation gains by measuring terminal-image Fréchet distance.

Run under PYTHONPATH=src:scripts:vendor/deepcompressor. Training and confirmation
manifests are disjoint. Coefficients multiply packed BF16 proj_up once on load.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.runtime import ROOT, generate_one, load_pipeline, replace_layers
from run_experiments import sha256_file, state_fingerprint
from search_fid_features import cache_features, fid_terms
from single_image_io import SingleImageTimings, atomic_save_png


def record(path, obj, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError(f"Different experiment identity at {path}")
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Experiment:
    def __init__(self, model, output, source):
        self.model = model
        self.output = output
        config = json.loads((source / "config.json").read_text())
        if config["execution_kind"] != "native" or config["model"] != model:
            raise ValueError("Expected a matched native source run")
        if state_fingerprint(config["state_dir"]) != config["state_fingerprint"]:
            raise ValueError("Source state changed")
        for name, checksum in config["runtime_sha256"].items():
            if sha256_file(ROOT / "src/blackwell_quant" / name) != checksum:
                raise ValueError(f"Source runtime changed at {name}")
        self.pipe = load_pipeline(model)
        replace_layers(self.pipe.transformer, config["state_dir"], "native")
        self.layers = {}
        for name, layer in self.pipe.transformer.named_modules():
            if isinstance(layer, NativeQuantLinear) and (".attn" in name or ".ff." in name):
                group = 0 if ".attn" in name else 1
                self.layers[name] = (group, layer.native.proj_up, layer.native.proj_up.detach().clone())
        if {v[0] for v in self.layers.values()} != {0, 1}:
            raise ValueError("Expected both attention and feedforward projections")
        self.resolution, self.steps = config["resolution"], config["denoising_steps"]
        self.evaluator = ImageEvaluator(device="cuda", batch_size=8)
        self.feature_policy = {"mode": "clean", "device": "cuda", "tf32": False, "batch_size": 8,
                               "extractor_sha256": sha256_file(DEFAULT_ASSETS / "inception-2015-12-05.pt"),
                               "evaluation_sha256": sha256_file(ROOT / "src/blackwell_quant/evaluation.py"),
                               "torch": str(torch.__version__)}
        record(output / "source.json", {"model": model, "source": str(source.resolve()),
               "config_sha256": sha256_file(source / "config.json"), "resolution": self.resolution,
               "steps": self.steps, "state_fingerprint": config["state_fingerprint"],
               "generator_sha256": sha256_file(Path(__file__)), "feature_policy": self.feature_policy,
               "layers": {n: v[0] for n, v in self.layers.items()}}, immutable=True)

    def real(self, split, rows):
        return cache_features(self.output / split / "real.npz", self.evaluator, rows,
                              [Path(r["reference_image"]) for r in rows], self.feature_policy, {"source": "real MJHQ"})

    @torch.no_grad()
    def set_gains(self, gains):
        for group, target, original in self.layers.values():
            target.copy_((original.float() * gains[group]).to(original.dtype))

    def run(self, split, rows, gains, real):
        name = "a%.6f_f%.6f" % tuple(gains)
        root = self.output / split / name
        images = root / "images"
        images.mkdir(parents=True, exist_ok=True)
        record(root / "manifest.json", rows, immutable=True)
        record(root / "gains.json", list(gains), immutable=True)
        timings = SingleImageTimings(root / "samples.jsonl")
        self.set_gains(gains)
        paths = []
        for i, row in enumerate(rows):
            destination = images / (row["filename"] + ".png")
            paths.append(destination)
            if timings.complete(row, destination):
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = generate_one(self.pipe, self.model, row, self.resolution, self.steps)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            atomic_save_png(image, destination)
            timings.record({"filename": row["filename"], "seed": row["seed"], "seconds": seconds,
                            "includes_capture_hooks": False})
            if i % 16 == 0:
                print(split, name, i + 1, "/", len(rows), flush=True)
        features = cache_features(root / "features.npz", self.evaluator, rows, paths,
                                  self.feature_policy, {"source": sha256_file(self.output / "source.json"), "gains": list(gains)})
        score = fid_terms(features, real)
        score.update(count=len(rows), gains=list(gains), features_sha256=sha256_file(root / "features.npz"))
        record(root / "fid.json", score)
        print(split, name, json.dumps(score), flush=True)
        return features, score

    def benchmark(self, rows, chosen):
        # Alternate order in paired prompt blocks to reduce thermal/order effects.
        results = {"base": [], "chosen": []}
        for index in range(13):
            order = list(results) if index % 2 == 0 else list(reversed(results))
            for key in order:
                self.set_gains(chosen if key == "chosen" else [1., 1.])
                torch.cuda.synchronize()
                start = time.perf_counter()
                generate_one(self.pipe, self.model, rows[index % len(rows)], self.resolution, self.steps)
                torch.cuda.synchronize()
                if index >= 3:
                    results[key].append(time.perf_counter() - start)
        return {key: {"seconds": v, "median_seconds": statistics.median(v)} for key, v in results.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["sana", "pixart"], default="sana")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--search", type=Path, default=ROOT / "artifacts/data/search.json")
    p.add_argument("--confirm", type=Path, default=ROOT / "artifacts/data/search_confirm256.json")
    p.add_argument("--search-count", type=int, default=128)
    p.add_argument("--step", type=float, default=0.0625)
    a = p.parse_args()
    if not 0 < a.step < .25 or a.search_count < 4:
        p.error("Positive local radius and at least four search images required")
    exclusive()
    search = load_manifest(a.search)[:a.search_count]
    confirm = load_manifest(a.confirm)
    if (len(search) != a.search_count or
        {r["id"] for r in search} & {r["id"] for r in confirm} or
        {r["prompt"].casefold().strip() for r in search} & {r["prompt"].casefold().strip() for r in confirm} or
        any(r["split"] != "search" for r in search + confirm)):
        raise ValueError("Require two nonoverlapping search manifests")
    record(a.output / "design.json", {
        "model": a.model, "train_count": len(search), "search_sha256": sha256_file(a.search),
        "confirm_count": len(confirm), "confirmation_sha256": sha256_file(a.confirm),
        "step": a.step, "selection": "minimum realized search FID over base, four symmetric probes, and a locally predicted candidate",
        "proposal": "central differences of paired terminal features, 9x9 bounded grid, exact sample-space Frechet metric",
        "confirmation": "evaluate frozen winner and base once; no choice using confirmation scores",
        "parameterization": "scale existing packed BF16 up factors per attention or feedforward family"},
        immutable=True)
    torch.set_num_threads(4)
    # Keep generator settings equal to the source run. The default cuDNN TF32
    # switch affects FP32 scoring only, and must be restored before generation.
    gen_cudnn = torch.backends.cudnn.allow_tf32
    gen_matmul = torch.backends.cuda.matmul.allow_tf32
    exp = Experiment(a.model, a.output, ROOT / "results" / a.model / "search1024/svd_iter_r32")
    original_features = exp.evaluator.fid_features
    def ieee_features(paths):
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return original_features(paths)
        finally:
            torch.backends.cudnn.allow_tf32 = gen_cudnn
            torch.backends.cuda.matmul.allow_tf32 = gen_matmul
    exp.evaluator.fid_features = ieee_features
    step = a.step
    points = [(1.,1.), (1+step,1.), (1-step,1.), (1.,1+step), (1.,1-step)]
    real = exp.real("search", search)
    features, scores = [], []
    for point in points:
        feature, score = exp.run("search", search, point, real)
        features.append(feature.astype(np.float64))
        scores.append(score)
    d_attn = (features[1] - features[2]) / 2
    d_ff = (features[3] - features[4]) / 2
    grid = []
    for x in np.linspace(-1,1,9):
        for y in np.linspace(-1,1,9):
            proxy = features[0] + x * d_attn + y * d_ff
            grid.append((fid_terms(proxy, real)["fid"], float(x), float(y)))
    pred, x, y = min(grid)
    proposed = (1+x*step, 1+y*step)
    if proposed not in points:
        _, score = exp.run("search", search, proposed, real)
        scores.append(score)
    best = min(scores, key=lambda score: score["fid"])
    selection = {"realized_search": scores, "predicted_fid": pred, "proposal": list(proposed),
                 "chosen": best["gains"], "objective": "actual generated-image FID"}
    record(a.output / "selection.json", selection, immutable=True)
    print("FROZEN", best, flush=True)
    real = exp.real("confirm", confirm)
    candidates = list(dict.fromkeys([(1., 1.), tuple(best["gains"])]))
    confirmation = [exp.run("confirm", confirm, point, real)[1] for point in candidates]
    record(a.output / "confirmation.json", {"scores": confirmation, "delta_vs_base": confirmation[-1]["fid"]-confirmation[0]["fid"],
                                               "selection_sha256": sha256_file(a.output / "selection.json")})
    record(a.output / "latency.json", exp.benchmark(search, best["gains"]))

if __name__ == "__main__":
    main()
