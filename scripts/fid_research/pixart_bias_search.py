"""Fit a terminal FID-supervised multiplier for PixArt native FF output bias correction.

Obtain one physical channel direction per block from paired teacher/native outputs
on archived calibration tokens. Only the scalar is searched using generated images.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, generate_one, load_pipeline, replace_layers
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record
from single_image_io import SingleImageTimings, atomic_save_png


@contextlib.contextmanager
def score_precision():
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn


@torch.inference_mode()
def calibrate(pipe, root):
    packer = NunchakuWeightPacker(bits=4)
    directions, states, measurements = {}, {}, []
    for i in range(len(pipe.transformer.transformer_blocks)):
        name = f"transformer_blocks.{i}.ff.net.2"
        layer = pipe.transformer.get_submodule(name)
        if layer.outer != "unit" or layer.rank != 32:
            raise ValueError(f"Unexpected native configuration for {name}")
        means, stats = [], []
        for folder in ("activations", "heldout_activations"):
            path = root / folder / (name + ".pt")
            item = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            x = item["x"].cuda().bfloat16()
            weight, bias = item["weight"].cuda().bfloat16(), item["bias"].cuda().bfloat16()
            teacher = F.linear(x, weight, bias).float()
            actual = layer(x).float()
            error = teacher - actual
            mean = error.mean(0)
            means.append(mean)
            stats.append({"rows": len(x), "input_sha256": digest(path),
                          "relative_mse": float(error.square().sum() / teacher.square().sum()),
                          "coherent_error_fraction": float(mean.square().mean() / error.square().mean())})
        direction = means[0]
        target = layer.native.bias
        # pack_scale permutes BF16 channels. Use the logical biases (including
        # sub-BF16 direction before rounding) each time we fold a new lambda.
        bias = layer.bias.detach().float()
        directions[name] = direction.cpu().numpy()
        states[name] = (target, bias, direction)
        def packed(vector):
            return packer.pack_scale(packer.pad_scale(vector.bfloat16().reshape(-1, 1), group_size=-1), group_size=-1)
        if not torch.equal(packed(bias), target):
            raise ValueError(f"Packed original bias mismatch at {name}")
        zeros = x.new_zeros((8, x.shape[-1]))
        target.copy_(packed(bias + direction))
        if not torch.equal(layer(zeros)[0], (bias + direction).bfloat16()):
            raise ValueError(f"Zero-input native bias check failed at {name}")
        target.copy_(packed(bias))
        measurements.append({"layer": name, "capture": stats, "cosine_mean_error": float(F.cosine_similarity(
            means[0], means[1], dim=0)), "unit_bias_holdout_mean_error_ratio": float(
            (means[1] - direction).square().sum() / means[1].square().sum())})
    return directions, states, measurements


@torch.inference_mode()
def set_strength(states, coefficient):
    packer = NunchakuWeightPacker(bits=4)
    for target, bias, direction in states.values():
        vector = (bias + coefficient * direction).bfloat16().reshape(-1, 1)
        target.copy_(packer.pack_scale(packer.pad_scale(vector, group_size=-1), group_size=-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/pixart/fid_bias_v2")
    p.add_argument("--panels", type=Path, default=ROOT / "results/fid_protocol")
    a = p.parse_args()
    exclusive()
    torch.set_num_threads(8)
    anchor, confirm = (load_manifest(a.panels / (label + ".json")) for label in ("anchor1000", "search400"))
    if (len(anchor) != 1000 or len(confirm) != 400 or
            {r["id"] for r in anchor} & {r["id"] for r in confirm}):
        raise ValueError("Unexpected panel sizes or overlapping splits")
    indices, rerank_indices = [], []
    rng = np.random.default_rng(1219)
    for cat in sorted({r["category"] for r in anchor}):
        ix = [i for i, r in enumerate(anchor) if r["category"] == cat]
        order = rng.permutation(ix).tolist()
        indices.extend(order[:8])
        rerank_indices.extend(order[8:24])
    indices.sort()
    rerank_indices.sort()
    query = [anchor[i] for i in indices]
    root = ROOT / "artifacts/calibration/pixart"
    source = ROOT / "results/pixart/search1024/svd_iter_r32/config.json"
    config = json.loads(source.read_text())
    if state_fingerprint(root / "svd_iter_r32") != config["state_fingerprint"]:
        raise ValueError("Parent calibration state changed")
    for file, expected in config["runtime_sha256"].items():
        if digest(ROOT / "src/blackwell_quant" / file) != expected:
            raise ValueError(f"Parent runtime changed: {file}")
    design = {"model": "pixart", "source_sha256": digest(source), "generator_sha256": digest(Path(__file__)),
              "reference_manifests": {n: digest(a.panels / (n + ".json")) for n in ("anchor1000", "search400")},
              "selection": "propose using 80 replacements in a bank of 1000, rerank the mixed and raw winners plus fixed zero/one on 160 other anchor rows",
              "query_ids": [r["id"] for r in query], "actual_query_count": len(query), "anchor_size": len(anchor),
              "rerank_ids": [anchor[i]["id"] for i in rerank_indices],
              "confirm_size": len(confirm), "confirm_policy": "Evaluate selected, unit conventional bias correction and zero on all fresh 400 prompts",
              "scope": "28 FF output biases only; all W4A4, SVD factors, rank and inference operations identical"}
    out = a.output
    record(out / "design.json", design, immutable=True)
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, root / "svd_iter_r32", "native")
    directions, states, diagnostic = calibrate(pipe, root)
    # GPU reduction order can vary by ulps. On resume, restore the originally
    # measured calibration direction, so all completed pictures retain identity.
    delta_path = out / "channel_directions.npz"
    if not delta_path.exists():
        temp = delta_path.with_suffix(".tmp.npz")
        np.savez(temp, **directions)
        temp.replace(delta_path)
        record(out / "local_errors.json", diagnostic)
    with np.load(delta_path, allow_pickle=False) as saved:
        if set(saved.files) != set(states):
            raise ValueError("Incomplete directions")
        for name, (target, bias, _) in states.items():
            states[name] = (target, bias, torch.from_numpy(saved[name]).to(bias.device))
    evaluator = ImageEvaluator(device="cuda", batch_size=8)
    policy = {"device": "cuda", "mode": "clean", "tf32": False, "batch_size": 8, "torch": str(torch.__version__),
              "weights": digest(DEFAULT_ASSETS / "inception-2015-12-05.pt"),
              "extractor_sha256": digest(ROOT / "src/blackwell_quant/evaluation.py")}
    delta_hash = digest(delta_path)
    def real_features(label, rows):
        with score_precision():
            return cache_features(out / label / "real.npz", evaluator, rows,
                                  [Path(r["reference_image"]) for r in rows], policy, {"source": "MJHQ"})
    def generate(label, rows, strength):
        set_strength(states, strength)
        directory = out / label / f"bias_{strength:+.4f}"
        images = directory / "images"
        images.mkdir(parents=True, exist_ok=True)
        record(directory / "config.json", {"direction_sha256": delta_hash, "strength": strength,
               "design_sha256": digest(out / "design.json")}, immutable=True)
        record(directory / "manifest.json", rows, immutable=True)
        timing = SingleImageTimings(directory / "samples.jsonl")
        paths = []
        for i, row in enumerate(rows):
            path = images / (row["filename"] + ".png")
            paths.append(path)
            if timing.complete(row, path):
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = generate_one(pipe, "pixart", row, config["resolution"], config["denoising_steps"])
            torch.cuda.synchronize()
            sec = time.perf_counter() - start
            atomic_save_png(image, path)
            timing.record({"filename": row["filename"], "seed": row["seed"], "seconds": sec,
                           "includes_capture_hooks": False})
            if i % 50 == 0:
                print(label, strength, i + 1, "/", len(rows), flush=True)
        with score_precision():
            return cache_features(directory / "features.npz", evaluator, rows, paths, policy,
                                  {"source": "pixart native", "config_sha256": digest(directory / "config.json")})
    ref = real_features("anchor", anchor)
    base = generate("anchor", anchor, 0.)
    scores = {}
    def evaluate(k):
        mixed = base.copy()
        if k != 0:
            mixed[indices] = generate("query", query, k)
        score = {"mixed_fid1000": fid_terms(mixed, ref), "query_fid80": fid_terms(mixed[indices], ref[indices])}
        scores[k] = score
        record(out / "measured_scores.json", {str(v): s for v, s in scores.items()})
        print("SEARCH", k, score, flush=True)
        return score["mixed_fid1000"]["fid"]
    f0, fm, fp = evaluate(0.), evaluate(-1.), evaluate(1.)
    curvature = fp + fm - 2 * f0
    k = (fm - fp) / (2 * curvature) if curvature > 0 else (-2 if fm < fp else 2)
    k = round(float(np.clip(k, -2, 2)), 3)
    if k not in scores:
        evaluate(k)
    bank_winner = min(scores, key=lambda v: scores[v]["mixed_fid1000"]["fid"])
    query_winner = min(scores, key=lambda v: scores[v]["query_fid80"]["fid"])
    reranked = {}
    for strength in dict.fromkeys([0., 1., bank_winner, query_winner]):
        mixed = base.copy()
        if strength:
            rows = [anchor[i] for i in rerank_indices]
            mixed[rerank_indices] = generate("rerank", rows, strength)
        reranked[strength] = {
            "mixed_fid1000": fid_terms(mixed, ref),
            "standalone_fid160": fid_terms(mixed[rerank_indices], ref[rerank_indices])}
    winner = min(reranked, key=lambda v: reranked[v]["mixed_fid1000"]["fid"])
    record(out / "selection.json", {"winner": winner, "query_only_winner": query_winner,
           "bank_winner": bank_winner, "scores": {str(v): s for v, s in scores.items()},
           "rerank": {str(v): s for v, s in reranked.items()}, "direction_sha256": delta_hash}, immutable=True)
    real = real_features("confirm", confirm)
    final = {}
    for strength in dict.fromkeys([0., 1., winner]):
        features = generate("confirm", confirm, strength)
        final[str(strength)] = fid_terms(features, real)
    record(out / "confirmation.json", {"scores": final, "selected": winner,
           "delta_fid400": final[str(winner)]["fid"] - final["0.0"]["fid"],
           "delta_vs_unscaled_bias_correction": final[str(winner)]["fid"] - final["1.0"]["fid"]})
    timing = {"svd": [], "selected": []}
    for i in range(13):
        for name in (list(timing) if i % 2 == 0 else list(reversed(timing))):
            set_strength(states, winner if name == "selected" else 0.)
            torch.cuda.synchronize()
            start = time.perf_counter()
            generate_one(pipe, "pixart", query[i], config["resolution"], config["denoising_steps"])
            torch.cuda.synchronize()
            if i >= 3:
                timing[name].append(time.perf_counter() - start)
    record(out / "latency.json", {k: {"seconds": v, "median_seconds": statistics.median(v)} for k, v in timing.items()})

if __name__ == "__main__":
    main()
