"""Optimize physical PixArt bias updates on actual packed last-step replays and a registered FID bank."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import encoder_cache_key, load_pipeline, replace_layers
from pixart_bias_search import score_precision
from pixart_fid_cotangent import fid_cotangent
from pixart_terminal_gradient import (ANCHOR, BANK, CONFIG, LAYER, ROOT, STATE, checked_checkpoint, digest,
                                      load_tensors, pack_bias, read_bank, record, save_tensors)
from run_experiments import state_fingerprint
from search_fid_features import fid_terms
from single_image_io import atomic_save_png

OUT = ROOT / "results/pixart/last_step_replay"
OLD = ROOT / "results/pixart/terminal_gradient_cpu_scorer"
PANEL = ROOT / "results/fid_protocol/search400.json"
FRACTIONS = [-0.2, 0.2, 0.8, 2.0]
ROUNDS = 2


def sha_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def draw(rows, seed, n, excluded=()):
    groups = []
    excluded = set(excluded)
    for category in sorted({r["category"] for r in rows}):
        pool = [i for i, r in enumerate(rows) if r["category"] == category and r["id"] not in excluded]
        pool.sort(key=lambda i: hashlib.sha256((seed + "/" + rows[i]["id"]).encode()).digest())
        if len(pool) < n:
            raise ValueError("Too few independent prompts")
        groups.append(pool[:n])
    if len(groups) != 10:
        raise ValueError("Expected ten categories")
    return [i for balanced in zip(*groups, strict=True) for i in balanced]


def registry(out):
    rows = load_manifest(ANCHOR)
    evaluation = load_manifest(PANEL)
    source = read(CONFIG)
    old = read(OLD / "design.json")
    scalar = read(BANK / "design.json")
    if (source["state_fingerprint"] != state_fingerprint(STATE) or source["backend"] != "native"
            or source["denoising_steps"] != 20 or source["resolution"] != 1024
            or source["batch_size"] != 1 or len(rows) != 1000 or len(evaluation) != 400
            or {r["id"] for r in rows} & {r["id"] for r in evaluation}
            or any(digest(ROOT / "src/blackwell_quant" / name) != sha for name, sha in source["runtime_sha256"].items())
            or old["source_sha256"] != digest(CONFIG) or scalar["source_sha256"] != digest(CONFIG)
            or scalar["reference_manifests"] != {"anchor1000": digest(ANCHOR), "search400": digest(PANEL)}):
        raise ValueError("Changed registered source or panels")
    rejected = set(old["train_ids"] + old["eval_ids"] + scalar["query_ids"] + scalar["rerank_ids"])
    fit = draw(rows, "pixart-last-step-1/train", 4, rejected)
    rank = draw(rows, "pixart-last-step-1/rerank", 4, rejected | {rows[i]["id"] for i in fit})
    test = draw(evaluation, "pixart-last-step-1/search400", 8)
    real_path = BANK / "anchor/real.npz"
    base_dir = BANK / "anchor/bias_+0.0000"
    if (digest(real_path) != old["reference_bank_sha256"] or digest(base_dir / "features.npz") != old["generated_bank_sha256"]
            or load_manifest(base_dir / "manifest.json") != rows or read(base_dir / "config.json")["strength"] != 0.):
        raise ValueError("Anchor feature banks changed")
    real = read_bank(real_path, rows, [Path(r["reference_image"]) for r in rows], "MJHQ")
    bank = read_bank(base_dir / "features.npz", rows,
                     [base_dir / "images" / (r["filename"] + ".png") for r in rows],
                     "pixart native", digest(base_dir / "config.json"))
    deps = ["pixart_last_step_fit.py", "pixart_last_step_verify.py", "pixart_terminal_packed.py",
            "pixart_terminal_gradient.py", "pixart_terminal_cpu_scorer.py", "pixart_fid_cotangent.py",
            "pixart_clean_vjp.py", "pixart_bias_search.py", "confirm_pixart_terminal.py"]
    all_rows = [rows[i] for i in fit + rank] + [evaluation[i] for i in test]
    design = {"source_sha256": digest(CONFIG), "experiment": "fixed terminal-prefix physical bias updates",
              "state_fingerprint": source["state_fingerprint"], "anchor_manifest_sha256": digest(ANCHOR),
              "heldout_manifest_sha256": digest(PANEL), "prior_scalar_design_sha256": digest(BANK / "design.json"),
              "prior_pilot_design_sha256": digest(OLD / "design.json"), "old_excluded_ids": sorted(rejected),
              "sources": {s: digest(Path(__file__).with_name(s)) for s in deps},
              "base_bank_sha256": digest(base_dir / "features.npz"), "real_bank_sha256": digest(real_path),
              "independent_reference_sha256": {r["id"]: digest(Path(r["reference_image"])) for r in [evaluation[i] for i in test]},
              "embeddings": {r["id"]: digest(ROOT / "artifacts/embeddings/pixart" / (encoder_cache_key(r) + ".pt"))
                             for r in all_rows}, "fit_ids": [rows[i]["id"] for i in fit],
              "rerank_ids": [rows[i]["id"] for i in rank], "independent_ids": [evaluation[i]["id"] for i in test],
              "fit_rule": "At most two updates to the current rounded logical BF16 bias, always recomputing the gradient of the exact FID1000 with current 40 terminal features substituted. RMS direction scaled to original bias RMS. Negative perturbation diagnostic only. Strict minimum with zero first and frozen fraction order. Stop if no positive step improves.",
              "rank_rule": "Rerank original and every accepted iterate on 40 disjoint fixed prefixes. Deploy only if winner improves mixed FID1000 by more than 1e-6 and has smaller FID in at least three of four disjoint category-balanced 10-replacement subpanels.",
              "independent_rule": "80 registered search400 rows, ordinary unfrozen native trajectories at original bias, winner only at last step, and same winner folded at all 20 steps. Actual FID80 and batch-1 end-to-end timing; a matched full FID400 or FID2000 is a separate study.",
              "fractions": FRACTIONS, "rounds": ROUNDS, "layer": LAYER}
    record(out / "design.json", design, immutable=True)
    return rows, fit, rank, bank, real


def feature_bank(base, indices, generated):
    mixed = base.copy()
    mixed[indices] = generated
    return mixed


def save_checked(path, identity, tensors):
    if path.exists():
        existing = checked_checkpoint(path, identity)
        if not all(torch.equal(existing[k], v) for k, v in tensors.items()):
            raise ValueError(f"Unexpected changed values at {path}")
    else:
        save_tensors(path, {**identity, **tensors})


class Study:
    def __init__(self, out, rows, run, pipe, gpu, cpu):
        self.out, self.rows, self.run = out, rows, run
        self.pipe, self.gpu, self.cpu = pipe, gpu, cpu
        self.paths, self.hashes = {}, {}

    def prepare(self, indices, original):
        from pixart_terminal_packed import capture_packed, replay_packed, check_scoring_repeat
        for i in indices:
            r = self.rows[i]
            path = self.out / "capture" / (r["filename"] + ".pt")
            png = path.with_suffix(".png")
            identity = {"run": self.run, "id": r["id"]}
            if path.exists():
                c = checked_checkpoint(path, identity)
                if c["png_sha256"] != digest(png):
                    raise ValueError("Captured prompt no longer matches saved PNG")
            else:
                c, image = capture_packed(self.pipe, r, 20, 1024)
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_save_png(image, png)
                c.update(**identity, png_sha256=digest(png))
                save_tensors(path, c)
            self.paths[i], self.hashes[i] = path, digest(path)
            audit_path = path.with_suffix(".baseline.pt")
            validation = {**identity, "capture_sha256": self.hashes[i]}
            if audit_path.exists():
                checked_checkpoint(audit_path, validation)
            else:
                replay, feature, audit = replay_packed(self.pipe, c, original, self.gpu, verify_original=True)
                with Image.open(png) as image:
                    if not np.array_equal(np.asarray(replay), np.asarray(image.convert("RGB"))):
                        raise ValueError("Baseline native suffix does not reproduce actual pipeline PIL")
                with score_precision():
                    actual = self.gpu.fid_features([png])[0]
                audit.update(check_scoring_repeat(feature, actual))
                save_tensors(audit_path, {**validation, "feature": torch.from_numpy(feature).clone(), "audit": audit,
                                         "exact_pipeline_PIL": True, "clean_features_checked_against_PNG": True})
            print("BASELINE", r["id"], flush=True)

    def features(self, logical, indices, baseline=False):
        from pixart_terminal_packed import replay_packed
        bh = sha_tensor(logical)
        vectors = []
        for i in indices:
            path = self.paths[i]
            if baseline:
                item = load_tensors(path.with_suffix(".baseline.pt"))
            else:
                cache = self.out / "features" / bh / path.name
                ident = {"run": self.run, "bias_sha256": bh, "capture_sha256": self.hashes[i]}
                if cache.exists():
                    item = checked_checkpoint(cache, ident)
                else:
                    _, feature, _ = replay_packed(self.pipe, load_tensors(path), logical, self.gpu)
                    item = {**ident, "feature": torch.from_numpy(feature).reshape(-1).clone()}
                    save_tensors(cache, item)
            vectors.append(item["feature"].numpy().reshape(-1))
        values = np.stack(vectors)
        if values.shape != (len(indices), 2048) or not np.isfinite(values).all():
            raise ValueError("Invalid packed-replay features")
        return values

    def gradient(self, logical, indices, features, cotangents):
        from pixart_terminal_packed import packed_bias_vjp
        bh = sha_tensor(logical)
        vectors = []
        for i, feature, cotangent in zip(indices, features, cotangents, strict=True):
            path = self.paths[i]
            cache = self.out / "gradients" / bh / path.name
            ident = {"run": self.run, "bias_sha256": bh, "capture_sha256": self.hashes[i],
                     "cotangent_sha256": hashlib.sha256(cotangent.tobytes()).hexdigest()}
            if cache.exists():
                saved = checked_checkpoint(cache, ident)
            else:
                g, audit = packed_bias_vjp(self.pipe, load_tensors(path), logical, self.gpu, self.cpu,
                                           cotangent, expected_feature=feature)
                g = g.detach().cpu().float()
                if g.shape != logical.shape or not torch.isfinite(g).all() or not g.norm() > 0:
                    raise ValueError("Malformed native bias VJP")
                saved = {**ident, "gradient": g, "audit": audit}
                save_tensors(cache, saved)
            vectors.append(saved["gradient"])
        return torch.stack(vectors).double()


def fit(out, rows, train, rank, base, real):
    exclusive()
    torch.set_num_threads(4)
    run = digest(out / "design.json")
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    layer = pipe.transformer.get_submodule(LAYER)
    original = layer.bias.detach().cpu().bfloat16()
    if (layer.outer != "unit" or layer.rank != 32 or original.shape != (1152,)
            or not torch.equal(layer.native.bias.cpu(), pack_bias(original))):
        raise ValueError("Incompatible native bias")
    gpu, cpu = ImageEvaluator(device="cuda", batch_size=1), ImageEvaluator(device="cpu", batch_size=1)
    study = Study(out, rows, run, pipe, gpu, cpu)
    study.prepare(train + rank, original)
    current = original
    models = [original]
    fit_history = []
    for it in range(ROUNDS):
        feats = study.features(current, train, baseline=torch.equal(current, original))
        matrix = feature_bank(base, train, feats)
        f0, cot = fid_cotangent(matrix, real)
        if abs(f0 - fid_terms(matrix, real)["fid"]) > 1e-7:
            raise ValueError("FID derivative objective changed")
        gs = study.gradient(current, train, feats, cot[train])
        total = gs.sum(0)
        norm = total.square().mean().sqrt()
        if not torch.isfinite(norm) or not norm > 0:
            raise ValueError("Invalid accumulated FID gradient")
        direction = -total / norm * original.double().square().mean().sqrt()
        diagnostics, candidates = {}, {}
        for a in FRACTIONS:
            new = (current.double() + a * direction).bfloat16()
            delta = new.double() - current.double()
            actual = study.features(new, train)
            f = fid_terms(feature_bank(base, train, actual), real)["fid"]
            # The first projection linearizes the sample FID only; the second
            # also linearizes RGB, BF16 output and the full denoising suffix.
            diagnostics[a] = {"fid1000": f, "observed_delta": f - f0, "bias_gradient_prediction": float(total @ delta),
                              "feature_gradient_prediction": float(np.sum(cot[train] * (actual.astype(np.float64) - feats))),
                              "fraction": a, "changed_channels": int((current != new).sum()),
                              "realized_rms": float(delta.square().mean().sqrt()), "bias_sha256": sha_tensor(new)}
            candidates[a] = new
        winner = min([0.] + [a for a in FRACTIONS if a > 0], key=lambda a: f0 if a == 0 else diagnostics[a]["fid1000"])
        fit_history.append({"iteration": it, "starting_fid": f0, "starting_bias_sha256": sha_tensor(current),
                            "gradient_norm": float(total.norm()), "gradient_coherence": float(total.norm()/gs.norm(dim=1).sum()),
                            "step": winner, "perturbations": diagnostics,
                            "central_slope_at_fraction_0p2": (diagnostics[0.2]["fid1000"] - diagnostics[-0.2]["fid1000"])/0.4,
                            "predicted_unrounded_slope": float(total @ direction)})
        record(out / "training.json", {"design_sha256": run, "iterations": fit_history})
        print("FIT", it, f0, winner, diagnostics, flush=True)
        if winner == 0:
            break
        current = candidates[winner]
        models.append(current)

    baseline = study.features(original, rank, baseline=True)
    baseline_matrix = feature_bank(base, rank, baseline)
    baseline_rank_fid = fid_terms(baseline_matrix, real)["fid"]
    scores = []
    for j, b in enumerate(models):
        feats = baseline if j == 0 else study.features(b, rank)
        total_fid = fid_terms(feature_bank(base, rank, feats), real)["fid"]
        fold_deltas = []
        for k in range(4):
            positions = slice(10*k, 10*k+10)
            # Relative to the same captured 40 prefix controls with only these
            # ten rows replaced. The other 960 unmodified features stay fixed.
            mix = baseline_matrix.copy()
            mix[rank[positions]] = feats[positions]
            fold_deltas.append(fid_terms(mix, real)["fid"] - baseline_rank_fid)
        scores.append({"iterate": j, "bias_sha256": sha_tensor(b), "fid1000": total_fid, "fold_deltas": fold_deltas})
    j = min(range(len(models)), key=lambda i: scores[i]["fid1000"])
    advantage = scores[j]["fid1000"] - scores[0]["fid1000"]
    gate = advantage < -1e-6 and sum(v < 0 for v in scores[j]["fold_deltas"]) >= 3
    winner = models[j]
    ckpt = out / "frozen_bias.pt"
    save_checked(ckpt, {"run": run, "layer": LAYER, "iteration": j},
                 {"logical_bias": winner, "packed_bias": pack_bias(winner), "original": original})
    record(out / "selection.json", {"design_sha256": run, "training_sha256": digest(out / "training.json"),
           "ranked": scores, "winner": j, "delta_fixed_prefix_mixed_fid1000": advantage, "run_independent": bool(gate),
           "checkpoint_sha256": digest(ckpt), "train_count": len(train), "rerank_count": len(rank)}, immutable=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prepare", action="store_true", help="CPU registration and input audit only")
    a = p.parse_args()
    rows, train, rank, base, real = registry(a.out)
    print({"fit": len(train), "rerank": len(rank), "bank_fid": fid_terms(base, real)["fid"],
           "design_sha256": digest(a.out / "design.json")}, flush=True)
    if not a.prepare:
        fit(a.out, rows, train, rank, base, real)


if __name__ == "__main__":
    main()
