"""Measure ordinary native trajectories and latency for a prospectively accepted final-step PixArt bias."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import time

import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, encoder_cache_key, generate_one, load_pipeline, replace_layers
from confirm_pixart_terminal import policy, timing_order, verified_bank
from pixart_bias_search import score_precision
from pixart_last_step_fit import BANK, CONFIG, LAYER, OUT, PANEL, STATE, digest, load_tensors, pack_bias, read, record
from search_fid_features import cache_features, fid_terms
from single_image_io import SingleImageTimings, atomic_save_png


class StepPolicy:
    """Use the original prefix for 19 calls and copy the registered bias immediately before call 20."""
    def __init__(self, pipe, original, winner):
        self.pipe = pipe
        self.physical = pipe.transformer.get_submodule(LAYER).native.bias
        self.original = original.to(self.physical)
        self.winner = winner.to(self.physical)
        if not torch.equal(self.original, self.physical):
            raise ValueError("Ordinary native model starts with an unexpected bias")

    @torch.no_grad()
    def set(self, arm):
        if arm not in ("original", "last_step", "all_steps"):
            raise ValueError(f"Unknown arm {arm}")
        self.physical.copy_(self.winner if arm == "all_steps" else self.original)

    def render(self, arm, row):
        if arm != "last_step":
            return generate_one(self.pipe, "pixart", row, 1024, 20)
        calls = 0

        def before_step(_module, _args):
            nonlocal calls
            calls += 1
            if calls == 20:
                self.physical.copy_(self.winner)

        try:
            with self.pipe.transformer.register_forward_pre_hook(before_step):
                image = generate_one(self.pipe, "pixart", row, 1024, 20)
            if calls != 20:
                raise ValueError(f"Expected 20 denoising calls, observed {calls}")
            return image
        finally:
            with torch.no_grad():
                self.physical.copy_(self.original)


def receipt(out):
    plan = read(out / "design.json")
    selection = read(out / "selection.json")
    if (selection["design_sha256"] != digest(out / "design.json")
            or selection["training_sha256"] != digest(out / "training.json")
            or selection["checkpoint_sha256"] != digest(out / "frozen_bias.pt")
            or plan["source_sha256"] != digest(CONFIG) or plan["heldout_manifest_sha256"] != digest(PANEL)):
        raise ValueError("Frozen plan, checkpoint or panel changed")
    winner = min(range(len(selection["ranked"])), key=lambda i: selection["ranked"][i]["fid1000"])
    delta = selection["ranked"][winner]["fid1000"] - selection["ranked"][0]["fid1000"]
    allowed = delta < -1e-6 and sum(v < 0 for v in selection["ranked"][winner]["fold_deltas"]) >= 3
    if allowed != selection["run_independent"] or winner != selection["winner"]:
        raise ValueError("Deployment gate disagrees with measured rerank")
    return plan, selection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    out = a.out
    plan, selection = receipt(out)
    dest = out / "independent"
    source = {"selection_sha256": digest(out / "selection.json"), "checkpoint_sha256": selection["checkpoint_sha256"]}
    if not selection["run_independent"]:
        record(dest / "completion.json", {**source, "status": "screen did not meet prospective gate",
                                          "independent_images_rendered": 0}, immutable=True)
        print("No independent render qualified", flush=True)
        return
    # Ensure execution code and canonical parent are identical to fit registration.
    from run_experiments import state_fingerprint
    if (state_fingerprint(STATE) != plan["state_fingerprint"] or
            any(digest(Path(__file__).with_name(s)) != h for s, h in plan["sources"].items())):
        raise ValueError("Registered code or model state changed")
    ckpt = load_tensors(out / "frozen_bias.pt")
    if (ckpt["iteration"] != selection["winner"] or ckpt["run"] != selection["design_sha256"]
            or ckpt["layer"] != LAYER or not torch.equal(ckpt["packed_bias"], pack_bias(ckpt["logical_bias"]))):
        raise ValueError("Invalid frozen bias")
    all_rows = load_manifest(PANEL)
    index = {r["id"]: i for i, r in enumerate(all_rows)}
    ix = [index[name] for name in plan["independent_ids"]]
    rows = [all_rows[i] for i in ix]
    if len(set(ix)) != len(ix) or len(ix) != 80:
        raise ValueError("Incomplete registered independent panel")
    if any(digest(Path(r["reference_image"])) != plan["independent_reference_sha256"][r["id"]]
           or digest(ROOT / "artifacts/embeddings/pixart" / (encoder_cache_key(r) + ".pt")) != plan["embeddings"][r["id"]]
           for r in rows):
        raise ValueError("Registered independent reference or embedding changed")
    pcy = policy()
    # If the original 400 image bank is available before independent generation,
    # freeze its receipt. The primary independent result always uses the 80 full
    # trajectories; the optional 400-row figure contains only 80 substitutions.
    archive_dir = BANK / "confirm/bias_+0.0000"
    archive = archive_dir / "features.npz"
    registration_path = dest / "design.json"
    previous = read(registration_path) if registration_path.exists() else {}
    use_archive = previous.get("archive_sha256", digest(archive) if archive.exists() else None)
    base = None
    if use_archive:
        cfg = read(archive_dir / "config.json")
        if (use_archive != digest(archive) or cfg["strength"] != 0 or load_manifest(archive_dir / "manifest.json") != all_rows
                or cfg["design_sha256"] != digest(BANK / "design.json")):
            raise ValueError("Archive is not the original-bias 400-row control")
        base = verified_bank(archive, all_rows, [archive_dir / "images" / (r["filename"] + ".png") for r in all_rows],
                             {**pcy, "source": "pixart native", "config_sha256": digest(archive_dir / "config.json")})
    registration = dict(source, dataset_sha256=digest(PANEL), archive_sha256=use_archive,
                        row_ids=plan["independent_ids"], scoring=pcy,
                        arms=["original", "last_step", "all_steps"], dedicated_timing={"warmups": 3, "timed": 10})
    record(registration_path, registration, immutable=True)
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    control = StepPolicy(pipe, pack_bias(ckpt["original"]), ckpt["packed_bias"])
    ev = ImageEvaluator(device="cuda", batch_size=8)
    arms = registration["arms"]
    dirs = {k: dest / k for k in arms}
    paths, timers = {}, {}
    for k, path in dirs.items():
        imgdir = path / "images"
        imgdir.mkdir(parents=True, exist_ok=True)
        paths[k] = [imgdir / (r["filename"] + ".png") for r in rows]
        timers[k] = SingleImageTimings(path / "samples.jsonl")
    for i, row in enumerate(rows):
        for k in timing_order(arms, i):
            path = paths[k][i]
            if timers[k].complete(row, path):
                continue
            control.set(k)
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = control.render(k, row)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            atomic_save_png(image, path)
            timers[k].record({"filename": row["filename"], "seed": row["seed"], "seconds": elapsed,
                              "includes_capture_hooks": False, "physical_bias_policy": k})
        if (i + 1) % 10 == 0:
            print("INDEPENDENT", i + 1, "/", len(rows), flush=True)
    with score_precision():
        reference = cache_features(dest / "real80.npz", ev, rows, [Path(r["reference_image"]) for r in rows], pcy, {"source": "MJHQ"})
        full_ref = None
        if base is not None:
            full_ref = cache_features(dest / "real400.npz", ev, all_rows, [Path(r["reference_image"]) for r in all_rows], pcy, {"source": "MJHQ"})
        scores = {}
        for k in arms:
            feat = cache_features(dirs[k] / "features.npz", ev, rows, paths[k], pcy,
                                  {"source": k, "design_sha256": digest(registration_path)})
            scores[k] = {"actual_fid80": fid_terms(feat, reference)["fid"]}
            if base is not None:
                mixed = base.copy()
                mixed[ix] = feat
                scores[k]["mixed_fid400_80_replacements"] = fid_terms(mixed, full_ref)["fid"]
    record(dest / "fid.json", dict(source, n=80, scores=scores), immutable=True)
    samples = {k: [] for k in arms}
    for i, row in enumerate(rows[:13]):
        for arm in timing_order(arms, i):
            exclusive()
            control.set(arm)
            torch.cuda.synchronize()
            start = time.perf_counter()
            control.render(arm, row)
            torch.cuda.synchronize()
            if i >= 3:
                samples[arm].append(time.perf_counter() - start)
    record(dest / "latency.json", {"scope": "end-to-end batch-1; last-step includes hook installation/removal and two device bias copies",
                                   "device": torch.cuda.get_device_name(), "samples_seconds": samples,
                                   "median_seconds": {k: median(v) for k, v in samples.items()}})
    record(dest / "completion.json", {**source, "status": "measured", "independent_images_rendered": 240,
           "fid_sha256": digest(dest / "fid.json"), "latency_sha256": digest(dest / "latency.json")})


if __name__ == "__main__":
    main()
