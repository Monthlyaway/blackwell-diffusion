"""Prospective paired FID2000 on ordinary PixArt native prefixes with a physical final-FF bias intervention."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.stats import t
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, load_pipeline, replace_layers
from confirm_pixart_terminal import policy, timing_order
from pixart_bias_search import score_precision
from pixart_last_step_fit import CONFIG, LAYER, STATE, read
from pixart_last_step_verify import StepPolicy, receipt
from pixart_terminal_gradient import pack_bias, load_tensors
from pixart_terminal_packed import capture_packed, replay_packed
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record
from single_image_io import atomic_save_png

FIT = ROOT / "results/pixart/last_step_replay_v2"
OUT = ROOT / "results/pixart/paired_last_step_verification2000"
PANEL = ROOT / "results/fid_protocol/verification2000.json"
T5 = ROOT / "artifacts/models/flux/text_encoder_2"
GROUPS = 10


def objhash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def groups(rows):
    labels = np.full(len(rows), -1, dtype=int)
    for category in sorted({r["category"] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r["category"] == category]
        indices.sort(key=lambda i: hashlib.sha256(("pixart-last-step-paired2000-v1/" + rows[i]["id"]).encode()).digest())
        for j, i in enumerate(indices):
            labels[i] = j % GROUPS
    if set(Counter(labels.tolist()).values()) != {len(rows) // GROUPS} or min(labels) < 0:
        raise ValueError("Unbalanced jackknife groups")
    return labels


def prepare():
    plan = read(FIT / "design.json")
    base = read(CONFIG)
    rows = load_manifest(PANEL)
    prior = load_manifest(PANEL.parent / "anchor1000.json") + load_manifest(PANEL.parent / "search400.json")
    known_ids = {r["id"] for r in prior}
    cohort = {r["id"] for r in rows}
    if (read(PANEL.parent / "protocol.json")["panels"]["verification2000"] != {"n": 2000, "sha256": digest(PANEL)}
            or len(rows) != 2000 or len(cohort) != 2000 or len({lexical(r["prompt"]) for r in rows}) != 2000
            or cohort & known_ids or {lexical(r["prompt"]) for r in rows} & {lexical(r["prompt"]) for r in prior}
            or set(Counter(r["category"] for r in rows).values()) != {200}
            or any(r["split"] != "verification2000" for r in rows)
            or plan["source_sha256"] != digest(CONFIG) or plan["layer"] != LAYER
            or any(set(plan[k]) - known_ids for k in ("fit_ids", "rerank_ids", "independent_ids"))
            or base["state_fingerprint"] != state_fingerprint(STATE)
            or base["encoder_provenance"] != embedding_provenance("pixart")
            or any(digest(ROOT / "src/blackwell_quant" / k) != v for k, v in base["runtime_sha256"].items())
            or any(digest(Path(__file__).with_name(k)) != v for k, v in plan["sources"].items())):
        raise ValueError("Registered source or split changed")
    pinned = read(ROOT / "artifacts/data/image_assets.json")["files"][0]
    archive = Path(pinned["path"])
    if digest(archive) != pinned["sha256"]:
        raise ValueError("MJHQ archive changed")
    image_hashes = []
    with ZipFile(archive) as z:
        for row in rows:
            payload = Path(row["reference_image"]).read_bytes()
            if payload != z.read(row["category"] + "/" + row["filename"] + ".jpg"):
                raise ValueError("Reference bytes differ from the pinned source archive")
            image_hashes.append(hashlib.sha256(payload).hexdigest())
    label = groups(rows)
    design = {
        "fit_design_sha256": digest(FIT / "design.json"), "parent_state_fingerprint": base["state_fingerprint"],
        "model": "PixArt-Sigma", "resolution": 1024, "steps": 20, "guidance_scale": 4.5, "batch": 1,
        "runtime": base["runtime_sha256"], "encoder": embedding_provenance("pixart")["sha256"],
        "panel_sha256": digest(PANEL), "n": len(rows), "ordered_ids_sha256": objhash([r["id"] for r in rows]),
        "reference_archive": pinned["sha256"], "ordered_reference_sha256": objhash(image_hashes),
        "group_indices_sha256": objhash(label.tolist()), "groups": GROUPS, "score_policy": policy(),
        "advance": "Use the unaltered prior 40-row rerank gate, require nonzero physically different winner. On rejection publish not_advanced without model execution.",
        "intervention": "One full ordinary native 20-step control per prompt; from its captured qact, ascales, lora_act and terminal residual replay the ordinary packed FF with the frozen terminal bias. Use the same preceding 19 steps for both PNGs.",
        "baseline_check": "All 2000 controls must exactly reproduce the native FF, transformer prediction, guided noise, solver latent, decoded VAE tensor and final RGB bytes under packed zero-bias-change replay.",
        "primary": "Actual paired FID2000 difference (candidate minus control) from all PNGs using registered 8-image GPU clean features, TF32 disabled, identical JPEG reference. Exact empirical FID in float64; report mean-distance and covariance-distance components.",
        "interval": "Delete the same 200 matched real/control/candidate rows in each of ten hash-stratified groups (20 per category/group), compute paired jackknife SE and approximate t(9) CI centered at full difference; report all differences and components. Conditional on sampled native prefixes.",
        "feature_effect": "Per-row Euclidean norm and 2048-coordinate RMS of candidate-control feature differences. Compare distribution to ordinary last-step minus original on the independent80 if available; unrelated prompt cohorts, stochastic prefix included only for ordinary arm.",
        "timing": {"warmup": 3, "timed": 10, "row_ids": [r["id"] for r in rows[:13]],
                   "order": "alternate ordinary unhooked original and ordinary last-step policy with same prompt. Include bias switch, hook install/removal and restore for last-step."},
    }
    path = OUT / "preregistration.json"
    if path.exists():
        existing = read(path)
        if existing["design"] != design:
            raise ValueError("Preregistration changed")
    else:
        if (FIT / "selection.json").exists():
            raise ValueError("Cannot retroactively register after winner exists")
        record(path, {"registered_utc": datetime.now(timezone.utc).isoformat(), "v2_selection_existed": False,
                      "design": design}, immutable=True)
    return rows, design


def implementation():
    """Pin the runnable code separately from the statistical plan registered before selection."""
    import search_fid_features
    from blackwell_quant import evaluation
    p = Path(__file__)
    files = [p, p.with_name("pixart_last_step_verify.py"), p.with_name("pixart_terminal_packed.py"),
             Path(search_fid_features.__file__), Path(evaluation.__file__)]
    record(OUT / "implementation.json", {"preregistration_sha256": digest(OUT / "preregistration.json"),
           "files_sha256": {str(f.resolve().relative_to(ROOT)): digest(f) for f in files}}, immutable=True)


def compare(a, b, real):
    ta, tb = fid_terms(a, real), fid_terms(b, real)
    return {"original": tb, "candidate": ta,
            "delta": {k: ta[k] - tb[k] for k in ("fid", "mean_squared_distance", "covariance_distance")}}


def paired_estimates(a, b, real, label):
    full = compare(a, b, real)
    deleted = [compare(a[label != g], b[label != g], real[label != g]) for g in range(GROUPS)]
    intervals = {}
    for term, center in full["delta"].items():
        values = np.array([d["delta"][term] for d in deleted])
        se = float(np.sqrt((GROUPS - 1) / GROUPS * np.square(values - values.mean()).sum()))
        width = float(t.ppf(.975, GROUPS - 1) * se)
        intervals[term] = {"delete_group_se": se, "approximate_t95": [center-width, center+width]}
    if abs(full["delta"]["mean_squared_distance"] + full["delta"]["covariance_distance"] - full["delta"]["fid"]) > 1e-8:
        raise ValueError("Paired decomposition disagrees")
    return {"full": full, "leave_group_out": deleted, "intervals": intervals}


def pair_paths(directory, row):
    name = row["filename"]
    if Path(name).name != name:
        raise ValueError("Expected basename")
    return [directory / k / (name + ".png") for k in ("original", "candidate")], directory / "pairs" / (name + ".json")


def complete_pair(directory, row, run):
    paths, receipt_path = pair_paths(directory, row)
    if not receipt_path.exists():
        return False
    item = read(receipt_path)
    if item["run"] != run or item["id"] != row["id"] or item["seed"] != row["seed"]:
        raise ValueError(f"Existing pair has wrong identity for {row['id']}")
    return all(path.is_file() and digest(path) == expected
               for path, expected in zip(paths, item["png_sha256"], strict=True))


def publish_pair(directory, row, run, baseline, candidate):
    paths, receipt_path = pair_paths(directory, row)
    hashes = []
    for path, image in zip(paths, (baseline, candidate), strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save_png(image, path)
        hashes.append(digest(path))
    record(receipt_path, {"run": run, "id": row["id"], "seed": row["seed"], "png_sha256": hashes,
                          "ordinary_baseline_replayed_exactly": True})


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "q10": float(np.quantile(x, .1)), "q90": float(np.quantile(x, .9)), "max": float(x.max())}


def displacements(rows, a, b):
    delta = a.astype(np.float64) - b
    l2 = np.linalg.norm(delta, axis=1)
    return {"L2": distribution(l2), "rms": distribution(l2 / math.sqrt(delta.shape[1])),
            "category_L2": {c: distribution(l2[[r["category"] == c for r in rows]]) for c in sorted({r["category"] for r in rows})},
            "rows": [{"id": r["id"], "L2": float(v), "rms": float(v/math.sqrt(delta.shape[1]))}
                     for r, v in zip(rows, l2, strict=True)]}


def optional_stochastic(rows, shared):
    directory = FIT / "independent"
    if not (directory / "fid.json").is_file():
        return {"available": False, "reason": "ordinary independent80 not yet scored"}
    plan = read(directory / "design.json")
    panel = load_manifest(PANEL.parent / "search400.json")
    by_id = {r["id"]: r for r in panel}
    subset = [by_id[k] for k in plan["row_ids"]]
    if (len(subset) != 80 or {r["id"] for r in rows} & set(plan["row_ids"])
            or plan["checkpoint_sha256"] != digest(FIT / "frozen_bias.pt")
            or plan["selection_sha256"] != digest(FIT / "selection.json") or plan["scoring"] != policy()):
        raise ValueError("Independent80 uses a different policy, checkpoint, or set of prompts")
    matrices = {}
    for role in ("original", "last_step"):
        root = directory / role
        hashes = [digest(root / "images" / (r["filename"] + ".png")) for r in subset]
        meta = {**policy(), "source": role, "design_sha256": digest(directory / "design.json"), "image_hashes": hashes}
        with np.load(root / "features.npz", allow_pickle=False) as cache:
            x = cache["features"]
            if (cache["ids"].tolist() != plan["row_ids"] or x.shape != (80, 2048) or not np.isfinite(x).all()
                    or json.loads(str(cache["provenance"])) != meta):
                raise ValueError(f"Unverified ordinary80 features for {role}")
            matrices[role] = x
    ordinary = displacements(subset, matrices["last_step"], matrices["original"])
    ratios = {c: shared["category_L2"][c]["median"] / val["median"] if val["median"] else None
              for c, val in ordinary["category_L2"].items()}
    denom = ordinary["L2"]["median"]
    return {"available": True, "measurement": ordinary, "ratio_of_L2_medians_paired_to_ordinary":
            shared["L2"]["median"] / denom if denom else None, "category_ratios_of_L2_medians": ratios,
            "interpretation": "Disjoint cohorts. The ordinary comparison includes native stochastic prefix divergence and the bias intervention; the paired comparison fixes prefix realization."}


def checkpoint(selection):
    item = load_tensors(FIT / "frozen_bias.pt")
    if (item["run"] != selection["design_sha256"] or item["iteration"] != selection["winner"]
            or item["layer"] != LAYER or item["logical_bias"].shape != (1152,)
            or not torch.isfinite(item["logical_bias"]).all() or item["logical_bias"].dtype != torch.bfloat16
            or item["original"].dtype != torch.bfloat16 or item["original"].shape != (1152,)
            or not torch.equal(pack_bias(item["logical_bias"]), item["packed_bias"])):
        raise ValueError("Invalid frozen checkpoint")
    if selection["run_independent"] and (item["iteration"] == 0 or torch.equal(item["packed_bias"], pack_bias(item["original"]))):
        raise ValueError("A physically zero update cannot be advanced")
    return item


def latency(control, rows):
    samples = {"original": [], "last_step": []}
    for i, row in enumerate(rows[:13]):
        for arm in timing_order(list(samples), i):
            exclusive()
            control.set(arm)
            torch.cuda.synchronize()
            start = time.perf_counter()
            control.render(arm, row)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid native timing")
            if i >= 3:
                samples[arm].append(seconds)
    return {"device": torch.cuda.get_device_name(), "batch": 1, "warmup": 3, "timed": 10,
            "scope": "ordinary full 20-step native generation; last_step includes actual hook management, bias switch, restore",
            "seconds": samples, "median_seconds": {k: median(v) for k, v in samples.items()}}


def experiment(rows, design):
    plan, selection = receipt(FIT)
    if digest(FIT / "design.json") != design["fit_design_sha256"] or plan["source_sha256"] != digest(CONFIG):
        raise ValueError("Pre-registered fit design changed")
    ckpt = checkpoint(selection)
    source = {"preregistration_sha256": digest(OUT / "preregistration.json"),
              "implementation_sha256": digest(OUT / "implementation.json"),
              "selection_sha256": digest(FIT / "selection.json"), "checkpoint_sha256": digest(FIT / "frozen_bias.pt")}
    if not selection["run_independent"]:
        record(OUT / "completion.json", {**source, "status": "not_advanced", "rendered_pairs": 0}, immutable=True)
        return
    exclusive()
    torch.set_num_threads(4)
    cache = encode_manifest("pixart", rows, encoder_override=str(T5))
    embeddings = [digest(cache / (encoder_cache_key(r) + ".pt")) for r in rows]
    source["encoder_sha256"] = embedding_provenance("pixart")["sha256"]
    source["ordered_embedding_sha256"] = objhash(embeddings)
    if source["encoder_sha256"] != design["encoder"]:
        raise ValueError("PixArt encoder changed")
    record(OUT / "execution.json", source, immutable=True)
    run = digest(OUT / "execution.json")
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    layer = pipe.transformer.get_submodule(LAYER)
    if layer.outer != "unit" or layer.rank != 32 or not torch.equal(pack_bias(ckpt["original"]), layer.native.bias.cpu()):
        raise ValueError("Live native model does not match the frozen control")
    eval8 = ImageEvaluator(device="cuda", batch_size=8)
    for i, row in enumerate(rows):
        if complete_pair(OUT, row, run):
            continue
        c, original = capture_packed(pipe, row, 20, 1024)
        check, _, audit = replay_packed(pipe, c, ckpt["original"], eval8, verify_original=True)
        if not audit["capture_bias_exact"] or not np.array_equal(np.asarray(original), np.asarray(check)):
            raise ValueError(f"Ordinary control and packed suffix differ at row {row['id']}")
        candidate, _, audit = replay_packed(pipe, c, ckpt["logical_bias"], eval8)
        if audit["capture_bias_exact"]:
            raise ValueError("Candidate unexpectedly aliases captured original")
        publish_pair(OUT, row, run, original, candidate)
        del c, check, original, candidate
        if (i + 1) % 50 == 0:
            print("PAIRS", i + 1, "/", len(rows), flush=True)
    if not all(complete_pair(OUT, r, run) for r in rows):
        raise ValueError("Incomplete paired generation")
    receipts = [digest(pair_paths(OUT, r)[1]) for r in rows]
    provenance = {"run": run, "ordered_pair_receipts_sha256": objhash(receipts)}
    matrices = {}
    with score_precision():
        for role in ("original", "candidate", "reference"):
            paths = ([Path(r["reference_image"]) for r in rows] if role == "reference" else
                     [OUT / role / (r["filename"] + ".png") for r in rows])
            features = cache_features(OUT / "features" / (role + ".npz"), eval8, rows, paths, policy(),
                                      {**provenance, "source": role})
            if features.shape != (2000, 2048):
                raise ValueError("Incomplete clean features")
            matrices[role] = features
    scores = paired_estimates(matrices["candidate"], matrices["original"], matrices["reference"], groups(rows))
    feature_hashes = {k: digest(OUT / "features" / (k + ".npz")) for k in matrices}
    record(OUT / "fid.json", {**provenance, "n": len(rows), "feature_sha256": feature_hashes, **scores})
    shared = displacements(rows, matrices["candidate"], matrices["original"])
    record(OUT / "feature_displacement.json", {**provenance, "paired": shared,
           "ordinary80": optional_stochastic(rows, shared)})
    lp = OUT / "latency.json"
    if lp.exists():
        if read(lp)["run"] != run:
            raise ValueError("Different benchmark identity")
    else:
        control = StepPolicy(pipe, pack_bias(ckpt["original"]), ckpt["packed_bias"])
        record(lp, {"run": run, **latency(control, rows)})
    record(OUT / "completion.json", {**provenance, "status": "measured", "rendered_pairs": len(rows),
           "fid_sha256": digest(OUT / "fid.json"), "latency_sha256": digest(lp),
           "displacement_sha256": digest(OUT / "feature_displacement.json")})


def self_check():
    from tempfile import TemporaryDirectory
    rng = np.random.default_rng(5551)
    rows = [{"id": str(i), "category": str(i % 10)} for i in range(100)]
    z = rng.normal(size=(100, 16))
    label = groups(rows)
    for g in range(GROUPS):
        assert len({rows[i]["category"] for i in np.flatnonzero(label == g)}) == 10
    q = paired_estimates(z, z, z + .25, label)
    assert q["full"]["delta"]["fid"] == 0 and q["intervals"]["fid"]["approximate_t95"] == [0, 0]
    shift = paired_estimates(z + .75, z + .25, z, label)
    np.testing.assert_allclose(shift["full"]["delta"]["fid"], 8., atol=1e-10)
    assert abs(shift["full"]["delta"]["covariance_distance"]) < 1e-10
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        row = {"filename": "sample", "id": "fixture", "seed": 19}
        a, b = Image.new("RGB", (3, 4), "red"), Image.new("RGB", (3, 4), "green")
        publish_pair(directory, row, "fixture_run", a, b)
        assert complete_pair(directory, row, "fixture_run")
        paths, receipt_path = pair_paths(directory, row)
        paths[0].write_bytes(b"incomplete")
        assert not complete_pair(directory, row, "fixture_run")
        publish_pair(directory, row, "fixture_run", b, a)
        assert complete_pair(directory, row, "fixture_run")
        receipt_path.unlink()
        assert not complete_pair(directory, row, "fixture_run")


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true", help="CPU preregistration, 2000 reference checks and paired regression checks")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, design = prepare()
        self_check()
        implementation()
        if a.prepare:
            print({"rows": len(rows), "groups": GROUPS, "preregistration_sha256": digest(OUT / "preregistration.json"),
                   "implementation_sha256": digest(OUT / "implementation.json")}, flush=True)
        else:
            experiment(rows, design)


if __name__ == "__main__":
    main()
