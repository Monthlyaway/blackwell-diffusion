"""Final held-out FLUX.1-schnell FID5000 and dedicated deployment latency after the FID2000 gate."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import gc
import importlib.metadata
import math
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import (
    ROOT,
    embedding_provenance,
    encode_manifest,
    encoder_cache_key,
    generate_one,
    load_pipeline,
)
from compare_flux_supervisors import CUSTOM, label, read, read_feature, row_hash
from flux_supervisor_holdout import OUT as HOLDOUT, SEARCH
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import cache_features, digest, fid_terms
from search_flux_gains import BASE, Campaign, save, scoring_precision, source_metadata
from single_image_io import SingleImageTimings, atomic_save_png

OUT = ROOT / "results/flux/extended_final5000"
PANELS = ROOT / "results/fid_protocol"
MANIFEST = PANELS / "final5000.json"
BF_SOURCE = ROOT / "results/flux/search1024/bf16/config.json"
SELECTORS = ["query_FID_round1", "anchored_KID", "radius_adjusted", "query_FID_round2"]


def final_rows():
    registry = read(PANELS / "protocol.json")
    rows = load_manifest(MANIFEST)
    ids = {r["id"] for r in rows}
    texts = {lexical(r["prompt"]) for r in rows}
    if (
        len(rows) != 5000
        or len(ids) != 5000
        or len(texts) != 5000
        or sorted(Counter(r["category"] for r in rows).values()) != [500] * 10
        or registry["panels"]["final5000"] != {"n": 5000, "sha256": digest(MANIFEST)}
        or any(r["split"] != "final5000" for r in rows)
    ):
        raise ValueError("Invalid final MJHQ panel")
    known = {
        ROOT / "artifacts/data" / (k + ".json"): h for k, h in registry["excluded_manifest_sha256"].items()
    }
    known.update(
        {PANELS / (k + ".json"): v["sha256"] for k, v in registry["panels"].items() if k != "final5000"}
    )
    for path, h in known.items():
        other = load_manifest(path)
        if (
            digest(path) != h
            or ids.intersection(r["id"] for r in other)
            or texts.intersection(lexical(r["prompt"]) for r in other)
        ):
            raise ValueError(f"Final panel overlaps or differs from registered input {path}")
    return rows


def protocol(rows):
    search = read(SEARCH / "design.json")
    bf = read(BF_SOURCE)
    if (
        bf["model"] != "flux"
        or bf["execution_kind"] != "bf16"
        or bf["state_dir"] is not None
        or bf["resolution"] != 1024
        or bf["denoising_steps"] != 4
        or bf["encoder_provenance"] != embedding_provenance("flux")
        or any(digest(ROOT / "src/blackwell_quant" / k) != v for k, v in bf["runtime_sha256"].items())
    ):
        raise ValueError("BF16 baseline source changed")
    transformer = ROOT / "artifacts/models/flux/transformer"
    index = read(transformer / "diffusion_pytorch_model.safetensors.index.json")["weight_map"]
    files = sorted({"config.json", "diffusion_pytorch_model.safetensors.index.json", *index.values()})
    spec = dict(
        model="FLUX.1-schnell",
        n=len(rows),
        steps=4,
        resolution=1024,
        guidance=0.0,
        text_length=256,
        batch=1,
        panel_sha256=digest(MANIFEST),
        ordered_ids_sha256=row_hash([r["id"] for r in rows]),
        search_design_sha256=digest(SEARCH / "design.json"),
        holdout_driver_sha256=digest(Path(__file__).with_name("flux_supervisor_holdout.py")),
        bf16_source_sha256=digest(BF_SOURCE),
        bf16_transformer_sha256={f: digest(transformer / f) for f in files},
        selector_order=SELECTORS,
        controls=["custom_unit", "official", "bf16"],
        promotion="Lowest verification2000 FID among frozen roles strictly below both custom unit and official NVFP4; ties use the preregistered selector order.",
        scope="One locked promoted configuration on the reserved category-balanced final5000 panel. Same prompts, seeds, MJHQ references, Inception and generator settings for all four configurations.",
        timing="Cached embedding load and transfer, four denoising steps, VAE and PIL. Three warmups plus ten synchronized complete batch-one calls on the same 13 search prompts. Alternate custom winner and baseline, separately measure official and BF16.",
        uncertainty="Pair candidate, control and reference rows. Ten equal delete-groups, PCG64(20261207), full delta +/- t(9) times paired delete-group SE. Fixed generation seeds.",
        feature_policy=search["feature_policy"],
    )
    save(OUT / "protocol.json", spec, immutable=True)
    return spec


def validate_gate(holdout, selection, order):
    if (
        holdout["n"] != 2000
        or order != SELECTORS
        or set(selection["roles"]) != set(order)
        or set(holdout["roles"]) != set(order + ["custom_unit", "official"])
        or holdout["roles"]["custom_unit"] != label(BASE)
        or holdout["roles"]["official"] != "official"
    ):
        raise ValueError("Unexpected holdout selectors or controls")
    names = holdout["roles"]
    terms = holdout["terms"]
    cutoff = min(terms[names[k]]["fid"] for k in ("custom_unit", "official"))
    if set(names.values()) != set(terms) or not all(math.isfinite(v["fid"]) for v in terms.values()):
        raise ValueError("Incomplete holdout physical configuration scores")
    for role, g in selection["roles"].items():
        if names[role] != label(g):
            raise ValueError("Holdout role and frozen gain differ")
    eligible = [k for k in order if terms[names[k]]["fid"] < cutoff]
    chosen = min(eligible, key=lambda k: terms[names[k]]["fid"], default=None)
    gains = selection["roles"][chosen] if chosen else None
    if chosen != holdout["final5000_role"] or gains != holdout["final5000_gains"]:
        raise ValueError("Published final promotion disagrees with actual holdout FID")
    return chosen, gains


def freeze(spec):
    q, s, d = (HOLDOUT / (k + ".json") for k in ("confirmation", "selection", "design"))
    if not q.is_file():
        raise FileNotFoundError(f"Awaiting the completed extended holdout at {q}")
    result, sel, design = read(q), read(s), read(d)
    if (
        result["selection_sha256"] != digest(s)
        or design["extension"]["search_design_sha256"] != spec["search_design_sha256"]
        or design["extension"]["source_sha256"] != spec["holdout_driver_sha256"]
        or design["extension"]["verification_ids_sha256"]
        != row_hash([r["id"] for r in load_manifest(PANELS / "verification2000.json")])
        or sel["input_sha256"].get(str(d.relative_to(ROOT))) != digest(d)
        or any(digest(ROOT / k) != h for k, h in sel["input_sha256"].items())
    ):
        raise ValueError("Holdout results, evaluated panel or upstream selection changed")
    role, gains = validate_gate(result, sel, design["extension"]["selectors"])
    decision = dict(
        protocol_sha256=digest(OUT / "protocol.json"),
        holdout_sha256=digest(q),
        holdout_selection_sha256=digest(s),
        holdout_design_sha256=digest(d),
        selected_role=role,
        gains=gains,
    )
    save(OUT / "selection.json", decision, immutable=True)
    return decision


def bf16_arm(rows, timing_rows, design):
    """Same unmodified BF16 pipeline and generation entry point as run_experiments.py."""
    root = OUT / "bf16/final5000"
    cfg = dict(
        design_sha256=digest(OUT / "design.json"),
        source_sha256=digest(BF_SOURCE),
        model="flux",
        execution_kind="bf16",
        generation_batch_size=1,
        denoising_steps=4,
        resolution=1024,
        text_length=256,
        guidance=0.0,
        sample_count=len(rows),
    )
    save(root / "config.json", cfg, immutable=True)
    save(root / "manifest.json", rows, immutable=True)
    pipe = load_pipeline("flux")
    images = root / "images"
    images.mkdir(exist_ok=True)
    paths = [images / (r["filename"] + ".png") for r in rows]
    timings = SingleImageTimings(root / "samples.jsonl")
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        if timings.complete(row, path):
            continue
        torch.cuda.synchronize()
        started = time.perf_counter()
        im = generate_one(pipe, "flux", row, 1024, 4)
        torch.cuda.synchronize()
        sec = time.perf_counter() - started
        atomic_save_png(im, path)
        timings.record(
            dict(filename=row["filename"], seed=row["seed"], seconds=sec, includes_capture_hooks=False)
        )
        if (i + 1) % 100 == 0:
            print("BF16", i + 1, "/", len(rows), flush=True)
    time_path = root / "latency.json"
    if not time_path.exists():
        measured = []
        for i, row in enumerate(timing_rows[:13]):
            exclusive()
            torch.cuda.synchronize()
            started = time.perf_counter()
            generate_one(pipe, "flux", row, 1024, 4)
            torch.cuda.synchronize()
            if i >= 3:
                measured.append(
                    dict(filename=row["filename"], seed=row["seed"], seconds=time.perf_counter() - started)
                )
        save(
            time_path,
            dict(
                design_sha256=cfg["design_sha256"],
                samples=measured,
                median_seconds=median(s["seconds"] for s in measured),
                warmup=3,
                repeats=10,
            ),
            immutable=True,
        )
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    ev = ImageEvaluator(device="cuda", batch_size=8)
    policy = design["feature_policy"]
    real_path = OUT / "final5000/real.npz"
    with scoring_precision():
        real = cache_features(
            real_path, ev, rows, [Path(r["reference_image"]) for r in rows], policy, {"source": "real MJHQ"}
        )
        gen = cache_features(
            root / "features.npz", ev, rows, paths, policy, {"config_sha256": digest(root / "config.json")}
        )
    score = dict(
        **fid_terms(gen, real),
        count=len(rows),
        control="bf16",
        features_sha256=digest(root / "features.npz"),
        ref_features_sha256=digest(real_path),
    )
    save(root / "fid.json", score, immutable=True)
    return score, read(time_path)


def measured(rows, spec, decision):
    from promote_pixart import complete_references

    if len(rows) != spec["n"]:
        raise ValueError("Generation cohort length differs from final registration")
    exclusive()
    if torch.cuda.get_device_capability() != (12, 0) or "5090" not in torch.cuda.get_device_name():
        raise ValueError("Requires RTX 5090 SM120")
    search = read(SEARCH / "design.json")
    source = source_metadata("schnell", CUSTOM)
    if (
        source != search["source"]
        or search["generator_tf32"]
        != {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}
        or any(importlib.metadata.version(p) != v for p, v in search["package_versions"].items())
        or any(digest(ROOT / k) != v for k, v in search["source_sha256"].items())
        or any(
            digest(ROOT / "artifacts/models/flux" / k) != v
            for k, v in search["base_component_hashes"].items()
        )
    ):
        raise ValueError("Source generator, package or component differs from search")
    # Preserve the fit's numeric feature policy (BLAS threading is part of its receipt).
    import os

    if search["feature_policy"]["blas_thread_environment"] != {
        k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    }:
        raise ValueError("Run with the same BLAS/OMP environment as the FLUX FID campaign")
    torch.set_num_threads(4)
    archive_hash = complete_references(rows)
    encode_manifest("flux", rows)
    embedding_sha = row_hash(
        [digest(ROOT / "artifacts/embeddings/flux" / (encoder_cache_key(r) + ".pt")) for r in rows]
    )
    design = dict(
        steps=4,
        text_length=256,
        guidance=0.0,
        resolution=1024,
        source=source,
        feature_policy=spec["feature_policy"],
        final_manifest_sha256=spec["panel_sha256"],
        reference_archive_sha256=archive_hash,
        embedding_sha256=embedding_sha,
        driver_sha256=digest(Path(__file__)),
        device=torch.cuda.get_device_name(),
        selection_sha256=digest(OUT / "selection.json"),
        protocol_sha256=decision["protocol_sha256"],
    )
    save(OUT / "design.json", design, immutable=True)
    dh = digest(OUT / "design.json")
    args = SimpleNamespace(output=OUT, model="schnell")
    search_rows = load_manifest(ROOT / "artifacts/data/search.json")
    chosen = decision["gains"]
    scores, timings, dirs = {}, {}, {}
    for ctrl, arms in [
        ("custom", [("custom_unit", BASE), ("selected", chosen)]),
        ("official", [("official", BASE)]),
    ]:
        exp = Campaign(args, design, source, ctrl)
        for role, gains in arms:
            scores[role] = exp.score("final5000", rows, gains)
            dirs[role] = OUT / ctrl / "final5000" / label(gains)
        tp = OUT / "timings" / (ctrl + ".json")
        if not tp.is_file():
            save(
                tp,
                dict(
                    design_sha256=digest(OUT / "design.json"),
                    raw=exp.benchmark(search_rows, chosen if ctrl == "custom" else BASE),
                ),
                immutable=True,
            )
        raw = read(tp)
        if raw["design_sha256"] != digest(OUT / "design.json"):
            raise ValueError("Changed native timing receipt")
        for role, _ in arms:
            timings[role] = raw["raw"]["chosen" if role == "selected" else "baseline"]
        del exp
        gc.collect()
        torch.cuda.empty_cache()
    scores["bf16"], timings["bf16"] = bf16_arm(rows, search_rows, design)
    dirs["bf16"] = OUT / "bf16/final5000"
    ref = OUT / "final5000/real.npz"
    real_hash = digest(ref)
    real, _ = read_feature(ref, rows, real_hash, spec["feature_policy"])
    features = {}
    for k, d in dirs.items():
        cfg = read(d / "config.json")
        timeinfo = timings[k]
        if (
            cfg["design_sha256"] != dh
            or (k == "bf16" and timeinfo["design_sha256"] != dh)
            or scores[k]["count"] != len(rows)
            or scores[k]["ref_features_sha256"] != real_hash
            or read(d / "manifest.json") != rows
            or len(timeinfo["samples"]) != 10
            or timeinfo["repeats"] != 10
            or timeinfo["warmup"] != 3
            or timeinfo["median_seconds"] != median(z["seconds"] for z in timeinfo["samples"])
            or any(not math.isfinite(z["seconds"]) or z["seconds"] <= 0 for z in timeinfo["samples"])
            or [(z["filename"], z["seed"]) for z in timeinfo["samples"]]
            != [(r["filename"], r["seed"]) for r in search_rows[3:13]]
        ):
            raise ValueError(f"Unmatched final arm {k}")
        features[k], _ = read_feature(
            d / "features.npz",
            rows,
            scores[k]["features_sha256"],
            dict(spec["feature_policy"], config_sha256=digest(d / "config.json")),
        )
    pairs = {}
    for k in spec["controls"]:
        s = paired_sensitivity(features["selected"], features[k], real, groups=10, seed=20261207)
        s.pop("omitted_indices")
        if abs(s["full"]["difference"] - (scores["selected"]["fid"] - scores[k]["fid"])) > 1e-7:
            raise ValueError("Inconsistent paired FID")
        pairs[k] = s
    save(
        OUT / "confirmation.json",
        dict(
            n=len(rows),
            design_sha256=dh,
            selection_sha256=digest(OUT / "selection.json"),
            selected_role=decision["selected_role"],
            gains=chosen,
            scores=scores,
            paired_selected_minus=pairs,
            arm_directories={k: str(v.relative_to(OUT)) for k, v in dirs.items()},
            reference_sha256=real_hash,
        ),
        immutable=True,
    )
    save(
        OUT / "latency.json",
        dict(
            design_sha256=dh,
            selection_sha256=digest(OUT / "selection.json"),
            measurements=timings,
            timing=spec["timing"],
        ),
        immutable=True,
    )
    save(
        OUT / "completion.json",
        dict(
            status="measured",
            n=len(rows),
            selected_role=decision["selected_role"],
            confirmation_sha256=digest(OUT / "confirmation.json"),
            latency_sha256=digest(OUT / "latency.json"),
            selection_sha256=digest(OUT / "selection.json"),
        ),
        immutable=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--prepare", action="store_true", help="Register the fresh final panel and four-arm protocol on CPU"
    )
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = final_rows()
        spec = protocol(rows)
        if a.prepare:
            print(
                "Validated FLUX.1-schnell final5000 protocol; 4 matched arms after positive holdout decision."
            )
            return
        decision = freeze(spec)
        if decision["selected_role"] is None:
            save(
                OUT / "completion.json",
                dict(
                    status="not_advanced",
                    n=0,
                    selected_role=None,
                    selection_sha256=digest(OUT / "selection.json"),
                    holdout_sha256=decision["holdout_sha256"],
                ),
                immutable=True,
            )
            return
        measured(rows, spec, decision)


if __name__ == "__main__":
    main()
