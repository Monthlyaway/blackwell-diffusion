"""Prospective final FID5000 and latency for the two-round native FLUX.1-dev gain search."""
import argparse
from datetime import datetime, timezone
import fcntl
import gc
from importlib.metadata import version
import math
import os
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS
from blackwell_quant.research import flux_dev
from compare_flux_supervisors import label, read, read_feature, row_hash
from flux_final5000 import MANIFEST, final_rows
from paired_fid_sensitivity import paired_sensitivity
from promote_pixart import complete_references
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import BASE, Campaign, optimize, save, source_metadata, split_rows


SEARCH = ROOT / "results/flux_dev/direct_fid_gains_v1"
OUT = ROOT / "results/flux_dev/direct_fid_final5000"
DATA = ROOT / "artifacts/data"
LIMIT = 1.05
GROUP_SEED = 20261207


def prepare():
    study = read(SEARCH / "design.json")
    if (study["model"], study["controls"], study["train_base"], study["steps"], study["text_length"],
            study["guidance"], study["resolution"], study["batch_size"], study["rounds"], study["initial_step"]) != (
            "dev", ["official"], "official", 50, 512, 3.5, 1024, 1, 2, 1/16):
        raise ValueError("Wrong native dev search")
    rows = final_rows()
    search, confirm = split_rows(DATA / "search.json", 128, DATA / "search_confirm256.json", 256)
    for key, group, name in (("search", search, "search.json"), ("confirm", confirm, "search_confirm256.json")):
        spec = study[key]
        if (spec["count"] != len(group) or spec["selected_rows_sha256"] != row_hash(group)
                or spec["sha256"] != digest(DATA / name)):
            raise ValueError("Search or development-confirmation manifest differs")
    if (source_metadata("dev", None) != study["source"] or any(digest(ROOT / p) != h
            for p, h in study["source_sha256"].items())):
        raise ValueError("Dev search sources changed")
    smoke = ROOT / "results/flux_dev/smoke"
    costs = {}
    for kind in ("native", "bf16"):
        log = smoke / kind / "samples.jsonl"
        import json
        observations = [json.loads(s) for s in log.read_text().splitlines()]
        costs[kind] = dict(warm_median_seconds=median(r["seconds"] for r in observations if not r["warmup"]),
                           samples_sha256=digest(log))
    spec = dict(model="FLUX.1-dev", search_design_sha256=digest(SEARCH / "design.json"),
        final_manifest_sha256=digest(MANIFEST), final_ids_sha256=row_hash([r["id"] for r in rows]),
        rows=len(rows), dev_source=study["source"]["official"], feature_policy=study["feature_policy"],
        frozen_gate="Use the minimum actual FID128 from the two registered rounds. Advance this frozen "
                    "non-unit gain only if its matched FID256 is strictly below the official unit-gain control "
                    "and its ten-call median batch-one latency is at most 1.05 times control.",
        final="Render both official checkpoint gain settings at 1024px, 50 steps, guidance 3.5, batch 1. "
              "Use the same 5000 prompts, initial seeds, archive MJHQ JPEGs and clean Inception scorer. "
              "Finalize all configurations before FID5000 and never select by final results.",
        timing="Three warmups then ten synchronized cached-embedding generator calls per arm. Alternate "
               "the two native configurations within each prompt. Independently time BF16 in a separate "
               "pipeline on the same 13 prompts. No text encoding, packing, loading or PNG I/O in timers.",
        bf16_scope="BF16 provides matched deployment latency. Its full FID5000 would require about "
                   "32.9 additional GPU hours at 23.68 s/image; the two native arms need about 23.6 hours.",
        smoke_cost_basis=costs,
        uncertainty=dict(groups=10, seed=GROUP_SEED, method="Paired equal-sized group deletions of "
                         "candidate, control and reference rows; t(9) approximate interval, fixed diffusion seeds."),
        implementation={p:digest(Path(__file__).with_name(p)) for p in (Path(__file__).name, "flux_final5000.py",
                       "promote_pixart.py", "compare_flux_supervisors.py", "search_flux_gains.py")},
        sensitivity_sha256=digest(ROOT / "scripts/paired_fid_sensitivity.py"))
    lock = OUT / "protocol.json"
    if lock.exists():
        if read(lock)["design"] != spec:
            raise ValueError("FLUX-dev final protocol changed")
    else:
        if any((SEARCH / p).exists() for p in ("official/search", "rounds", "selection.json", "confirmation.json")):
            raise ValueError("Final promotion rule must be registered before starting the dev search")
        save(lock, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=spec), immutable=True)
    return study, rows, search, confirm


def timing_value(arm, gains, rows):
    samples = arm["samples"]
    if (arm.get("gains") != list(gains) or arm["warmup"] != 3 or arm["repeats"] != 10
            or len(samples) != 10 or [(x["filename"], x["seed"]) for x in samples] !=
            [(r["filename"], r["seed"]) for r in rows[3:13]]
            or any(not math.isfinite(s["seconds"]) or s["seconds"] <= 0 for s in samples)
            or median(s["seconds"] for s in samples) != arm["median_seconds"]):
        raise ValueError("Unmatched single-image latency receipt")
    return arm["median_seconds"]


def verdict(chosen, candidate, control, ratio):
    if not all(math.isfinite(x) for x in [*chosen, candidate, control, ratio]) or ratio <= 0:
        raise ValueError("Undefined promotion inputs")
    return tuple(chosen) != BASE and candidate < control and ratio <= LIMIT


def verified_features(root, study, split, gains, rows, expected, real, reference_sha, check_score=True):
    directory = root / "official" / split / label(gains)
    config = read(directory / "config.json")
    if (expected != read(directory / "fid.json") or expected["gains"] != list(gains)
            or expected["count"] != len(rows) or expected["control"] != "official"
            or expected["ref_features_sha256"] != reference_sha or not math.isfinite(expected["fid"])
            or config != dict(model="flux_dev", execution_kind="native", execution_system="nunchaku_fused_flux_v2",
                denoising_steps=50, encoder_provenance=study["source"]["official"]["encoder_provenance"],
                generation_batch_size=1, resolution=1024, guidance=3.5, max_sequence_length=512,
                gains=list(gains), control="official", design_sha256=digest(root / "design.json"), sample_count=len(rows))
            or read(directory / "manifest.json") != rows):
        raise ValueError(f"Changed candidate config, manifest or score at {directory}")
    features, info = read_feature(directory / "features.npz", rows, expected["features_sha256"],
                                  dict(study["feature_policy"], config_sha256=digest(directory / "config.json")))
    if info["image_hashes"] != [digest(directory / "images" / (r["filename"] + ".png")) for r in rows]:
        raise ValueError("Generated image bytes differ from the scored PNGs")
    if check_score and abs(fid_terms(features, real)["fid"] - expected["fid"]) > 1e-7:
        raise ValueError("Failed to reproduce measured native FID")
    return features


def reference(root, study, split, rows):
    path = root / split / "real.npz"
    sha = digest(path)
    refs, info = read_feature(path, rows, sha, dict(study["feature_policy"], source="real MJHQ"))
    if info["image_hashes"] != [digest(Path(r["reference_image"])) for r in rows]:
        raise ValueError("Reference JPEG bytes differ from scored features")
    if split in ("search", "confirm") and info["image_hashes"] != study[split]["reference_image_sha256"]:
        raise ValueError("Search reference fingerprint changed")
    return refs, sha


def freeze(study, search, confirm):
    selection = read(SEARCH / "selection.json")
    if selection["design_sha256"] != digest(SEARCH / "design.json"):
        raise ValueError("Search selection has a different generator design")
    refs, sha = reference(SEARCH, study, "search", search)
    def measurement(gains):
        expected = read(SEARCH / "official/search" / label(gains) / "fid.json")
        verified_features(SEARCH, study, "search", gains, search, expected, refs, sha)
        return expected
    def verify_round(index, actual):
        if actual != read(SEARCH / "rounds" / f"{index}.json"):
            raise ValueError("Frozen round differs from its real FID probes")
    chosen, trials = optimize(measurement, study["rounds"], study["initial_step"], verify_round)
    if selection["chosen"] != chosen or selection["realized_search_scores"] != trials:
        raise ValueError("Stored gains differ from search-optimized winner")
    report = read(SEARCH / "confirmation.json")
    if (report["count"] != len(confirm) or report["selection_sha256"] != digest(SEARCH / "selection.json")
            or set(report["controls"]) != {"official"}):
        raise ValueError("Changed development confirmation")
    base, cand = report["controls"]["official"], report["chosen"]
    refs, sha = reference(SEARCH, study, "confirm", confirm)
    verified_features(SEARCH, study, "confirm", BASE, confirm, base, refs, sha)
    if tuple(chosen) == BASE:
        if cand != base:
            raise ValueError("Unit-gain alias differs from official control")
    else:
        verified_features(SEARCH, study, "confirm", chosen, confirm, cand, refs, sha)
    if report["delta_chosen_minus_control"] != {"official":cand["fid"] - base["fid"]}:
        raise ValueError("Stored delta differs")
    times = read(SEARCH / "latency.json")["measurements"]["official"]
    if set(times) != ({"baseline"} if tuple(chosen) == BASE else {"baseline", "chosen"}):
        raise ValueError("Unexpected gain timing arms")
    control_latency = timing_value(times["baseline"], BASE, search)
    chosen_latency = timing_value(times.get("chosen", times["baseline"]), chosen, search)
    ratio = chosen_latency/control_latency
    decision = dict(chosen=chosen, advance=verdict(chosen, cand["fid"], base["fid"], ratio),
                    confirmation_fid=dict(selected=cand["fid"], official=base["fid"]),
                    median_seconds=dict(selected=chosen_latency, official=control_latency), latency_ratio=ratio,
                    protocol_sha256=digest(OUT / "protocol.json"),
                    search_receipts={p:digest(SEARCH / p) for p in ("selection.json", "rounds/0.json",
                                     "rounds/1.json", "confirmation.json", "latency.json")})
    save(OUT / "selection.json", decision, immutable=True)
    return decision


def bf16_latency(rows):
    path = OUT / "timings/bf16.json"
    if not path.exists():
        pipe = flux_dev.load_pipeline("bf16")
        samples = []
        for i, row in enumerate(rows[:13]):
            exclusive()
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = flux_dev.generate_one(pipe, row, steps=50, resolution=1024)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            del image
            if i >= 3:
                samples.append(dict(filename=row["filename"], seed=row["seed"], seconds=seconds))
        save(path, dict(design_sha256=digest(OUT / "design.json"), median_seconds=median(s["seconds"] for s in samples),
                        samples=samples, repeats=10, warmup=3), immutable=True)
    arm = read(path)
    if arm["design_sha256"] != digest(OUT / "design.json"):
        raise ValueError("Unmatched BF16 timing source")
    timing_value(dict(arm, gains=[]), [], rows)
    return arm


def measured(study, rows, search, decision):
    exclusive()
    if (torch.cuda.get_device_capability() != (12, 0) or "5090" not in torch.cuda.get_device_name()
            or any(version(k) != v for k,v in study["package_versions"].items())
            or any(os.environ.get(k) != v for k,v in study["feature_policy"]["blas_thread_environment"].items())
            or study["generator_tf32"] != dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32)
            or any(digest(flux_dev.BASE / p) != h for p,h in study["base_component_hashes"].items())
            or digest(DEFAULT_ASSETS / "inception-2015-12-05.pt") != study["feature_policy"]["extractor_sha256"]):
        raise ValueError("Hardware, runtime, numeric settings or model differs from fitting")
    torch.set_num_threads(4)
    ref_sha = complete_references(rows)
    flux_dev.encode_rows(rows + search[:13])
    design = dict(source=study["source"], steps=50, text_length=512, resolution=1024, guidance=3.5,
        feature_policy=study["feature_policy"], device=torch.cuda.get_device_name(),
        protocol_sha256=decision["protocol_sha256"], selection_sha256=digest(OUT / "selection.json"),
        final_manifest_sha256=digest(MANIFEST), reference_archive_sha256=ref_sha,
        ordered_embedding_sha256=row_hash([digest(flux_dev.embedding_path(r)) for r in rows + search[:13]]))
    save(OUT / "design.json", design, immutable=True)
    session = Campaign(SimpleNamespace(output=OUT, model="dev"), design, study["source"], "official")
    arms = {"official":BASE, "selected":decision["chosen"]}
    scores = {name:session.score("final5000", rows, gains) for name,gains in arms.items()}
    timing_path = OUT / "timings/native.json"
    if not timing_path.exists():
        save(timing_path, dict(design_sha256=digest(OUT / "design.json"), raw=session.benchmark(search, decision["chosen"])),
             immutable=True)
    del session
    gc.collect()
    torch.cuda.empty_cache()
    raw = read(timing_path)
    if raw["design_sha256"] != digest(OUT / "design.json"):
        raise ValueError("Unmatched final native timing")
    times = {name:raw["raw"][key] for name,key in (("official","baseline"),("selected","chosen"))}
    for name,gains in arms.items():
        timing_value(times[name], gains, search)
    times["bf16"] = bf16_latency(search)
    real, sha = reference(OUT, study, "final5000", rows)
    features = {name:verified_features(OUT, study, "final5000", gains, rows, scores[name], real, sha, check_score=False)
                for name,gains in arms.items()}
    interval = paired_sensitivity(features["selected"], features["official"], real, 10, GROUP_SEED)
    interval.pop("omitted_indices")
    if any(abs(interval["full"][k] - scores[name]["fid"]) > 1e-6
           for k,name in (("candidate","selected"),("control","official"))):
        raise ValueError("FID in paired-sensitivity calculation disagrees with original panel")
    save(OUT / "confirmation.json", dict(n=len(rows), scores=scores, gains=decision["chosen"],
         paired_selected_minus_official=interval, reference_sha256=sha, design_sha256=digest(OUT / "design.json"),
         selection_sha256=digest(OUT / "selection.json")), immutable=True)
    save(OUT / "latency.json", dict(measurements=times, design_sha256=digest(OUT / "design.json"),
         speedup_over_bf16={k:times["bf16"]["median_seconds"]/times[k]["median_seconds"] for k in arms}), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study, rows, search, confirm = prepare()
        if args.prepare:
            print("Registered", OUT / "protocol.json")
            return
        decision = freeze(study, search, confirm)
        completion = dict(selection_sha256=digest(OUT / "selection.json"), protocol_sha256=decision["protocol_sha256"])
        if decision["advance"]:
            measured(study, rows, search, decision)
            completion.update(status="measured", n=len(rows), confirmation_sha256=digest(OUT / "confirmation.json"),
                              latency_sha256=digest(OUT / "latency.json"))
        else:
            completion.update(status="not_advanced", n=0)
        save(OUT / "completion.json", completion, immutable=True)


if __name__ == "__main__":
    main()
