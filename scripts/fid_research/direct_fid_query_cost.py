"""Reconstruct image-generation cost and the incumbent along three archived native FID128 searches."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import flux_dev_final5000 as dev
import sana_radius_supervisor as sana
from atomic_metadata import atomic_write_text
from compare_flux_supervisors import label, read, row_hash
from flux_direction_stability import feature_bank
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import BASE, optimize, split_rows

OUT = ROOT / "results/reports/direct_fid_query_cost"
DATA = ROOT / "artifacts/data"
MODELS = {"sana":("SANA-1.6B", sana.SOURCE), "schnell":("FLUX.1-schnell", ROOT / "results/flux/direct_fid_gains_v1"),
          "dev":("FLUX.1-dev", dev.SEARCH)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timing(path, rows):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    by_name = {entry["filename"]:entry for entry in lines}
    require(len(by_name) == len(lines) == len(rows) and set(by_name) == {r["filename"] for r in rows},
            f"Incomplete or duplicate timing rows at {path}")
    seconds = []
    for row in rows:
        entry = by_name[row["filename"]]
        value = entry["seconds"]
        require(type(entry["seed"]) is int and entry["seed"] == row["seed"] and entry["includes_capture_hooks"] is False
                and type(value) in (int, float) and math.isfinite(value) and value > 0, f"Invalid timing row at {path}")
        seconds.append(value)
    return math.fsum(seconds)


def measured(model, root, design, split, rows, score, real, real_sha):
    gains = score["gains"]
    if model == "sana":
        folder = root / split / sana.label(gains)
        matrix, terms, expected = sana.candidate_features(root, split, rows, gains, real)
        require(expected == score, "The selection and SANA candidate scores differ")
        config = folder / "gains.json"
    else:
        arm = score["control"]
        folder = root / arm / split / label(gains)
        config = folder / "config.json"
        expected_config = dict(model=("flux" if model == "schnell" else "flux_dev"), execution_kind="native",
            execution_system="nunchaku_fused_flux_v2", denoising_steps=design["steps"],
            encoder_provenance=design["source"]["official"]["encoder_provenance"], generation_batch_size=1,
            resolution=design["resolution"], guidance=design["guidance"], max_sequence_length=design["text_length"],
            gains=gains, control=arm, design_sha256=digest(root / "design.json"), sample_count=len(rows))
        require(read(config) == expected_config and read(folder / "manifest.json") == rows and read(folder / "fid.json") == score
                and score["count"] == len(rows) and score["ref_features_sha256"] == real_sha, f"FLUX identity at {folder}")
        image_hashes = [digest(folder / "images" / (r["filename"]+".png")) for r in rows]
        matrix = feature_bank(folder / "features.npz", score["features_sha256"], [r["id"] for r in rows],
                              dict(design["feature_policy"], config_sha256=digest(config), image_hashes=image_hashes))
        terms = fid_terms(matrix, real)
    require(all(np.isfinite(score[k]) and abs(v-score[k]) < 1e-7 for k,v in terms.items()), f"FID terms differ at {folder}")
    files = [folder / n for n in ("manifest.json","fid.json","samples.jsonl","features.npz")] + [config]
    source = dict(folder=str(folder.relative_to(ROOT)), sha256={p.name:digest(p) for p in files}, real_sha256=real_sha)
    return matrix, terms, timing(folder / "samples.jsonl", rows), source


def rounds(model, root, design, selection, recorded):
    by_gain = {tuple(x["gains"]):x for x in recorded}
    require(len(by_gain) == len(recorded) and tuple(recorded[0]["gains"]) == BASE, "Expected distinct baseline-first queries")
    if model == "sana":
        require(selection["objective"] == "actual generated-image FID" and design["step"] == 0.0625 and
                tuple(by_gain) == sana.POINTS and tuple(selection["proposal"]) == BASE and
                abs(selection["predicted_fid"] - recorded[0]["fid"]) < 1e-7, "Unexpected SANA candidate sequence or proposal")
        best = min(recorded, key=lambda s:s["fid"])["gains"]
        require(best == selection["chosen"], "SANA selected gain differs from its minimum realized FID")
        return [dict(round=1, incumbent=list(BASE), selected=best, radius=design["step"], changed=best != list(BASE),
                     through_query=len(recorded), candidate_gains=list(map(list, by_gain)), repeated_proposal=selection["proposal"])]

    accepted = []
    seen = set()
    def audit(i, payload):
        require(payload == read(root / "rounds" / f"{i}.json"), "Round receipt disagrees with the physical FID replay")
        gains = [s["gains"] for s in payload["realized_search_scores"]]
        seen.update(map(tuple, gains))
        accepted.append(dict(round=i + 1, incumbent=payload["incumbent"], selected=payload["selected"], radius=payload["radius"],
                             changed=payload["selected"] != payload["incumbent"], through_query=len(seen), candidate_gains=gains,
                             round_sha256=digest(root / "rounds" / f"{i}.json")))
    chosen, scores = optimize(lambda p:by_gain[p], design["rounds"], design["initial_step"], audit)
    require(scores == recorded and selection["chosen"] == chosen, "FLUX realized query order or winner changed")
    return accepted


def paired(root, path, rows, wins, matrices, reference, proofs):
    refpath = root / "confirm" / "real.npz"
    paths = [ROOT / p["folder"] / "features.npz" for p in proofs] + [refpath]
    src = read(path)
    ids = hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()
    require(src["cache_sha256"] == {str(p):digest(p) for p in paths} and src["ids_sha256"] == ids,
            "Paired confirmation source banks or IDs differ")
    replay = paired_sensitivity(*matrices, reference, src["groups"], src["seed"])
    for k in ("groups","group_size","seed","count","omitted_indices"):
        require(src[k] == replay[k], f"Paired allocation differs at {k}")
    for k in ("leave_group_out_delta","delete_group_se","approximate_t95"):
        np.testing.assert_allclose(src[k], replay[k], rtol=0, atol=1e-7)
    for k in ("candidate","control","difference"):
        require(abs(src["full"][k]-replay["full"][k]) < 1e-7, f"Paired FID mismatch at {k}")
    require(abs(src["full"]["difference"]-wins) < 1e-7,"Confirmation and paired estimate differ")
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path), approximate_t95=src["approximate_t95"],
                groups=src["groups"], seed=src["seed"])


def run_model(model):
    name, root = MODELS[model]
    design, selection, confirm = [read(root / p) for p in ("design.json","selection.json","confirmation.json")]
    is_sana = model == "sana"
    mode = "SVD32" if is_sana else design["train_base"]
    search_path, confirm_path = DATA / "search.json", DATA / "search_confirm256.json"
    search, holdout = split_rows(search_path,128,confirm_path,256)
    if is_sana:
        src = read(root / "source.json")
        cfg = Path(src["source"]) / "config.json"
        require(src["model"] == design["model"] == "sana" and digest(cfg) == src["config_sha256"]
                and read(cfg)["state_fingerprint"] == src["state_fingerprint"] and read(cfg)["execution_kind"] == "native"
                and [src["steps"],src["resolution"]] == [20,1024] and [design["train_count"],design["confirm_count"]] == [128,256]
                and [design["search_sha256"],design["confirmation_sha256"]] == [digest(search_path),digest(confirm_path)]
                and src["generator_sha256"] == digest(ROOT / "scripts/fid_research/search_gains.py"), "SANA source changed")
        steps, method = src["steps"], "SVD32"
        base, chosen = confirm["scores"]
        recorded = selection["realized_search"]
        reported_delta = confirm["delta_vs_base"]
        def reference(split, rows):
            return sana.real_features(split, rows, src["feature_policy"])
    else:
        require(digest(root / "design.json") == selection["design_sha256"] and design["model"] == model
                and (mode,design["steps"]) == (("custom",4) if model == "schnell" else ("official",50))
                and design["source_sha256"]["scripts/fid_research/search_flux_gains.py"] == digest(ROOT / "scripts/fid_research/search_flux_gains.py"),
                "FLUX model or generator changed")
        for stage, rows, path in (("search",search,search_path),("confirm",holdout,confirm_path)):
            meta = design[stage]
            require([meta["count"],meta["selected_rows_sha256"],meta["sha256"]] == [len(rows),row_hash(rows),digest(path)],
                    "FLUX manifest changed")
        steps, method = design["steps"], ("custom SVD32" if model == "schnell" else "official Nunchaku NVFP4")
        base, chosen = confirm["controls"][mode], confirm["chosen"]
        recorded = selection["realized_search_scores"]
        require(all(s["control"] == mode for s in [*recorded,base,chosen]), "Search and comparison require same checkpoint")
        reported_delta = confirm["delta_chosen_minus_control"][mode]
        def reference(split, rows):
            return dev.reference(root, design, split, rows)
    require(confirm["selection_sha256"] == digest(root / "selection.json") and base["gains"] == list(BASE)
            and chosen["gains"] == selection["chosen"], "Confirmation is disconnected from selection")
    decisions = rounds(model, root, design, selection, recorded)
    real, sha = reference("search",search)
    best = recorded[0]
    trace = []
    elapsed = []
    for i, score in enumerate(recorded, 1):
        _, terms, seconds, proof = measured(model, root, design, "search", search, score, real, sha)
        if score["fid"] < best["fid"]:
            best = score
        elapsed.append(seconds)
        trace.append(dict(query=i, gains=score["gains"], measured_fid=score["fid"], recomputed_fid=terms["fid"],
            best_gains=best["gains"], best_fid=best["fid"], best_delta_vs_baseline=best["fid"]-recorded[0]["fid"],
            images=len(search), cumulative_images=i*len(search), cumulative_images_beyond_baseline=(i-1)*len(search),
            generator_seconds=seconds, cumulative_generator_seconds=math.fsum(elapsed),
            cumulative_generator_seconds_beyond_baseline=math.fsum(elapsed[1:]), source=proof))
    require(best["gains"] == chosen["gains"], "Final physical winner does not minimize measured FID")
    ref, refsha = reference("confirm",holdout)
    banks, proofs, checked = [], [], {}
    for s in (chosen,base):
        key = tuple(s["gains"])
        if key not in checked:
            checked[key] = measured(model, root, design, "confirm", holdout, s, ref, refsha)
        else:
            require(chosen == base, "Alias must use identical confirmation receipt")
        x, _, _, receipt = checked[key]
        banks.append(x)
        proofs.append(receipt)
    delta = chosen["fid"] - base["fid"]
    require(abs(delta-reported_delta) < 1e-7,"Independent confirmation delta differs")
    if chosen["gains"] == base["gains"]:
        pair = dict(identical_physical_arm=True)
    else:
        pair_file = root / ("confirm/sensitivity.json" if is_sana else "custom/confirm/paired_delta.json")
        pair = paired(root,pair_file,holdout,delta,banks,ref,proofs)
    return dict(name=name, steps=steps, checkpoint=method, resolution=1024, search_generated_n=len(search),
        search_real_n=len(real), design_sha256=digest(root / "design.json"), selection_sha256=digest(root / "selection.json"),
        trace=trace, accepted_rounds=decisions, baseline_images=len(search), baseline_generator_seconds=elapsed[0],
        total_images=len(trace)*len(search), total_generator_seconds=math.fsum(elapsed),
        additional_images=(len(trace)-1)*len(search), additional_generator_seconds=math.fsum(elapsed[1:]),
        chosen_gains=chosen["gains"], confirmation=dict(n=len(holdout), real_n=len(ref), sha256=digest(root / "confirmation.json"),
            control_fid=base["fid"], chosen_fid=chosen["fid"], delta_chosen_minus_unit=delta, paired=pair,
            distinct_arms=len(checked), sources=proofs))


if __name__ == "__main__":
    result = dict(models={k:run_model(k) for k in MODELS}, new_images_in_analysis=0,
        accounting="Recorded synchronized generator calls represented by complete banks, baseline included once. Excludes loading, PNG output, feature extraction, FID scoring, confirmation and deployment benchmarks. Cached work and round-incumbent reuse need not cost extra wall time.",
        source_sha256=digest(Path(__file__)))
    for m, d in result["models"].items():
        print(m,d["total_images"],d["total_generator_seconds"],d["trace"][-1]["best_delta_vs_baseline"],d["confirmation"]["delta_chosen_minus_unit"],flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_write_text(OUT/"trace.json", json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
