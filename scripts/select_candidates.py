"""I7: rank real candidate scores on search only, with explicit two-stage evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blackwell_quant.evaluation import load_manifest, paired_score_difference


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def search_lookup(manifest: Path) -> tuple[list[dict], dict[str, str]]:
    rows = load_manifest(manifest)
    if any(row.get("split") != "search" for row in rows):
        raise ValueError("I7 selection accepts only explicitly labeled search rows")
    # Also audit against the fixed held-out set, even if a caller mislabels rows.
    test_path = ROOT / "artifacts/data/test5000.json"
    if not test_path.exists():
        raise FileNotFoundError("Held-out manifest is required for leakage auditing")
    test = load_manifest(test_path)
    test_ids = {row["id"] for row in test}
    normalize = lambda text: " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    test_prompts = {normalize(row["prompt"]) for row in test}
    if any(row["id"] in test_ids or normalize(row["prompt"]) in test_prompts for row in rows):
        raise ValueError("Search manifest overlaps the held-out test")
    lookup = {row["id"]: row["id"] for row in rows}
    lookup.update({row["filename"]: row["id"] for row in rows})
    return rows, lookup


def scores_by_id(metric: dict, lookup: dict[str, str], name: str) -> dict[str, float]:
    if metric.get("status") != "ok":
        raise ValueError(f"Real {name} scores are required; status={metric.get('status')}")
    scores = {}
    for sample in metric["per_sample"]:
        sample_id = sample.get("id", sample.get("filename"))
        if sample_id not in lookup:
            raise ValueError(f"Non-search sample supplied to I7: {sample_id}")
        canonical = lookup[sample_id]
        if canonical in scores:
            raise ValueError(f"Duplicate metric sample: {canonical}")
        value = float(sample["value"])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {name} value for {canonical}")
        scores[canonical] = value
    if len(scores) < 2 or metric.get("count") != len(scores):
        raise ValueError(f"Invalid {name} count")
    expected_mean = sum(scores.values()) / len(scores)
    if name == "clip_score":
        expected_mean = max(0., expected_mean)
    if not math.isclose(float(metric["mean"]), expected_mean, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Reported {name} mean does not match per-sample scores")
    return scores


def read_candidate(run: Path, metrics_filename: str, lookup: dict[str, str], expected_rows: dict[str, dict]) -> dict:
    run = run.resolve()
    path = run / metrics_filename
    from report_search import verified
    data = verified(run, expected_rows, metrics_filename)
    reward = scores_by_id(data["metrics"]["image_reward"], lookup, "image_reward")
    clip = scores_by_id(data["metrics"]["clip_score"], lookup, "clip_score")
    if set(reward) != set(clip):
        raise ValueError(f"ImageReward and CLIP samples differ in {run}")
    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    config["generation_batch_size"] = config.get("generation_batch_size", 1)
    if config.get("valid_for_quality_comparison") is False:
        raise ValueError(f"Invalid generation baseline cannot enter selection: {run}")
    if config.get("benchmark_scope") == "test5000":
        raise ValueError(f"Held-out run cannot be selected: {run}")
    if any(config.get(key) is None for key in ("model", "resolution", "denoising_steps")):
        raise ValueError(f"Missing generation protocol in {config_path}")
    generated_rows = load_manifest(run / "manifest.json")
    generated = {row["id"]: row for row in generated_rows}
    for sample_id in reward:
        if sample_id not in generated:
            raise ValueError(f"Scored sample missing from generation manifest: {sample_id}")
        if any(generated[sample_id].get(key) != expected_rows[sample_id].get(key)
               for key in ("seed", "prompt", "filename", "split")):
            raise ValueError(f"Generation prompt/seed differs from canonical search manifest: {sample_id}")
    return {"run": str(run), "config": config, "metrics_path": str(path), "metrics_sha256": digest(path),
            "image_reward": reward, "clip_score": clip,
            "mean_image_reward": sum(reward.values()) / len(reward),
            "mean_clip_score": max(0., sum(clip.values()) / len(clip))}


def rank_candidates(runs: list[Path], baseline: Path, manifest: Path, metrics_filename: str,
                    stage: str, top_k: int, screening: Path | None, seed: int,
                    bootstrap_samples: int) -> dict:
    rows, lookup = search_lookup(manifest)
    run_paths = list(dict.fromkeys(path.resolve() for path in runs))
    baseline = baseline.resolve()
    if baseline not in run_paths:
        run_paths.append(baseline)
    expected_rows = {row["id"]: row for row in rows}
    candidates = [read_candidate(path, metrics_filename, lookup, expected_rows) for path in run_paths]
    reference = next(item for item in candidates if item["run"] == str(baseline))
    ids = sorted(reference["image_reward"])
    if any(sorted(item["image_reward"]) != ids for item in candidates):
        raise ValueError("All candidates must use exactly the same search prompt/seed IDs")
    # Config changes are legitimate; the image sampling protocol must remain identical.
    protocol_keys = ("model", "resolution", "denoising_steps", "encoder_provenance", "torch", "diffusers", "runtime_sha256", "generation_batch_size")
    for item in candidates:
        if any(item["config"].get(key) != reference["config"].get(key) for key in protocol_keys):
            raise ValueError("Candidate model/resolution/denoising steps differ from baseline")
    evidence = None
    if stage == "confirm":
        if screening is None:
            raise ValueError("Confirmation requires --screening from the first search stage")
        evidence = json.loads(screening.read_text())
        if evidence["stage"] != "screen" or evidence["search_manifest_sha256"] != digest(manifest):
            raise ValueError("Screening must use the exact same search manifest")
        allowed = set(evidence["survivors"]) | {str(baseline)}
        if not set(item["run"] for item in candidates) <= allowed:
            raise ValueError("Confirmation contains candidates that did not survive screening")
        if not set(evidence["evaluated_ids"]) < set(ids):
            raise ValueError("Confirmation must strictly expand the screening prompt subset")
        screened = {item["run"]: item for item in evidence["ranking"]}
        for item in candidates:
            if item["run"] not in screened:
                raise ValueError("Confirmation baseline must also be present during screening")
            previous = dict(screened[item["run"]]["config"])
            previous["generation_batch_size"] = previous.get("generation_batch_size", 1)
            if any(item["config"].get(key) != previous.get(key)
                   for key in (*protocol_keys, "state_dir", "state_fingerprint", "backend", "execution_kind",
                               "runtime_sha256", "torch", "diffusers", "native_checkpoint_sha256",
                               "execution_system", "activation_groups", "generation_batch_size")):
                raise ValueError("Generation or quantization configuration changed between screening and confirmation")
    ranked = sorted(candidates, key=lambda item: (-item["mean_image_reward"], -item["mean_clip_score"], item["run"]))
    ranking = []
    for position, item in enumerate(ranked, 1):
        ranking.append({key: value for key, value in item.items() if key not in {"image_reward", "clip_score"}})
        ranking[-1].update({"rank": position, "sample_count": len(ids),
                           "paired_vs_svd": paired_score_difference(
                               [item["image_reward"][key] for key in ids],
                               [reference["image_reward"][key] for key in ids],
                               seed=seed, bootstrap_samples=bootstrap_samples)})
    chosen = ranking[0]
    return {"schema_version": 1, "stage": stage, "selection_split": "search",
            "search_manifest": str(manifest.resolve()), "search_manifest_sha256": digest(manifest),
            "search_total_count": len(rows), "sample_count": len(ids), "evaluated_ids": ids,
            "ranking_rule": "Descending mean ImageReward; exact ties use descending CLIPScore; remaining ties use run path",
            "baseline_run": str(baseline), "chosen_run": chosen["run"], "chosen_config": chosen["config"],
            "survivors": [item["run"] for item in ranking[:top_k]], "ranking": ranking,
            "screening_evidence": ({"path": str(screening.resolve()), "sha256": digest(screening),
                                    "sample_count": evidence["sample_count"], "survivors": evidence["survivors"],
                                    "ranking": evidence["ranking"]} if evidence else None),
            "interpretation": "Search-set selection, not an unbiased estimate of improvement; report frozen winner on test5000",
            "held_out_test_used_for_selection": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="SVD baseline run with matching search sample IDs")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/data/search.json")
    parser.add_argument("--metrics-filename", default="metrics.json")
    parser.add_argument("--stage", choices=["screen", "confirm"], required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--screening", type=Path)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.top_k < 1 or args.bootstrap_samples < 1:
        parser.error("top-k and bootstrap-samples must be positive")
    result = rank_candidates(args.runs, args.baseline, args.manifest, args.metrics_filename,
                             args.stage, args.top_k, args.screening, args.seed, args.bootstrap_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"stage": result["stage"], "chosen_run": result["chosen_run"],
                      "count": result["sample_count"], "survivors": result["survivors"]}, indent=2))


if __name__ == "__main__":
    main()
