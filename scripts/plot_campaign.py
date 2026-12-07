"""Plot real quality/latency evidence; reference QDQ never enters a native frontier."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect(run: Path, quality: str, metrics_filename: str, latency_benchmark: Path | None = None) -> dict:
    config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / metrics_filename).read_text())
    metric = metrics["metrics"][quality]
    if metric.get("status") != "ok" or not isinstance(metric.get("mean"), (int, float)):
        raise ValueError(f"{run}: requested quality metric {quality} is unavailable")
    if not math.isfinite(metric["mean"]):
        raise ValueError(f"{run}: nonfinite quality metric")
    rows = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines() if line.strip()]
    measured = [row for row in rows if not row.get("warmup", True) and not row.get("includes_capture_hooks", True)]
    if not measured:
        raise ValueError(f"{run}: no measured samples remain after excluding warmup and capture")
    names = [row["filename"] for row in measured]
    if len(names) != len(set(names)):
        raise ValueError(f"{run}: duplicate timing records; disambiguate repeated runs before plotting")
    latencies = [float(row["seconds"]) for row in measured]
    if any(not math.isfinite(value) or value <= 0 for value in latencies):
        raise ValueError(f"{run}: invalid timing")
    batch_size = config.get("generation_batch_size", 1)
    throughput = None
    if batch_size > 1:
        batches = {row["batch_first_filename"]: row for row in measured}
        throughput = statistics.median(float(row["amortized_seconds"]) for row in batches.values())
        if latency_benchmark is None:
            raise ValueError("Batch generation requires a separate single-image latency benchmark for this plot")
    timing_scope = config.get("timing_scope", "pipeline call with CUDA synchronization; warmup/capture excluded")
    peak_memory = max(row["peak_allocated_bytes"] for row in rows) / 1024**3
    if latency_benchmark is not None:
        from batching_evidence import identity, sha
        benchmark = json.loads(Path(latency_benchmark).read_text())
        matches = [item for item in benchmark["runs"] if identity(item["source_config"]) == identity(config)]
        if len(matches) != 1:
            raise ValueError("Require one single-image benchmark matching this model/state/runtime")
        match = matches[0]
        if (match["source_config"].get("generation_batch_size", 1) != 1
                or sha(Path(match["source_run"])/"config.json") != match["source_config_sha256"]):
            raise ValueError("Single-image benchmark source changed")
        latencies = [sample["seconds"] for sample in match["samples"]]
        if len(latencies) < 3 or any(not math.isfinite(v) or v <= 0 for v in latencies):
            raise ValueError("Invalid dedicated timing measurements")
        timing_scope = benchmark["timing_scope"]
        peak_memory = match["peak_allocated_gib"]
    ids = metrics.get("manifest", {}).get("evaluated_ids")
    if ids is None:
        ids = [sample["id"] for sample in metric.get("per_sample", [])]
    if not ids:
        ids = [row["id"] for row in metrics.get("scoring_request", {}).get("rows", [])]
    if len(ids) != metric["count"] or len(ids) != len(set(ids)):
        raise ValueError("Quality sample IDs/count mismatch")
    if not ids:
        raise ValueError(f"{run}: missing evaluated sample IDs; cannot establish fair comparison")
    execution_kind = config.get("execution_kind")
    if execution_kind not in {"bf16", "native", "reference"}:
        raise ValueError(f"{run}: unknown execution kind {execution_kind}")
    scope = "official5000" if metric["count"] == 5000 else "exploratory"
    return {"run": str(run.resolve()), "label": run.name, "model": config["model"],
            "resolution": config["resolution"], "steps": config["denoising_steps"], "gpu": config["gpu"],
            "execution_kind": execution_kind, "quality_metric": quality, "quality": float(metric["mean"]),
            "quality_count": metric["count"], "scope": scope,
            "sample_ids_sha256": hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),
            "latency_median_seconds": statistics.median(latencies), "latency_mean_seconds": statistics.mean(latencies),
            "latency_min_seconds": min(latencies), "latency_max_seconds": max(latencies),
            "timed_samples": len(latencies),
            "peak_allocated_gib": peak_memory, "timing_scope": timing_scope,
            "generation_batch_size": batch_size, "generation_median_amortized_seconds": throughput,
            "latency_benchmark": str(latency_benchmark) if latency_benchmark is not None else None}


def plot_campaign(records: list[dict], output: Path, quality: str) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for record in records:
        key = tuple(record[name] for name in ["model", "resolution", "steps", "gpu", "sample_ids_sha256", "timing_scope"])
        groups.setdefault(key, []).append(record)
    paths = []
    higher_better = quality != "fid"
    display = {"fid": "FID (lower is better)", "image_reward": "ImageReward (higher is better)",
               "clip_score": "CLIPScore (higher is better)"}[quality]
    for number, (key, group) in enumerate(groups.items(), 1):
        model, resolution, steps, gpu, ids_hash, timing_scope = key
        native = [record for record in group if record["execution_kind"] in {"native", "bf16"}]
        qdq = [record for record in group if record["execution_kind"] == "reference"]
        title = f"{model} · {resolution}px · {steps} steps · n={group[0]['quality_count']}\n{gpu} · {group[0]['scope']}"
        prefix = f"{number:02d}_{model}_{resolution}_{quality}_{ids_hash[:8]}"
        if native:
            figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
            for record in native:
                color = "#b45309" if record["execution_kind"] == "bf16" else "#2563eb"
                marker = "s" if record["execution_kind"] == "bf16" else "o"
                axis.scatter(record["latency_median_seconds"], record["quality"], color=color, marker=marker, s=55)
                axis.annotate(record["label"], (record["latency_median_seconds"], record["quality"]),
                              xytext=(5, 5), textcoords="offset points", fontsize=8)
            ordered = sorted(native, key=lambda record: (record["latency_median_seconds"],
                                                         -record["quality"] if higher_better else record["quality"]))
            frontier, best = [], -math.inf if higher_better else math.inf
            for record in ordered:
                improved = record["quality"] > best if higher_better else record["quality"] < best
                if improved:
                    frontier.append(record)
                    best = record["quality"]
            if len(frontier) > 1:
                axis.plot([row["latency_median_seconds"] for row in frontier], [row["quality"] for row in frontier],
                          color="#64748b", linestyle="--", linewidth=1, label="Observed nondominated points")
                axis.legend(fontsize=8)
            axis.set(xlabel="Measured median pipeline latency (seconds)", ylabel=display, title=title)
            axis.grid(alpha=.2)
            for extension in ["png", "pdf"]:
                path = output / f"{prefix}_native.{extension}"
                figure.savefig(path, dpi=180)
                paths.append(str(path))
            plt.close(figure)
        if qdq:
            figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
            labels = [row["label"] for row in qdq]
            axis.barh(labels, [row["quality"] for row in qdq], color="#7c3aed")
            axis.set(xlabel=display, title=title + "\nQDQ numerical experiments (excluded from native latency frontier)")
            axis.grid(axis="x", alpha=.2)
            path = output / f"{prefix}_qdq_quality.png"
            figure.savefig(path, dpi=180)
            paths.append(str(path))
            plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--quality", choices=["fid", "image_reward", "clip_score"], default="image_reward")
    parser.add_argument("--metrics-filename", default="metrics.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency-benchmark", type=Path)
    args = parser.parse_args()
    records = [collect(run, args.quality, args.metrics_filename, args.latency_benchmark) for run in args.runs]
    paths = plot_campaign(records, args.output, args.quality)
    (args.output / "plot_data.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "plot_data.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"plots": paths, "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
