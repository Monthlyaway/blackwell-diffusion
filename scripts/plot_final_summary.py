"""Render a CPU-only, provenance-checked summary of completed frozen5000 runs.

Input is report_final.py's report.json. Every included model must contain all
of its frozen runs. This script neither scores images nor estimates uncertainty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
REPORT_SCOPE = "frozen official5000; no test-score configuration selection"
MODEL_ORDER = ("sana", "flux", "pixart")
MODEL_NAMES = {"sana": "SANA", "flux": "FLUX.1-schnell 12B", "pixart": "PixArt-Σ"}
METRICS = (("fid", "FID ↓"), ("image_reward", "ImageReward ↑"), ("clip_score", "CLIPScore ↑"))
METHOD_NAMES = {
    "bf16": "BF16",
    "svd_iter_r32": "SVD rank 32",
    "custom_svd_iter_r32": "Custom SVD rank 32",
    "i3_output_mse": "I3 · output error",
    "custom_i3_output_mse": "Custom I3 · output error",
    "naive": "Smoothed NVFP4 (logical r0)",
    "official_native_v2": "Official native v2",
    "i7_combined_ff": "I7 · FF combination",
    "svd_iter_r32+gptq": "SVD rank 32 + GPTQ",
    "i2_discrete_mixed": "I2 · discrete all layers",
}
STYLES = (
    ("#333333", "s"),
    ("#0072B2", "o"),
    ("#D55E00", "^"),
    ("#009E73", "D"),
    ("#CC79A7", "P"),
    ("#E69F00", "v"),
    ("#56B4E9", "X"),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def resolve_source(value: str) -> Path:
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def finite_number(value: object, name: str, *, positive: bool = False) -> None:
    require(type(value) in (int, float) and math.isfinite(value), f"Invalid finite number: {name}")
    if positive:
        require(value > 0, f"Expected positive value: {name}")


def load_validated_report(report_path: Path) -> tuple[dict, dict]:
    """Check complete models and bind every plotted value to its hashed source.

    report_final.py performs the full image/protocol audit. Here the frozen plan,
    metrics JSON, and separate benchmark are independently checked so stale or
    rounded table values cannot silently become research figures.
    """
    report_path = report_path.resolve()
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    require(isinstance(report, dict) and report.get("scope") == REPORT_SCOPE,
            "Require an actual frozen official5000 report from report_final.py")
    require(isinstance(report.get("plans"), list) and report["plans"], "Missing frozen plans")
    require(isinstance(report.get("records"), list) and report["records"], "Missing completed runs")
    plans, sources, seen_runs = {}, {}, set()
    for descriptor in report["plans"]:
        model = descriptor["model"]
        require(model in MODEL_ORDER and model not in plans, f"Unknown or duplicate model plan: {model}")
        path = resolve_source(descriptor["path"])
        digest = sha256(path)
        require(digest == descriptor["sha256"], f"Frozen plan changed: {path}")
        plan = read_json(path)
        require(plan["model"] == model and type(plan.get("count")) is int and plan["count"] == 5000,
                f"Invalid model or count in frozen plan: {model}")
        require(plan.get("test_scores_used_for_selection") is False, "Test-score selection is not allowed")
        require(plan.get("batch_size", 1) == 1, "Require single-image final configuration")
        require(isinstance(plan.get("runs"), list) and plan["runs"], f"Empty frozen model: {model}")
        stages = {resolve_source(stage["output"]): stage for stage in plan["runs"]}
        require(len(stages) == len(plan["runs"]), f"Duplicate frozen run: {model}")
        plans[model] = {"path": str(path), "sha256": digest, "stages": stages, "records": []}
        sources[str(path)] = digest

    labels = set()
    for record in report["records"]:
        model, label = record["model"], record["label"]
        require(model in plans, f"Run has no unique frozen model plan: {model}")
        require(isinstance(label, str) and label and (model, label) not in labels,
                f"Duplicate or empty model/method: {model}/{label}")
        labels.add((model, label))
        run = resolve_source(record["run"])
        require(run not in seen_runs, f"Duplicate run directory: {run}")
        seen_runs.add(run)
        require(run in plans[model]["stages"] and label == run.name, f"Unplanned run: {run}")
        stage = plans[model]["stages"][run]
        require(record["frozen_plan_sha256"] == plans[model]["sha256"], f"Wrong plan for {run}")
        require(record.get("scope") == "official5000" and type(record.get("quality_count")) is int
                and record["quality_count"] == 5000, f"Incomplete quality report: {run}")
        require(record.get("generation_batch_size") == 1, f"Batch throughput is not single-image latency: {run}")
        require(record["execution_kind"] in {"bf16", "native"}
                and record["execution_kind"] == stage["config"]["execution_kind"],
                f"Unsupported or mismatched execution kind: {run}")
        require(stage["config"]["model"] == model, f"Mismatched frozen model: {run}")
        require(isinstance(record.get("paired_by_baseline"), dict) and record["paired_by_baseline"],
                f"Missing final paired-comparison evidence: {run}")

        metrics_path = run / "metrics.json"
        metrics_digest = sha256(metrics_path)
        require(metrics_digest == record["metrics_sha256"], f"Scoring file changed: {run}")
        metrics = read_json(metrics_path)
        ids = [sample["id"] for sample in metrics["scoring_request"]["rows"]]
        require(len(ids) == len(set(ids)) == 5000, f"Incomplete or duplicate scored IDs: {run}")
        ids_digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
        require(record["sample_ids_sha256"] == ids_digest, f"Scored IDs changed: {run}")
        for metric, _ in METRICS:
            evidence = metrics["metrics"][metric]
            require(evidence.get("status") == "ok" and type(evidence.get("count")) is int
                    and evidence["count"] == 5000, f"Incomplete {metric}: {run}")
            finite_number(record[metric], f"{run}/{metric}")
            require(record[metric] == evidence["mean"], f"Plotted {metric} differs from exact scored value: {run}")
            if metric == "fid":
                require(record[metric] >= 0, f"Negative FID: {run}")
            else:
                per_sample = evidence["per_sample"]
                require(len(per_sample) == 5000 and {sample["id"] for sample in per_sample} == set(ids),
                        f"Incomplete {metric} per-image evidence: {run}")
        sources[str(metrics_path)] = metrics_digest

        benchmark_path = resolve_source(record["latency_benchmark"])
        benchmark_digest = sha256(benchmark_path)
        require(benchmark_digest == record["latency_benchmark_sha256"], f"Latency benchmark changed: {run}")
        benchmark = read_json(benchmark_path)
        matches = [item for item in benchmark["runs"]
                   if resolve_source(item["source_run"]) == resolve_source(stage["source_run"])]
        require(len(matches) == 1, f"Need one benchmark for frozen source run: {run}")
        match = matches[0]
        require(match["source_config_sha256"] == stage["source_config_sha256"],
                f"Benchmark is for another frozen source configuration: {run}")
        require(match["source_config"].get("generation_batch_size", 1) == 1,
                f"Benchmark used batch inference: {run}")
        latencies = [sample["seconds"] for sample in match["samples"]]
        require(len(latencies) == 10 and type(record["timed_samples"]) is int and record["timed_samples"] == 10,
                f"Require the dedicated 10-call latency benchmark: {run}")
        for value in latencies:
            finite_number(value, f"benchmark sample for {run}", positive=True)
        for name, value in (("latency_median_seconds", statistics.median(latencies)),
                            ("latency_min_seconds", min(latencies)),
                            ("latency_max_seconds", max(latencies))):
            finite_number(record[name], f"{run}/{name}", positive=True)
            require(record[name] == value, f"Plotted {name} differs from exact benchmark value: {run}")
        require(record["timing_scope"] == benchmark["timing_scope"], f"Benchmark timing scope changed: {run}")
        sources[str(benchmark_path)] = benchmark_digest
        plans[model]["records"].append(record)

    for model, data in plans.items():
        records = data["records"]
        require({resolve_source(record["run"]) for record in records} == set(data["stages"]),
                f"Model {model} is missing frozen configurations")
        require(sum(record["execution_kind"] == "bf16" for record in records) == 1,
                f"Require exactly one BF16 reference: {model}")
        require(len(records) <= len(STYLES), f"Too many methods for unique plotted styles: {model}")
        for field in ("sample_ids_sha256", "resolution", "steps", "gpu", "timing_scope"):
            require(len({record[field] for record in records}) == 1, f"Unmatched {field} within model: {model}")
        order = {path: index for index, path in enumerate(data["stages"])}
        records.sort(key=lambda record: order[resolve_source(record["run"])])
    provenance = {
        "scope": REPORT_SCOPE,
        "report": {"path": str(report_path), "sha256": hashlib.sha256(report_bytes).hexdigest()},
        "verified_sources": sources,
        "validation": "All frozen runs per included model; exact quality means and 10-call latency statistics; source SHA256 checks.",
        "image_audit": "Full image and protocol validation is performed by report_final.py before this report is written.",
        "original_records": report["records"],
    }
    return plans, provenance


def render_summary(plans: dict, output: Path) -> tuple[list[str], list[dict]]:
    """Draw exact point estimates; methods are labeled in a separate legend."""
    models = [model for model in MODEL_ORDER if model in plans]
    output.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(15.6, 1.55 + 3.55 * len(models)), layout="constrained")
    grid = figure.add_gridspec(len(models), 4, width_ratios=(1.65, 3, 3, 3))
    figure.suptitle("Frozen MJHQ5000 · quality and single-image latency", fontsize=16, fontweight="bold")
    points = []
    for row_index, model in enumerate(models):
        records = plans[model]["records"]
        legend_axis = figure.add_subplot(grid[row_index, 0])
        legend_axis.set_axis_off()
        legend_axis.set_title(MODEL_NAMES[model], fontsize=12, fontweight="bold", loc="left", pad=12)
        detail = records[0]
        gpu_name = detail["gpu"].removeprefix("NVIDIA GeForce ")
        legend_axis.text(0, 1, f"{detail['resolution']} px · {detail['steps']} steps\n5,000 images / method\n{gpu_name}",
                         transform=legend_axis.transAxes, va="top", fontsize=9, color="#444444")
        handles, names = [], []
        for record, (color, marker) in zip(records, STYLES):
            handles.append(Line2D([], [], color=color, marker=marker, linestyle="none", markersize=7))
            names.append(textwrap.fill(METHOD_NAMES.get(record["label"], record["label"]), width=23))
        legend_axis.legend(handles, names, loc="center left", bbox_to_anchor=(-.06, .43),
                           frameon=False, fontsize=9, handletextpad=.55, labelspacing=1.2, borderaxespad=0)
        minimum = min(record["latency_min_seconds"] for record in records)
        maximum = max(record["latency_max_seconds"] for record in records)
        margin = max((maximum - minimum) * .12, maximum * .02)
        xlimits = (max(0, minimum - margin), maximum + margin)
        for column, (metric, display_name) in enumerate(METRICS, 1):
            axis = figure.add_subplot(grid[row_index, column])
            for record, (color, marker) in zip(records, STYLES):
                x, y = record["latency_median_seconds"], record[metric]
                lower, upper = record["latency_min_seconds"], record["latency_max_seconds"]
                axis.hlines(y, lower, upper, color=color, alpha=.65, linewidth=1.4, zorder=2)
                artist = axis.scatter([x], [y], color=color, marker=marker, s=58,
                                      linewidths=.6, edgecolors="white", zorder=3)
                require(artist.get_offsets().tolist() == [[x, y]], "Plot altered an exact source coordinate")
                points.append({"model": model, "label": record["label"], "metric": metric,
                               "x": x, "y": y, "x_min": lower, "x_max": upper,
                               "color": color, "marker": marker})
            axis.set_xlim(*xlimits)
            axis.margins(y=.18)
            axis.set_title(display_name, fontsize=12)
            axis.set_xlabel("Median latency (s / image)", fontsize=10)
            axis.tick_params(labelsize=9)
            axis.ticklabel_format(axis="both", style="plain", useOffset=False)
            axis.grid(alpha=.17, linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
    footer = ("Timed pipeline uses cached text embeddings and includes denoising, VAE and image conversion; model loading and PNG saving are excluded.\n"
              "Horizontal ranges: observed min–max of 10 separate single-image calls (descriptive ranges, not confidence intervals).\n"
              "Quality points are estimates; no FID uncertainty is inferred. Scales vary by model. Small latency differences alone do not establish speedups.")
    figure.supxlabel(footer, fontsize=9, color="#444444")
    paths = []
    for extension in ("png", "pdf"):
        path = output / f"quality_latency_summary.{extension}"
        figure.savefig(path, dpi=200, facecolor="white")
        paths.append(str(path.resolve()))
    plt.close(figure)
    return paths, points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results/reports/final5000/report.json")
    parser.add_argument("--output", type=Path, help="Output directory; default is the report's directory")
    args = parser.parse_args()
    plans, provenance = load_validated_report(args.report)
    paths, points = render_summary(plans, args.output or args.report.parent)
    provenance.update({"renderer": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
                       "matplotlib_version": matplotlib.__version__,
                       "range_semantics": "Observed minimum/maximum across 10 single-image calls; not confidence intervals.",
                       "quality_uncertainty": "Not shown or estimated by this renderer.",
                       "plot_points": points,
                       "figures": [{"path": path, "sha256": sha256(Path(path))} for path in paths]})
    provenance_path = (args.output or args.report.parent) / "quality_latency_summary.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"figures": paths, "provenance": str(provenance_path.resolve()),
                      "completed_models": list(plans), "real_runs": len(provenance["original_records"])}, indent=2))


if __name__ == "__main__":
    main()
