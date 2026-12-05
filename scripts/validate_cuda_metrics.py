"""Validate CUDA metrics on search images, including the cuDNN TF32 ablation.

The acceptance thresholds are unchanged from the original strict FP32 check.
Default CUDA is reported separately: a diagnostic failure there cannot silently
relax acceptance. No test images are read and no FID quality estimate is made.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
from campaign import ROOT


TOLERANCES = {"clip_score": 1e-3, "image_reward": 1e-4, "lpips": 1e-5, "psnr": 1e-9}
FEATURE_RELATIVE_TOLERANCE = 1e-4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backend_settings():
    return {
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }


def compare_metrics(candidate, baseline, rows):
    comparison = {}
    for name, tolerance in TOLERANCES.items():
        first = {item["id"]: float(item["value"]) for item in candidate["metrics"][name]["per_sample"]}
        second = {item["id"]: float(item["value"]) for item in baseline["metrics"][name]["per_sample"]}
        ids = [row.get("id", row["filename"]) for row in rows]
        a = np.asarray([first[identifier] for identifier in ids], dtype=np.float64)
        b = np.asarray([second[identifier] for identifier in ids], dtype=np.float64)
        delta = a - b
        max_abs = float(np.abs(delta).max())
        baseline_se = float(b.std(ddof=1) / np.sqrt(len(b)))
        comparison[name] = {
            "max_absolute_difference": max_abs,
            "mean_signed_difference": float(delta.mean()),
            "relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(b), 1e-30)),
            "baseline_mean": float(b.mean()),
            "baseline_standard_error": baseline_se,
            "max_abs_over_baseline_standard_error": max_abs / max(baseline_se, 1e-30),
            "absolute_tolerance": tolerance,
            "passed": bool(np.isfinite(delta).all() and max_abs <= tolerance),
        }
    return comparison


def compare_features(candidate, baseline):
    delta = candidate.astype(np.float64) - baseline.astype(np.float64)
    relative = float(np.linalg.norm(delta) / max(np.linalg.norm(baseline), 1e-30))
    return {"max_absolute_difference": float(np.abs(delta).max()), "relative_l2": relative,
            "relative_l2_tolerance": FEATURE_RELATIVE_TOLERANCE,
            "passed": bool(np.isfinite(delta).all() and relative <= FEATURE_RELATIVE_TOLERANCE)}


def main():
    torch.set_num_threads(4)
    run = ROOT / "results/pixart/search1024/svd_iter_r32"
    reference = run.parent / "bf16"
    output = ROOT / "results/cuda_metric_validation.json"
    data = json.loads((run / "metrics.json").read_text())
    rows = data["scoring_request"]["rows"][:8]
    paths = [run / "images" / (row["filename"] + ".png") for row in rows]
    start = time.perf_counter()
    report = {
        "schema_version": 2, "status": "running", "search_only": True, "test_set_scored": False,
        "count": len(rows), "inception_feature_count": 2,
        "started_utc": datetime.now(timezone.utc).isoformat(), "rows": rows,
        "tolerances": TOLERANCES, "feature_relative_tolerance": FEATURE_RELATIVE_TOLERANCE,
        "tolerance_policy": "Original absolute thresholds retained. Strict FP32 must pass; default CUDA is a separate diagnostic. Inception compares features, not an undersampled FID estimate.",
        "initial_backend_settings": backend_settings(),
        "provenance": {
            "script_sha256": sha256(__file__), "evaluation_source_sha256": sha256(ROOT / "src/blackwell_quant/evaluation.py"),
            "saved_metrics_path": str(run / "metrics.json"), "saved_metrics_sha256": sha256(run / "metrics.json"),
            "saved_scoring_request": data["scoring_request"], "packages": data["packages"],
            "evaluation_assets": data.get("evaluation_assets"), "torch_cuda": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(), "cpu_threads": torch.get_num_threads(),
            "generated_hashes": {p.name: sha256(p) for p in paths},
            "reference_hashes": {p.name: sha256(reference / "images" / p.name) for p in paths},
        }, "evaluations": {}, "comparisons": {}, "timings_seconds": {},
    }

    def save():
        report["seconds"] = time.perf_counter() - start
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(output)

    def evaluate(label, evaluator):
        print(f"START {label}", flush=True)
        tick = time.perf_counter()
        result = evaluator.evaluate(rows, run / "images", reference / "images", TOLERANCES)
        report["evaluations"][label] = result
        report["timings_seconds"][label] = time.perf_counter() - tick
        save()
        print(f"DONE {label}: {report['timings_seconds'][label]:.2f}s", flush=True)
        return result

    try:
        if data["device"] != "cpu":
            raise ValueError("Saved baseline must be CPU")
        source_hash = report["provenance"]["evaluation_source_sha256"]
        if source_hash != data["scoring_request"]["evaluation_source_sha256"]:
            raise ValueError("Evaluation implementation changed since saved CPU scoring")
        for source in data["scoring_request"]["sources"]:
            for row in rows:
                path = Path(source["run"]) / "images" / (row["filename"] + ".png")
                if sha256(path) != source["images"][row["filename"]]:
                    raise ValueError(f"Scored input changed: {path}")
        report["provenance"]["gpu"] = torch.cuda.get_device_name()
        save()
        cpu = ImageEvaluator(device="cpu")
        cpu_a = evaluate("cpu_first", cpu)
        cpu_b = evaluate("cpu_repeat", cpu)
        report["comparisons"]["cpu_vs_saved"] = compare_metrics(cpu_a, data, rows)
        report["comparisons"]["cpu_repeat"] = compare_metrics(cpu_b, cpu_a, rows)
        print("START cpu inception", flush=True)
        cpu_features = cpu.fid_features(paths[:2])
        cpu_features_repeat = cpu.fid_features(paths[:2])
        report["comparisons"]["inception_cpu_repeat"] = compare_features(cpu_features_repeat, cpu_features)
        del cpu
        gc.collect()
        save()

        cuda = ImageEvaluator(device="cuda")
        default_a = evaluate("cuda_default_first", cuda)
        default_b = evaluate("cuda_default_repeat", cuda)
        report["comparisons"]["cuda_default_vs_cpu"] = compare_metrics(default_a, cpu_a, rows)
        report["comparisons"]["cuda_default_repeat"] = compare_metrics(default_b, default_a, rows)
        default_features = cuda.fid_features(paths[:2])
        report["comparisons"]["inception_cuda_default_vs_cpu"] = compare_features(default_features, cpu_features)
        save()

        # cuDNN defaults to TF32 convolutions even though CUDA matmul defaults to
        # full FP32. Isolate this cause instead of increasing LPIPS tolerance.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        report["validated_backend_settings"] = backend_settings()
        strict_a = evaluate("cuda_fp32_first", cuda)
        strict_b = evaluate("cuda_fp32_repeat", cuda)
        report["comparisons"]["cuda_fp32_vs_cpu"] = compare_metrics(strict_a, cpu_a, rows)
        report["comparisons"]["cuda_fp32_vs_saved"] = compare_metrics(strict_a, data, rows)
        report["comparisons"]["cuda_fp32_repeat"] = compare_metrics(strict_b, strict_a, rows)
        strict_features = cuda.fid_features(paths[:2])
        strict_features_repeat = cuda.fid_features(paths[:2])
        report["comparisons"]["inception_cuda_fp32_vs_cpu"] = compare_features(strict_features, cpu_features)
        report["comparisons"]["inception_cuda_fp32_repeat"] = compare_features(strict_features_repeat, strict_features)
        del cuda
        gc.collect()
        torch.cuda.empty_cache()

        metric_checks = ["cpu_vs_saved", "cpu_repeat", "cuda_fp32_vs_cpu", "cuda_fp32_vs_saved", "cuda_fp32_repeat"]
        feature_checks = ["inception_cpu_repeat", "inception_cuda_fp32_vs_cpu", "inception_cuda_fp32_repeat"]
        failures = [f"{check}.{name}" for check in metric_checks for name, result in report["comparisons"][check].items() if not result["passed"]]
        failures += [check for check in feature_checks if not report["comparisons"][check]["passed"]]
        report["default_cuda_passed_original_tolerances"] = (all(x["passed"] for x in report["comparisons"]["cuda_default_vs_cpu"].values()) and report["comparisons"]["inception_cuda_default_vs_cpu"]["passed"])
        report["failures"] = failures
        report["status"] = "ok" if not failures else "failed"
        report["validated_mode"] = "CUDA FP32 with both matmul and cuDNN TF32 disabled"
        save()
        print(json.dumps({k: report[k] for k in ("status", "validated_mode", "default_cuda_passed_original_tolerances", "comparisons", "seconds")}, indent=2), flush=True)
        if failures:
            raise AssertionError(f"Metric validation failed: {failures}")
    except BaseException as error:
        report["status"] = "failed"
        report["exception"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        save()
        raise


if __name__ == "__main__":
    main()
