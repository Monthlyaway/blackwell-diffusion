"""Generate or time the isolated PixArt/SANA text K/V scope control.

Use only after the frozen campaign, with new research manifests/output paths.
Both scopes load exactly the source run's saved native states. This entry point
records its own code and scope; the frozen generator is unchanged.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

import torch

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive, snapshot
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.research.scope_control import install_scope
from blackwell_quant.runtime import ROOT, embedding_provenance, generate_one, load_pipeline
from run_experiments import sha256_file, state_fingerprint
from single_image_io import SingleImageTimings, atomic_save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scope", choices=["all", "text_kv_bf16"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    exclusive()
    source_path = args.source_run / "config.json"
    source = json.loads(source_path.read_text())
    if (source["model"] not in {"pixart", "sana"} or source["execution_kind"] != "native"
            or source.get("native_checkpoint") or not source.get("state_dir")
            or source.get("generation_batch_size", 1) != 1):
        raise ValueError("Use a single-image custom native PixArt/SANA source run")
    if source.get("execution_system") != "diffusers_with_linear_wrappers":
        raise ValueError("Source must use the original complete-state installer")
    for name, digest in source["runtime_sha256"].items():
        if sha256_file(ROOT / "src/blackwell_quant" / name) != digest:
            raise ValueError(f"Source runtime changed: {name}")
    if state_fingerprint(source["state_dir"]) != source["state_fingerprint"]:
        raise ValueError("Source quantization state changed")
    if embedding_provenance(source["model"]) != source["encoder_provenance"]:
        raise ValueError("Source encoder provenance changed")
    if (source["torch"] != str(torch.__version__)
            or source["diffusers"] != importlib.metadata.version("diffusers")):
        raise ValueError("Source inference packages changed")
    rows = load_manifest(args.manifest)
    if not rows:
        raise ValueError("Empty manifest")
    output = args.output.resolve()
    if output == args.source_run.resolve() or "test5000" in output.parts:
        raise ValueError("Use a fresh research output directory")
    config = {key: source[key] for key in (
        "model", "resolution", "denoising_steps", "encoder_provenance", "state_dir",
        "state_fingerprint", "torch", "diffusers", "runtime_sha256")}
    config["runtime_sha256"] = dict(config["runtime_sha256"])
    config["runtime_sha256"]["research/scope_control.py"] = sha256_file(
        ROOT / "src/blackwell_quant/research/scope_control.py")
    config.update(
        execution_kind="native", execution_system="diffusers_with_scoped_linear_wrappers",
        backend="native", protection_scope=args.scope, generation_batch_size=1,
        source_run=str(args.source_run.resolve()), source_config_sha256=sha256_file(source_path),
        generator_sha256=sha256_file(Path(__file__)), sample_count=len(rows),
        manifest=str(args.manifest.resolve()), manifest_sha256=sha256_file(args.manifest),
        benchmark_scope="research_scope_control", benchmark_only=args.benchmark,
        timing_scope="single-image cached embedding load/transfer + denoising + VAE + PIL; excludes loading and PNG save")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing scope-control output has a different configuration")
    atomic_write_text(config_path, json.dumps(config, indent=2))
    atomic_write_text(output / "manifest.json", json.dumps(rows, indent=2, ensure_ascii=False))
    pipe = load_pipeline(source["model"])
    metadata = install_scope(pipe.transformer, source["state_dir"], source["model"], args.scope)
    atomic_write_text(output / "layer_metadata.json", json.dumps(metadata, indent=2))

    def generate(row):
        return generate_one(pipe, source["model"], row, source["resolution"], source["denoising_steps"])

    if args.benchmark:
        for index in range(3):
            generate(rows[index % len(rows)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = snapshot()
        samples = []
        for index in range(10):
            exclusive()
            row = rows[index % len(rows)]
            torch.cuda.synchronize()
            started = time.perf_counter()
            image = generate(row)
            torch.cuda.synchronize()
            samples.append({"filename": row["filename"], "seed": row["seed"],
                            "seconds": time.perf_counter() - started})
            del image
        result = dict(source_config=config, source_config_sha256=sha256_file(config_path),
                      warmup_calls=3, measured_calls=10, samples=samples,
                      median_seconds=statistics.median(s["seconds"] for s in samples),
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      before_nvidia_smi=before, after_nvidia_smi=snapshot())
        atomic_write_text(output / "benchmark.json", json.dumps(result, indent=2))
        print("BENCHMARK", args.scope, result["median_seconds"], flush=True)
        return
    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    timings = SingleImageTimings(output / "samples.jsonl")
    torch.cuda.reset_peak_memory_stats()
    generated = 0
    for index, row in enumerate(rows):
        destination = image_dir / (row["filename"] + ".png")
        if timings.complete(row, destination):
            continue
        torch.cuda.synchronize()
        started = time.perf_counter()
        image = generate(row)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        atomic_save_png(image, destination)
        timings.record(dict(filename=row["filename"], seed=row["seed"], seconds=seconds,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                            warmup=generated == 0, includes_capture_hooks=False))
        generated += 1
        print("GENERATED", source["model"], args.scope, index + 1, "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
