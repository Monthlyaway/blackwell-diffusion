"""Encode, capture, or generate real pretrained model images with fixed manifests."""
from __future__ import annotations
import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path
import subprocess
import time

import torch
from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.runtime import (ROOT, encode_manifest, load_pipeline, generate_one,
                                     ActivationCapture, replace_layers, embedding_provenance)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_fingerprint(directory):
    if directory is None:
        return None
    directory = Path(directory).resolve()
    cache = ROOT / "artifacts/fingerprints" / (hashlib.sha256(str(directory).encode()).hexdigest()+".json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = json.loads(cache.read_text()) if cache.exists() else {}
        if not isinstance(previous, dict) or any(
            not isinstance(item, dict)
            or not isinstance(item.get('bytes'), int)
            or not isinstance(item.get('mtime_ns'), int)
            or not isinstance(item.get('sha256'), str)
            or len(item['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in item['sha256'])
            for item in previous.values()
        ):
            previous = {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        # This is only a hash acceleration cache. Scientific run provenance
        # remains strict below; a damaged cache is rebuilt from actual weights.
        previous = {}
    current = {}
    for path in sorted(directory.glob("*.pt")):
        stat = path.stat()
        item = previous.get(path.name, {})
        if item.get("bytes") != stat.st_size or item.get("mtime_ns") != stat.st_mtime_ns:
            item = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256_file(path)}
        current[path.name] = item
    if not current:
        raise ValueError(f"No calibrated layer artifacts in {directory}")
    atomic_write_text(cache, json.dumps(current, indent=2))
    return hashlib.sha256(json.dumps({name:v["sha256"] for name,v in current.items()},sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["encode", "capture", "generate"])
    p.add_argument("--model", choices=["pixart", "sana", "flux"], required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--spatial-tokens", type=int, default=8192)
    p.add_argument("--activation-dir", help="Explicit capture destination, e.g. independent heldout_activations")
    p.add_argument("--encoder-override", help="Explicit alternative T5 source for PixArt encoding; fingerprinted in outputs")
    p.add_argument("--state-dir")
    p.add_argument("--native-checkpoint", help="Official fused NVFP4 FLUX transformer")
    p.add_argument("--activation-groups", help="Prepared fused FLUX calibration groups, required for custom fused weights")
    p.add_argument("--backend", choices=["native", "reference"], default="native")
    p.add_argument("--output")
    a = p.parse_args()
    torch.set_num_threads(8)
    if a.batch_size < 1 or (a.batch_size != 1 and a.action != "generate"):
        p.error("Positive --batch-size >1 applies only to generation")
    if a.native_checkpoint and (a.model != "flux" or a.backend != "native" or a.action != "generate"):
        p.error("--native-checkpoint requires FLUX native generation")
    if a.native_checkpoint and a.state_dir and not a.activation_groups:
        p.error("Custom fused FLUX weights require --activation-groups")
    if a.encoder_override and (a.action != "encode" or a.model != "pixart"):
        p.error("--encoder-override applies only to PixArt encoding")
    rows = load_manifest(a.manifest)[a.offset:]
    if a.limit:
        rows = rows[:a.limit]
    if not rows:
        raise ValueError("No selected prompts")
    if a.action == "encode":
        encode_manifest(a.model, rows, encoder_override=a.encoder_override)
        return
    steps = a.steps or (4 if a.model == "flux" else 20)
    output = Path(a.output) if a.output else ROOT / "results" / a.model / f"{a.action}_{a.resolution}"
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    config = dict(vars(a), denoising_steps=steps, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                  execution_kind=("native" if a.native_checkpoint else "bf16" if not a.state_dir else a.backend),
                  execution_system="nunchaku_fused_flux" if a.native_checkpoint else "diffusers_with_linear_wrappers",
                  native_checkpoint_sha256=sha256_file(Path(a.native_checkpoint)) if a.native_checkpoint else None,
                  sample_count=len(rows), benchmark_scope="exploratory" if len(rows) < 5000 else "test5000",
                  state_fingerprint=state_fingerprint(a.state_dir),
                  encoder_provenance=embedding_provenance(a.model),
                  runtime_sha256={name:sha256_file(ROOT/"src/blackwell_quant"/name) for name in ("runtime.py","quantizer.py","native.py","flux_fused.py","artifacts.py")},
                  diffusers=importlib.metadata.version("diffusers"),
                  timing_scope="cached embedding disk load and CUDA transfer + denoising + VAE + PIL; excludes text encoding, model loading, PNG save")
    config_path = output / "config.json"
    if a.batch_size > 1:
        config["generation_batch_size"] = a.batch_size
        config["runtime_sha256"]["batching.py"] = sha256_file(ROOT/"src/blackwell_quant/batching.py")
        config["timing_scope"] = "Whole batch: cached embedding load/transfer + denoising + VAE + PIL; excludes encoding/loading/PNG save; seconds is batch latency, amortized_seconds is per-image throughput time"
    registry = {}
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous.get("generation_batch_size", 1) != a.batch_size:
            raise ValueError("Batch size changed; choose a new output directory")
        immutable = ("model","resolution","denoising_steps","execution_kind","state_fingerprint","runtime_sha256","torch","diffusers","native_checkpoint_sha256","execution_system","encoder_provenance")
        if any(previous.get(key) != config.get(key) for key in immutable):
            raise ValueError("Existing output uses a different model, quantizer, or generation protocol; choose a new output directory")
        old_rows = {row["filename"]:row for row in load_manifest(output/"manifest.json")}
        registry.update(old_rows)
        for row in rows:
            if row["filename"] in old_rows and old_rows[row["filename"]] != row:
                raise ValueError("Prompt or seed changed for an existing generated image")
            if (image_dir / (row["filename"] + ".png")).exists() and row["filename"] not in old_rows:
                raise ValueError("Existing image has no saved prompt/seed provenance")
    elif any(image_dir.glob("*.png")):
        raise ValueError("Existing images have no saved generation protocol")
    registry.update({row["filename"]: row for row in rows})
    config["sample_count"] = len(registry)
    config["requested_sample_count"] = len(rows)
    # Publish the manifest first: a fresh run interrupted before config
    # publication has no images and can safely retry. Existing provenance is
    # validated above before either file is changed.
    atomic_write_text(output / "manifest.json", json.dumps(list(registry.values()), indent=2, ensure_ascii=False))
    atomic_write_text(output / "config.json", json.dumps(config, indent=2))
    pipe = load_pipeline(a.model, native_checkpoint=a.native_checkpoint)
    if a.state_dir:
        if a.native_checkpoint:
            from blackwell_quant.flux_fused import install_flux_groups
            changed = install_flux_groups(pipe.transformer,a.state_dir,a.activation_groups)
        else:
            changed = replace_layers(pipe.transformer, a.state_dir, a.backend)
        atomic_write_text(output / "layer_metadata.json", json.dumps(changed, indent=2))
    capture = None
    if a.action == "capture":
        capture = ActivationCapture(pipe.transformer, Path(a.activation_dir) if a.activation_dir else ROOT / "artifacts/calibration" / a.model / "activations",
                                    steps, len(rows), a.tokens, a.spatial_tokens)
    timing = []
    generated_count = 0
    torch.cuda.reset_peak_memory_stats()
    if a.batch_size > 1:
        from blackwell_quant.batching import generate_batch
        generated_batches = 0
        timing_path = output / "samples.jsonl"
        saved_timings = [json.loads(line) for line in timing_path.read_text().splitlines() if line.strip()] if timing_path.exists() else []
        timing_registry = {entry["filename"]: entry for entry in saved_timings}
        if len(timing_registry) != len(saved_timings):
            raise ValueError("Duplicate existing batch timing records")
        for first in range(0, len(rows), a.batch_size):
            batch = rows[first:first+a.batch_size]
            destinations = [image_dir/(row["filename"]+".png") for row in batch]
            recorded = all(row["filename"] in timing_registry and
                timing_registry[row["filename"]].get("seed") == row["seed"] and
                timing_registry[row["filename"]].get("batch_first_filename") == batch[0]["filename"] and
                timing_registry[row["filename"]].get("batch_count") == len(batch) for row in batch)
            if all(path.exists() for path in destinations) and recorded:
                print("SKIP batch", first, flush=True)
                continue
            torch.cuda.synchronize()
            started = time.perf_counter()
            images = generate_batch(pipe, a.model, batch, a.resolution, steps)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-started
            for row, image, destination in zip(batch, images, destinations):
                image.save(destination)
                result = {"filename":row["filename"], "seed":row["seed"], "seconds":seconds,
                    "amortized_seconds":seconds/len(batch), "batch_count":len(batch),
                    "batch_first_filename":batch[0]["filename"],
                    "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                    "warmup":generated_batches==0, "includes_capture_hooks":False}
                timing_registry[row["filename"]] = result
            # A partial image batch is regenerated as a unit on resume. Replacing
            # its timing entries atomically avoids duplicates after interruption.
            temporary_timing = timing_path.with_suffix(".jsonl.tmp")
            temporary_timing.write_text("".join(json.dumps(entry)+"\n" for entry in timing_registry.values()))
            temporary_timing.replace(timing_path)
            generated_batches += 1
            print("GENERATED batch",a.model,first+len(batch),"/",len(rows),f"{seconds:.3f}s",flush=True)
        (output/"nvidia-smi.txt").write_text(subprocess.run(["nvidia-smi"],capture_output=True,text=True).stdout)
        return
    from single_image_io import SingleImageTimings, atomic_save_png
    single_timings = SingleImageTimings(output / "samples.jsonl")
    for i, row in enumerate(rows):
        destination = image_dir / (row["filename"]+".png")
        if capture is None and single_timings.complete(row, destination):
            print("SKIP", row["filename"], flush=True)
            continue
        torch.cuda.synchronize()
        started = time.perf_counter()
        image = generate_one(pipe, a.model, row, a.resolution, steps)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-started
        atomic_save_png(image, destination)
        result = {"filename": row["filename"], "seed": row["seed"], "seconds": seconds,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "warmup": generated_count == 0,
                  "includes_capture_hooks": capture is not None}
        single_timings.record(result)
        timing.append(result)
        generated_count += 1
        print("GENERATED", a.model, i+1, "/", len(rows), row["filename"], f"{seconds:.3f}s", flush=True)
    if capture:
        summary = capture.finish(dict(config, prompts=rows))
        print("CAPTURED", len(summary), "layers", flush=True)
    snapshot = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    (output/"nvidia-smi.txt").write_text(snapshot)


if __name__ == "__main__":
    main()
