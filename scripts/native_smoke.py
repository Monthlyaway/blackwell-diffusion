#!/usr/bin/env python3
"""Run the real Nunchaku NVFP4 backend, with explicit benchmark provenance.

Transformer mode executes the entire FLUX transformer. Synthetic inputs test
execution and latency, not generative quality. Pipeline mode generates images.
No fake-quantization or dequantize-then-BF16 fallback is implemented here.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import time
from datetime import datetime, timezone


DEFAULT_REPO = "nunchaku-ai/nunchaku-flux.1-schnell"
DEFAULT_FILE = "svdq-fp4_r32-flux.1-schnell.safetensors"
DEFAULT_REVISION = "b18e8e6333da55835f6ce16c04b13c543c0954b1"


def checkpoint_header(path: Path) -> dict:
    """Read safetensors metadata without importing torch or allocating VRAM."""
    with path.open("rb") as handle:
        size_bytes = handle.read(8)
        if len(size_bytes) != 8:
            raise ValueError("Truncated safetensors header")
        header_size = struct.unpack("<Q", size_bytes)[0]
        if header_size > 100_000_000:
            raise ValueError("Unexpectedly large safetensors header")
        header = json.loads(handle.read(header_size))
    metadata = header.pop("__metadata__", {})
    quant = json.loads(metadata.get("quantization_config", "{}"))
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "tensor_count": len(header),
        "quantization_config": quant,
        "config": json.loads(metadata.get("config", "{}")),
        "dtype_counts": {dtype: sum(t["dtype"] == dtype for t in header.values())
                         for dtype in sorted({t["dtype"] for t in header.values()})},
    }


def smi_snapshot() -> dict:
    result = {}
    for name, query in {
        "gpu": "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu,power.draw",
        "processes": "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
    }.items():
        try:
            result[name] = subprocess.check_output(
                ["nvidia-smi", query, "--format=csv,noheader"], text=True, timeout=10
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            result[name] = f"unavailable: {exc}"
    return result


def version_of(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def summary(values: list[float]) -> dict:
    return {"median": statistics.median(values), "mean": statistics.mean(values),
            "min": min(values), "max": max(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0}


def resolve_checkpoint(args) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=args.repo, filename=args.filename,
                               revision=args.revision, local_files_only=args.local_files_only))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["inspect", "transformer", "pipeline"], default="transformer")
    parser.add_argument("--checkpoint", help="Local Nunchaku single-file safetensors checkpoint")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--filename", default=DEFAULT_FILE)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--base-model", default="black-forest-labs/FLUX.1-schnell")
    parser.add_argument("--base-revision", default="main")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--text-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A red ceramic teapot on a wooden table, soft daylight, fine detail")
    parser.add_argument("--inputs", type=Path, help="CPU tensor dict captured from a real Flux forward; transformer mode")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="Run one additional untimed CUDA profiler pass")
    parser.add_argument("--output-dir", type=Path, default=Path("results/native_smoke"))
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if min(args.height, args.width, args.batch_size, args.text_tokens, args.steps) < 1:
        parser.error("shape dimensions and steps must be positive")
    if args.height % 16 or args.width % 16:
        parser.error("FLUX packed latent dimensions require height/width divisible by 16")
    if args.inputs and args.mode != "transformer":
        parser.error("--inputs applies only to transformer mode")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "initializing",
        "execution_kind": "native_nvfp4",
        "mode": args.mode,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "versions": {name: version_of(name) for name in ["torch", "diffusers", "nunchaku", "transformers"]},
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi_before": smi_snapshot(),
    }
    report_path = args.output_dir / "report.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    save()
    try:
        path = resolve_checkpoint(args)
        report["checkpoint"] = checkpoint_header(path)
        if args.mode == "inspect":
            report["status"] = "inspected_only_no_cuda_execution"
            save()
            print(json.dumps(report["checkpoint"], indent=2))
            return

        import torch
        torch.set_num_threads(8)
        import nunchaku._C
        from nunchaku import NunchakuFluxTransformer2DModelV2
        from nunchaku.models.linear import SVDQW4A4Linear

        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required; no simulated or CPU fallback is permitted")
        torch.cuda.set_device(device)
        capability = torch.cuda.get_device_capability(device)
        if capability not in [(12, 0), (12, 1)]:
            raise RuntimeError(f"This smoke script requires SM120/SM121, got {capability}")
        cuda_version = tuple(int(n) for n in torch.version.cuda.split(".")[:2])
        if cuda_version < (12, 8):
            raise RuntimeError("Install torch built with CUDA >= 12.8 for Blackwell NVFP4")
        weight_quant = report["checkpoint"]["quantization_config"].get("weight", {})
        if "fp4" not in weight_quant.get("dtype", "") or weight_quant.get("group_size") != 16:
            raise RuntimeError("Checkpoint metadata does not identify group-16 FP4 weights")
        report["gpu"] = {"name": torch.cuda.get_device_name(device), "capability": capability,
                         "torch_cuda": torch.version.cuda, "extension": nunchaku._C.__file__}
        started = time.perf_counter()
        model = NunchakuFluxTransformer2DModelV2.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, device=str(device)
        ).eval()
        quant_layers = [(name, module) for name, module in model.named_modules()
                        if isinstance(module, SVDQW4A4Linear)]
        if not quant_layers or any(m.precision != "nvfp4" or m.qweight.dtype != torch.int8
                                   or m.wscales.dtype != torch.float8_e4m3fn for _, m in quant_layers):
            raise RuntimeError("Loaded model did not expose the expected packed NVFP4 native linear layers")
        report["native_linear_layers"] = len(quant_layers)
        report["transformer_load_wall_s"] = time.perf_counter() - started
        report["block_counts"] = {"double": len(model.transformer_blocks),
                                  "single": len(model.single_transformer_blocks)}
        if args.mode == "pipeline":
            from diffusers import FluxPipeline
            pipeline = FluxPipeline.from_pretrained(
                args.base_model, revision=args.base_revision, transformer=model,
                torch_dtype=torch.bfloat16, local_files_only=args.local_files_only
            ).to(device)
            pipeline.set_progress_bar_config(disable=True)

            def forward():
                return pipeline(
                    prompt=[args.prompt] * args.batch_size, height=args.height, width=args.width,
                    num_inference_steps=args.steps, guidance_scale=0.0,
                    max_sequence_length=args.text_tokens,
                    generator=torch.Generator(device="cpu").manual_seed(args.seed),
                ).images

            report["timing_scope"] = "text encoders + all denoising steps + VAE + PIL conversion; excludes loading and file save"
            report["input_kind"] = "prompt"
        else:
            if args.inputs:
                raw = torch.load(args.inputs, map_location="cpu", weights_only=True)
                if not isinstance(raw, dict):
                    raise TypeError("--inputs must contain a dict of Flux forward keyword arguments")
                inputs = {k: v.to(device=device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
                report["input_kind"] = "captured_flux_forward"
            else:
                generator = torch.Generator(device=device).manual_seed(args.seed)
                latent_h, latent_w = args.height // 16, args.width // 16
                img_ids = torch.zeros(latent_h, latent_w, 3, device=device, dtype=torch.bfloat16)
                img_ids[..., 1] = torch.arange(latent_h, device=device)[:, None]
                img_ids[..., 2] = torch.arange(latent_w, device=device)[None, :]

                def randn(*shape):
                    return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=generator)

                inputs = {
                    "hidden_states": randn(args.batch_size, latent_h * latent_w, model.config.in_channels),
                    "encoder_hidden_states": randn(args.batch_size, args.text_tokens, model.config.joint_attention_dim),
                    "pooled_projections": randn(args.batch_size, model.config.pooled_projection_dim),
                    "timestep": torch.full((args.batch_size,), 0.5, device=device, dtype=torch.bfloat16),
                    "img_ids": img_ids.reshape(-1, 3),
                    "txt_ids": torch.zeros(args.text_tokens, 3, device=device, dtype=torch.bfloat16),
                }
                report["input_kind"] = "synthetic; execution/latency only, not a quality evaluation"
            inputs["return_dict"] = False
            torch.save({key: value.cpu() if isinstance(value, torch.Tensor) else value for key,value in inputs.items()}, args.output_dir / "inputs.pt")
            report["input_shapes"] = {k: list(v.shape) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

            def forward():
                return model(**inputs)[0]

            report["timing_scope"] = "one full transformer forward; excludes encoders, scheduler, VAE and model loading"

        with torch.inference_mode():
            for _ in range(args.warmup):
                forward()
            torch.cuda.synchronize(device)
            report["allocated_before_measurement_bytes"] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            wall, cuda = [], []
            for index in range(args.repeats):
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                start_event.record()
                output = forward()
                end_event.record()
                torch.cuda.synchronize(device)
                wall.append((time.perf_counter() - start) * 1000)
                cuda.append(start_event.elapsed_time(end_event))
                print(f"iteration={index} wall_ms={wall[-1]:.3f} cuda_stream_elapsed_ms={cuda[-1]:.3f}", flush=True)
            report["wall_ms"] = {"samples": wall, **summary(wall)}
            report["cuda_stream_elapsed_ms"] = {"samples": cuda, **summary(cuda)}
            report["cuda_timing_note"] = "CUDA event span includes gaps between launches; it is not summed kernel duration"
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            if args.mode == "pipeline":
                for i, picture in enumerate(output):
                    picture.save(args.output_dir / f"image_{i:03d}.png")
            else:
                if not torch.isfinite(output).all().item():
                    raise RuntimeError("Transformer output contains NaN/Inf")
                report["output"] = {"shape": list(output.shape), "finite": True,
                                    "mean": output.float().mean().item(), "std": output.float().std().item()}
                torch.save(output.cpu(), args.output_dir / "output.pt")
            if args.profile:
                from torch.profiler import ProfilerActivity, profile
                trace = args.output_dir / "trace.json"
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    forward()
                    torch.cuda.synchronize(device)
                prof.export_chrome_trace(str(trace))
                events = json.loads(trace.read_text()).get("traceEvents", [])
                kernels = sorted({e.get("name", "") for e in events if e.get("cat") == "kernel"})
                report["profile"] = {"trace": str(trace.resolve()), "unique_cuda_kernel_count": len(kernels),
                                     "nvfp4_gemm_kernels": [k for k in kernels if "gemm_w4a4_fp4" in k]}
                if not report["profile"]["nvfp4_gemm_kernels"]:
                    raise RuntimeError("Profiler did not identify the expected native FP4 GEMM kernel")
        report["status"] = "passed_native_execution"
        report["nvidia_smi_after"] = smi_snapshot()
        save()
        print(f"Saved {report_path}")
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


if __name__ == "__main__":
    main()
