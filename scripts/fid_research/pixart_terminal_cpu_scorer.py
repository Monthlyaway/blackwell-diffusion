"""Resume frozen native PixArt captures using the CPU clean Inception input VJP."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from blackwell_quant.evaluation import ImageEvaluator
import pixart_terminal_gradient as pilot
from pixart_clean_vjp import clean_features_from_decoded

SOURCE = pilot.ROOT / "results/pixart/terminal_gradient_pilot"
OUTPUT = pilot.ROOT / "results/pixart/terminal_gradient_cpu_scorer"


def cpu_features_and_vjp(decoded_cpu, evaluator, weights, official=None):
    with torch.enable_grad(), torch.jit.optimized_execution(False):
        pixels = decoded_cpu.detach().requires_grad_()
        feat = clean_features_from_decoded(pixels, evaluator)
        comparison = {}
        if official is not None:
            diff = (feat.detach() - official).float()
            comparison = {"cpu_gpu_feature_max_abs": float(diff.abs().max()),
                          "cpu_gpu_feature_relative_l2": float(diff.norm() / official.norm().clamp_min(1e-12))}
            if (not torch.allclose(feat.detach(), official, rtol=3e-4, atol=5e-4)
                    or comparison["cpu_gpu_feature_relative_l2"] > 1e-4):
                raise ValueError(f"CPU Inception and official GPU forward disagree: {comparison}")
        vjp, = torch.autograd.grad(feat, pixels, grad_outputs=weights.to(feat))
    if not torch.isfinite(vjp).all() or not vjp.float().norm() > 0:
        raise ValueError("Degenerate CPU Inception VJP")
    return vjp, comparison


def as_cpu_vjp(decoded, gpu_evaluator, cpu_evaluator, results):
    class ExactGPUForward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, pixels):
            official = clean_features_from_decoded(pixels.detach(), gpu_evaluator)
            ctx.save_for_backward(pixels.detach().cpu(), official.detach().cpu())
            return official

        @staticmethod
        def backward(ctx, cotangent):
            pixels, target = ctx.saved_tensors
            vjp, agreement = cpu_features_and_vjp(pixels, cpu_evaluator, cotangent.cpu(), target)
            results.update(agreement)
            return vjp.to(cotangent.device)

    return ExactGPUForward.apply(decoded)


def prepare():
    design_path = SOURCE / "design.json"
    run = pilot.digest(design_path)
    design = json.loads(design_path.read_text())
    for file, checksum in design["scripts"].items():
        if pilot.digest(Path(pilot.__file__).with_name(file)) != checksum:
            raise ValueError(f"Registered pilot script changed: {file}")
    destination = OUTPUT / "capture"
    destination.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for row_id in design["train_ids"]:
        filename = row_id.removeprefix("mjhq:")
        src = SOURCE / "capture" / (filename + ".pt")
        sample = pilot.checked_checkpoint(src, {"run": run, "id": row_id})
        png = src.with_suffix(".png")
        if sample["png_sha256"] != pilot.digest(png):
            raise ValueError(f"Capture no longer matches official PIL image: {png}")
        for path in (src, png):
            checksums[path.name] = pilot.digest(path)
            dest = destination / path.name
            if not dest.exists():
                os.link(path, dest)
            elif pilot.digest(dest) != checksums[path.name]:
                raise ValueError(f"Sibling capture changed: {dest}")
    policy = {"parent_design_sha256": run, "repair_sha256": pilot.digest(Path(__file__)),
              "training_captures": checksums, "policy": "unchanged CUDA 2048D clean features for FID, CPU clean Inception VJP in unoptimized TorchScript; VAE, terminal scheduler and FF VJP on CUDA",
              "cpu_gpu_feature_gate": {"rtol": 3e-4, "atol": 5e-4, "relative_l2": 1e-4},
              "original_failure": "specialized TorchScript CUDA batch-norm backward reported tensor does not have a device on the second training row"}
    pilot.record(OUTPUT / "vjp_execution.json", policy, immutable=True)
    return design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Check every physical capture and repeat the CPU scorer backward on each actual native image")
    args = parser.parse_args()
    design = prepare()
    cpu_evaluator = ImageEvaluator(device="cpu", batch_size=1)
    cpu_evaluator._inception().eval().requires_grad_(False)
    if args.dry_run:
        torch.set_num_threads(3)
        norms = []
        for i, ident in enumerate(design["train_ids"]):
            path = OUTPUT / "capture" / (ident.removeprefix("mjhq:") + ".pt")
            c = pilot.load_tensors(path)
            f = torch.from_numpy(cpu_evaluator.fid_features([path.with_suffix(".png")]))
            w = torch.randn(f.shape, generator=torch.Generator(device="cpu").manual_seed(944 + i))
            grad, comparison = cpu_features_and_vjp(c["decoded"], cpu_evaluator, w, f)
            norms.append(float(grad.float().norm()))
            print("CPU", ident, norms[-1], comparison, flush=True)
        print("All ten captures passed", min(norms), max(norms), flush=True)
        return
    original = pilot.row_gradient

    def repaired(*args, **kwargs):
        info = {}

        def features(pixels, evaluator):
            return as_cpu_vjp(pixels, evaluator, cpu_evaluator, info)

        with patch.object(pilot, "clean_features_from_decoded", features):
            gradient, audit = original(*args, **kwargs)
        audit.update(info)
        return gradient, audit

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", [str(Path(__file__)), "--output", str(OUTPUT)]))
        stack.enter_context(patch.object(pilot, "row_gradient", repaired))
        pilot.main()


if __name__ == "__main__":
    main()
