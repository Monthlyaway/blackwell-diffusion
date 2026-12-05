"""CPU-only learned-metric smoke on genuine MJHQ images; never a generator benchmark."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blackwell_quant.evaluation import ImageEvaluator, load_manifest


def main():
    import torch
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/eval_smoke/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/eval_smoke/metrics.json")
    parser.add_argument("--wait", action="store_true", help="Wait for the already-running asset downloader; never download")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.manifest.exists():
        available = [row for row in load_manifest(ROOT / "artifacts/data/search.json")
                     if Path(row["reference_image"]).exists()]
        if len(available) < 2:
            raise FileNotFoundError("Prepare at least two MJHQ search reference images before running the smoke")
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(available[:2], indent=2) + "\n")
    rows = load_manifest(args.manifest)
    if len(rows) != 2 or any(row["split"] != "search" for row in rows):
        raise ValueError("Smoke requires exactly two genuine search samples")
    assets = ROOT / "artifacts/eval_models"
    directory = args.manifest.parent / "images"
    directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        destination = directory / f"{row['filename']}.png"
        if not destination.exists():
            with Image.open(row["reference_image"]) as image:
                image.convert("RGB").save(destination)
    evaluator = ImageEvaluator(assets, device="cpu", batch_size=1)
    required = {"psnr": [], "clip_score": ["clip/model.safetensors", "clip/tokenizer.json", "clip/vocab.json", "clip/preprocessor_config.json"],
                "image_reward": ["image_reward/ImageReward.pt", "image_reward/med_config.json", "bert_tokenizer/vocab.txt", "bert_tokenizer/config.json"],
                "lpips": ["alexnet-owt-7be5be79.pth"], "fid": ["inception-2015-12-05.pt"]}
    output = {"purpose": "CPU metric smoke on genuine MJHQ images, not generated-model results",
              "manifest": str(args.manifest), "device": "cpu", "metrics": {}}
    for metric, filenames in required.items():
        last_notice = 0
        while missing := [name for name in filenames if not (assets / name).exists()]:
            if not args.wait:
                raise FileNotFoundError(f"Missing assets: {missing}")
            if time.monotonic() - last_notice > 60:
                print("WAITING", metric, missing, flush=True)
                last_notice = time.monotonic()
            time.sleep(5)
        started = time.monotonic()
        value = evaluator.evaluate(rows, directory, directory, metrics=[metric])["metrics"][metric]
        value["cpu_seconds"] = time.monotonic() - started
        if metric == "psnr":
            assert value["mean"] == "Infinity"
        else:
            assert math.isfinite(value["mean"])
        if metric == "lpips":
            assert abs(value["mean"]) < 1e-6, "Identical images must have zero LPIPS"
        if metric == "fid":
            assert abs(value["mean"]) < 1e-2, "Identical pixel distributions must have approximately zero FID"
        output["metrics"][metric] = value
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print("PASS", metric, value["mean"], f"{value['cpu_seconds']:.2f}s CPU", flush=True)
    print("ALL REAL METRIC SMOKES PASSED", flush=True)


if __name__ == "__main__":
    main()
