"""Real image metrics with explicit manifests, local weights, and no silent fallback.

Example: PYTHONPATH=src python -m blackwell_quant.evaluation --manifest
artifacts/data/search.json --generated results/run/images --reference
results/bf16/images --metrics psnr lpips clip_score image_reward fid --output results/run/metrics.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import types
from typing import Iterable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "artifacts/eval_models"


def _import_legacy_clip() -> None:
    """Support OpenAI CLIP's obsolete pkg_resources.packaging import without changing packages."""
    try:
        import clip  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "pkg_resources":
            raise
        import packaging.version
        compatibility = types.ModuleType("pkg_resources")
        compatibility.packaging = packaging
        # Only the import-time packaging alias is needed by OpenAI CLIP. Restore
        # sys.modules immediately, so unrelated dependencies never see this shim.
        sys.modules["pkg_resources"] = compatibility
        try:
            import clip  # noqa: F401
        finally:
            if sys.modules.get("pkg_resources") is compatibility:
                del sys.modules["pkg_resources"]


def _import_image_reward():
    """Alias utilities moved by transformers; keep the exact upstream implementation."""
    _import_legacy_clip()
    from transformers import modeling_utils, pytorch_utils
    moved = ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer")
    added = []
    for name in moved:
        if not hasattr(modeling_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
            added.append(name)
    try:
        from ImageReward.ImageReward import ImageReward
        from ImageReward.models.BLIP import blip_pretrain
        return ImageReward, blip_pretrain
    finally:
        for name in added:
            delattr(modeling_utils, name)


def load_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text())
    if not rows or not isinstance(rows, list):
        raise ValueError("Manifest must contain a non-empty list")
    names = [row["filename"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Manifest contains duplicate filenames")
    for name in names:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Unsafe filename in manifest: {name}")
    return rows


def _image_path(folder: Path, row: dict) -> Path:
    matches = [folder / f"{row['filename']}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".webp")]
    present = [path for path in matches if path.is_file()]
    if len(present) != 1:
        raise FileNotFoundError(f"Expected exactly one generated image for {row['filename']} in {folder}; found {present}")
    return present[0]


def _rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _batches(items: list, size: int) -> Iterable[list]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _required(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation asset {path}; run scripts/prepare_data.py --download-models")
    return path


def _summary(values: list[float], rows: list[dict], protocol: str, allow_infinite: bool = False) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if np.isnan(array).any():
        raise ValueError("Metric produced NaN")
    if not allow_infinite and not np.isfinite(array).all():
        raise ValueError("Learned metric produced a nonfinite score")
    # Exact identical images legitimately have +inf PSNR. JSON represents it explicitly.
    def finite(value):
        return float(value) if math.isfinite(value) else ("Infinity" if value > 0 else "-Infinity")
    return {"status": "ok", "mean": finite(array.mean()), "count": len(values),
            "standard_error": (float(array.std(ddof=1) / math.sqrt(len(values)))
                               if len(values) > 1 and np.isfinite(array).all() else None),
            "protocol": protocol,
            "per_sample": [{"id": row.get("id", row["filename"]), "filename": row["filename"],
                            "value": finite(value)} for row, value in zip(rows, values, strict=True)]}


def psnr_scores(generated: list[Path], reference: list[Path]) -> list[float]:
    scores = []
    for gen, ref in zip(generated, reference, strict=True):
        first, second = _rgb(gen), _rgb(ref)
        if first.size != second.size:
            raise ValueError(f"Paired BF16 comparison requires equal image sizes: {gen}, {ref}")
        diff = (np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)) / 255
        mse = float(np.mean(diff * diff))
        scores.append(float("inf") if mse == 0 else -10 * math.log10(mse))
    return scores


class ImageEvaluator:
    """Reusable lazy-loaded metric models, including ImageReward for I7 search.

    CPU is the default. CUDA must be requested explicitly by the experiment runner.
    No model is downloaded automatically while evaluating.
    """

    def __init__(self, assets: str | Path = DEFAULT_ASSETS, device: str = "cpu", batch_size: int = 8):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.assets = Path(assets)
        self.device = device
        self.batch_size = batch_size
        self._models = {}

    def _lpips(self):
        if "lpips" not in self._models:
            import lpips
            import torch
            weights = _required(self.assets / "alexnet-owt-7be5be79.pth")
            # Instantiate without a download, then strictly install the genuine ImageNet trunk.
            model = lpips.LPIPS(net="alex", version="0.1", pnet_rand=True, verbose=False)
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            trunk = {key: checkpoint["features." + key.partition(".")[2]] for key in model.net.state_dict()}
            model.net.load_state_dict(trunk, strict=True)
            model.pnet_rand = False
            self._models["lpips"] = model.eval().to(self.device)
        return self._models["lpips"]

    def lpips_scores(self, generated: list[Path], reference: list[Path]) -> list[float]:
        import torch
        model = self._lpips()
        values = []
        for pairs in _batches(list(zip(generated, reference, strict=True)), self.batch_size):
            first, second = [], []
            for gen, ref in pairs:
                a, b = _rgb(gen), _rgb(ref)
                if a.size != b.size:
                    raise ValueError(f"Paired BF16 comparison requires equal image sizes: {gen}, {ref}")
                first.append(torch.from_numpy(np.asarray(a).copy()).permute(2, 0, 1).float() / 255)
                second.append(torch.from_numpy(np.asarray(b).copy()).permute(2, 0, 1).float() / 255)
            with torch.inference_mode():
                score = model(torch.stack(first).to(self.device), torch.stack(second).to(self.device), normalize=True)
            values.extend(score.flatten().cpu().tolist())
        return values

    def _clip(self):
        if "clip" not in self._models:
            from transformers import CLIPModel, CLIPProcessor
            path = _required(self.assets / "clip/model.safetensors").parent
            model = CLIPModel.from_pretrained(path, local_files_only=True).eval().to(self.device)
            processor = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
            self._models["clip"] = model, processor
        return self._models["clip"]

    def clip_scores(self, images: list[Path | Image.Image], prompts: list[str]) -> list[float]:
        import torch
        model, processor = self._clip()
        values = []
        for pairs in _batches(list(zip(images, prompts, strict=True)), self.batch_size):
            batch_images = [item if isinstance(item, Image.Image) else _rgb(Path(item)) for item, _ in pairs]
            inputs = processor(images=batch_images, text=[prompt for _, prompt in pairs], return_tensors="pt",
                               padding=True, truncation=True, max_length=model.config.text_config.max_position_embeddings)
            with torch.inference_mode():
                output = model(**{key: value.to(self.device) for key, value in inputs.items()})
                # CLIPModel output embeddings are L2-normalized; this matches torchmetrics CLIPScore.
                score = 100 * (output.image_embeds * output.text_embeds).sum(-1)
            values.extend(score.cpu().tolist())
        return values

    def _image_reward(self):
        if "image_reward" not in self._models:
            import torch
            from transformers import BertTokenizer
            ImageReward, blip_pretrain = _import_image_reward()
            checkpoint_path = _required(self.assets / "image_reward/ImageReward.pt")
            med_config = _required(self.assets / "image_reward/med_config.json")
            tokenizer_path = _required(self.assets / "bert_tokenizer/vocab.txt").parent

            def local_tokenizer():
                tokenizer = BertTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
                tokenizer.add_special_tokens({"bos_token": "[DEC]"})
                tokenizer.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
                tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]
                return tokenizer

            # Upstream hard-codes a Hub tokenizer. Redirect only during construction; never substitute weights.
            original = blip_pretrain.init_tokenizer
            try:
                blip_pretrain.init_tokenizer = local_tokenizer
                model = ImageReward(med_config=str(med_config), device=self.device)
            finally:
                blip_pretrain.init_tokenizer = original
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            incompatible = model.load_state_dict(checkpoint, strict=False)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(f"ImageReward checkpoint architecture mismatch: {incompatible}")
            self._models["image_reward"] = model.eval().to(self.device)
        return self._models["image_reward"]

    def image_reward_scores(self, images: list[Path | Image.Image], prompts: list[str]) -> list[float]:
        """Actual ImageReward-v1.0 scores, suitable for selecting I7 configurations."""
        import torch
        model = self._image_reward()
        values = []
        for image, prompt in zip(images, prompts, strict=True):
            with torch.inference_mode():
                score = model.score(prompt, image if isinstance(image, Image.Image) else str(image))
            values.append(float(score))
        return values

    def _inception(self):
        if "inception" not in self._models:
            from cleanfid.inception_torchscript import InceptionV3W
            directory = _required(self.assets / "inception-2015-12-05.pt").parent
            self._models["inception"] = InceptionV3W(str(directory), download=False, resize_inside=False).eval().to(self.device)
        return self._models["inception"]

    def fid_features(self, paths: list[Path]) -> np.ndarray:
        import torch
        from cleanfid.resize import build_resizer
        resize = build_resizer("clean")
        model = self._inception()
        features = []
        for batch in _batches(paths, self.batch_size):
            tensors = [torch.from_numpy(np.asarray(resize(np.asarray(_rgb(path)))).copy()).permute(2, 0, 1).float()
                       for path in batch]
            with torch.inference_mode():
                features.append(model(torch.stack(tensors).to(self.device)).cpu().numpy())
        return np.concatenate(features)

    def fid_score(self, generated: list[Path], reference: list[Path]) -> float:
        from cleanfid.fid import frechet_distance
        if len(generated) < 2 or len(reference) < 2:
            raise ValueError("FID requires at least two images in each distribution")
        a, b = self.fid_features(generated), self.fid_features(reference)
        return float(frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False)))

    def evaluate(self, rows: list[dict], generated_dir: str | Path, reference_dir: str | Path | None = None,
                 metrics: Iterable[str] = ("psnr", "lpips", "clip_score", "image_reward", "fid"),
                 strict: bool = True) -> dict:
        """FID uses real MJHQ images; PSNR/LPIPS use paired BF16 images only.

        Unknown metrics and missing generated images always raise. With strict=False,
        missing dependencies/assets and metric failures are recorded with mean=null.
        """
        requested = list(metrics)
        unknown = set(requested) - {"psnr", "lpips", "clip_score", "image_reward", "fid"}
        if unknown:
            raise ValueError(f"Unknown metrics: {sorted(unknown)}")
        if not rows or len({row["filename"] for row in rows}) != len(rows):
            raise ValueError("Evaluation rows must be nonempty with unique filenames")
        generated = [_image_path(Path(generated_dir), row) for row in rows]
        prompts = [row["prompt"] for row in rows]
        result = {"schema_version": 1, "count": len(rows), "device": self.device,
                  "generated_dir": str(Path(generated_dir).resolve()), "metrics": {}}
        for name in requested:
            try:
                if name in {"psnr", "lpips"}:
                    if reference_dir is None:
                        raise ValueError("PSNR/LPIPS require an explicit paired BF16 reference directory")
                    reference = [_image_path(Path(reference_dir), row) for row in rows]
                    values = psnr_scores(generated, reference) if name == "psnr" else self.lpips_scores(generated, reference)
                    protocol = "RGB [0,1], per-image PSNR, paired BF16, no resize" if name == "psnr" else "LPIPS AlexNet v0.1, paired BF16, RGB [0,1] normalized internally, no resize"
                    metric = _summary(values, rows, protocol, allow_infinite=name == "psnr")
                elif name == "clip_score":
                    metric = _summary(self.clip_scores(generated, prompts), rows, "CLIP ViT-L/14; max(0,mean(100*cosine(image,text))); tokenizer truncation at 77 tokens")
                    metric["mean"] = max(0.0, metric["mean"])
                elif name == "image_reward":
                    metric = _summary(self.image_reward_scores(generated, prompts), rows, "Official ImageReward-v1.0; original BLIP preprocessing and normalized reward")
                else:
                    reference = [_required(Path(row["reference_image"])) for row in rows]
                    value = self.fid_score(generated, reference)
                    if not math.isfinite(value):
                        raise ValueError(f"FID is nonfinite: {value}")
                    metric = {"status": "ok", "mean": value, "count": len(rows),
                              "protocol": "clean-fid clean mode, InceptionV3 2048-D, selected real MJHQ reference images",
                              "exploratory": len(rows) != 5000, "reference": "MJHQ ground truth (not BF16)"}
                result["metrics"][name] = metric
            except Exception as error:
                if strict:
                    raise
                result["metrics"][name] = {"status": "unavailable", "mean": None, "count": 0,
                                            "error": f"{type(error).__name__}: {error}"}
        result["packages"] = {}
        for package in ["torch", "torchvision", "transformers", "lpips", "clean-fid", "image-reward"]:
            try:
                result["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result["packages"][package] = None
        if (self.assets / "assets.json").exists():
            result["evaluation_assets"] = json.loads((self.assets / "assets.json").read_text())
        return result


def paired_score_difference(candidate: list[float], baseline: list[float], seed: int = 20261205,
                            bootstrap_samples: int = 10000) -> dict:
    """Paired bootstrap uncertainty for I7 selection, never using the held-out test."""
    if len(candidate) != len(baseline) or len(candidate) < 2:
        raise ValueError("Paired comparison requires equally sized lists with at least two samples")
    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    if not np.isfinite(difference).all():
        raise ValueError("Preference scores must be finite")
    rng = np.random.default_rng(seed)
    means = np.asarray([rng.choice(difference, len(difference), replace=True).mean() for _ in range(bootstrap_samples)])
    return {"mean_difference": float(difference.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "paired_win_rate": float((difference > 0).mean()), "count": len(difference),
            "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--metrics", nargs="+", default=["psnr", "lpips", "clip_score", "image_reward", "fid"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    import torch
    torch.set_num_threads(args.cpu_threads)
    rows = load_manifest(args.manifest)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    evaluator = ImageEvaluator(args.assets, args.device, args.batch_size)
    result = evaluator.evaluate(rows, args.generated, args.reference, args.metrics, strict=not args.allow_missing)
    result["manifest"] = {"path": str(args.manifest.resolve()), "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                          "evaluated_ids": [row.get("id", row["filename"]) for row in rows]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({name: {key: value for key, value in metric.items() if key != "per_sample"}
                      for name, metric in result["metrics"].items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
