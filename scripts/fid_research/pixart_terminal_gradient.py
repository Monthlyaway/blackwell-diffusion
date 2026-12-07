"""Fit a physical native PixArt FF bias by truncating the sample-FID gradient at the terminal denoising step."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, encoder_cache_key, generate_one, load_pipeline, replace_layers
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from pixart_bias_search import score_precision
from pixart_clean_vjp import clean_features_from_decoded, decoded_rgb_uint8
from run_experiments import state_fingerprint
from search_fid_features import digest, fid_terms
from search_gains import record
from single_image_io import atomic_save_png

LAYER = "transformer_blocks.27.ff.net.2"
CONFIG = ROOT / "results/pixart/search1024/svd_iter_r32/config.json"
ANCHOR = ROOT / "results/fid_protocol/anchor1000.json"
BANK = ROOT / "results/pixart/fid_bias_v2"
STATE = ROOT / "artifacts/calibration/pixart/svd_iter_r32"


def save_tensors(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            torch.save(data, handle)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_tensors(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def read_bank(path, rows, paths, source, config_hash=None):
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["features"]
        p = json.loads(str(archive["provenance"]))
        if (archive["ids"].tolist() != [r["id"] for r in rows] or matrix.shape != (1000, 2048)
                or not np.isfinite(matrix).all() or p["source"] != source or p["tf32"]
                or p["device"] != "cuda" or p["mode"] != "clean" or p["batch_size"] != 8
                or p["weights"] != digest(DEFAULT_ASSETS / "inception-2015-12-05.pt")
                or p["extractor_sha256"] != digest(ROOT / "src/blackwell_quant/evaluation.py")
                or p.get("config_sha256") != config_hash or p["image_hashes"] != [digest(x) for x in paths]):
            raise ValueError(f"Incompatible bank {path}")
    return matrix


def register_panels(rows, train_per_category, eval_per_category):
    if len(rows) != 1000 or len({r["id"] for r in rows}) != 1000:
        raise ValueError("Expected unique registered anchor1000 rows")
    train, evaluation = [], []
    for category in sorted({r["category"] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r["category"] == category]
        if len(indices) != 100 or not (0 < train_per_category < 100 and 0 < eval_per_category <= 100 - train_per_category):
            raise ValueError("Invalid stratified panel")
        indices.sort(key=lambda i: hashlib.sha256(("pixart-terminal-vjp-v1/" + rows[i]["id"]).encode()).digest())
        train.extend(indices[:train_per_category])
        evaluation.extend(indices[train_per_category:train_per_category + eval_per_category])
    return sorted(train), sorted(evaluation)


def capture(pipe, row, steps, resolution):
    transformer = pipe.transformer
    block = transformer.transformer_blocks[-1]
    scheduler = pipe.scheduler
    if (block.norm_type != "ada_norm_single" or block._chunk_size is not None
            or type(scheduler).__name__ != "DPMSolverMultistepScheduler"
            or scheduler.config.algorithm_type != "dpmsolver++"):
        raise ValueError("Unsupported PixArt block or scheduler")
    saved = {}
    calls = 0

    def cpu(t):
        return t.detach().to(device="cpu", copy=True)

    def each_call(_module, _args):
        nonlocal calls
        calls += 1

    def take(t, name):
        if calls == steps:
            if name in saved:
                raise ValueError(f"Duplicate terminal tensor {name}")
            saved[name] = cpu(t)

    def conditioning(_module, _args, output):
        if calls == steps:
            time, embedded = output
            gate = (block.scale_shift_table[None] + time.reshape(len(time), 6, -1)).chunk(6, dim=1)[-1]
            take(gate, "gate")
            take(embedded, "embedded")

    original_step = scheduler.step

    @wraps(original_step)
    def step(model_output, timestep, sample, *args, **kwargs):
        if calls == steps:
            if scheduler.step_index != steps - 1:
                raise ValueError("Unexpected terminal scheduler index")
            take(sample, "x_t")
            take(model_output, "guided")
            take(timestep, "t")
            saved["history"] = [cpu(x) if x is not None else None for x in scheduler.model_outputs]
            saved["lower_order_nums"] = scheduler.lower_order_nums
            saved["step_index"] = scheduler.step_index
            saved["timesteps"] = cpu(scheduler.timesteps)
            saved["sigmas"] = cpu(scheduler.sigmas)
        value = original_step(model_output, timestep, sample, *args, **kwargs)
        take(value[0], "x0")
        return value

    with ExitStack() as stack:
        stack.enter_context(transformer.register_forward_pre_hook(each_call))
        stack.enter_context(transformer.adaln_single.register_forward_hook(conditioning))
        stack.enter_context(block.norm2.register_forward_pre_hook(lambda _m, a: take(a[0], "residual")))
        stack.enter_context(block.ff.net[2].register_forward_hook(lambda _m, _a, y: take(y, "ff")))
        stack.enter_context(transformer.register_forward_hook(lambda _m, _a, y: take(y[0], "prediction")))
        stack.enter_context(pipe.vae.decoder.register_forward_hook(lambda _m, _a, y: take(y, "decoded")))
        stack.enter_context(patch.object(scheduler, "step", step))
        image = generate_one(pipe, "pixart", row, resolution, steps)
    if calls != steps or not np.array_equal(np.asarray(image), decoded_rgb_uint8(saved["decoded"])[0]):
        raise ValueError("Actual capture does not match pipeline output")
    return saved, image


def exact_tensor(name, replayed, captured):
    if replayed.shape != captured.shape or replayed.dtype != captured.dtype or not torch.equal(replayed.detach(), captured):
        raise ValueError(f"Terminal replay differs at {name} (max abs {float((replayed.detach().float()-captured.float()).abs().max())})")


def replay_terminal(pipe, c, delta):
    transformer = pipe.transformer
    ff = c["ff"] + delta.to(c["ff"].dtype)
    h = c["gate"] * ff + c["residual"]
    shift, scale = (transformer.scale_shift_table[None] + c["embedded"][:, None]).chunk(2, dim=1)
    h = transformer.proj_out(transformer.norm_out(h) * (1 + scale) + shift).squeeze(1)
    p = transformer.config.patch_size
    height, width = c["x_t"].shape[-2:]
    h = h.reshape(-1, height // p, width // p, p, p, transformer.out_channels)
    pred = torch.einsum("nhwpqc->nchpwq", h).reshape(-1, transformer.out_channels, height, width)
    exact_tensor("transformer output", pred, c["prediction"])
    uncond, cond = pred.chunk(2)
    guided = (uncond + 4.5 * (cond - uncond)).chunk(2, dim=1)[0]
    exact_tensor("guided noise", guided, c["guided"])
    sched = type(pipe.scheduler).from_config(pipe.scheduler.config)
    sched.set_timesteps(len(c["timesteps"]), device=delta.device)
    exact_tensor("schedule timesteps", sched.timesteps, c["timesteps"])
    exact_tensor("schedule sigmas", sched.sigmas.cpu(), c["sigmas"].cpu())
    sched._step_index = c["step_index"]
    sched.lower_order_nums = c["lower_order_nums"]
    sched.model_outputs = c["history"]
    x0 = sched.step(guided, c["t"], c["x_t"], return_dict=False)[0]
    exact_tensor("final scheduler latent", x0, c["x0"])
    return x0


def row_gradient(pipe, evaluator, capture_path, image_path, feature, cotangent, device):
    c = load_tensors(capture_path, device)
    # Use separate graphs for the scorer, VAE, and diffusion suffix. This retains
    # the actual VAE while bounding the simultaneous activation footprint.
    decoded = c["decoded"].detach().requires_grad_()
    with score_precision():
        feats = clean_features_from_decoded(decoded, evaluator)
        feat_error = float((feats.detach().cpu().float() - torch.as_tensor(feature)).abs().max())
        if not np.allclose(feats.detach().cpu().numpy()[0], feature, rtol=2e-5, atol=2e-5):
            raise ValueError(f"Replay clean features differ from actual PNG by {feat_error}")
        weights = torch.as_tensor(cotangent, device=feats.device, dtype=feats.dtype).reshape_as(feats)
        grad_image, = torch.autograd.grad(feats, decoded, grad_outputs=weights)
    del feats, decoded
    leaf = c["x0"].detach().requires_grad_()
    decoded = pipe.vae.decode(leaf.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor, return_dict=False)[0]
    exact_tensor("recomputed VAE pixels", decoded, c["decoded"])
    with Image.open(image_path) as image:
        if not np.array_equal(decoded_rgb_uint8(decoded)[0], np.asarray(image.convert("RGB"))):
            raise ValueError("Replay does not reproduce actual pipeline PIL")
    grad_latent, = torch.autograd.grad(decoded, leaf, grad_outputs=grad_image)
    del leaf, decoded
    delta = torch.zeros(c["ff"].shape[-1], device=device, requires_grad=True)
    x0 = replay_terminal(pipe, c, delta)
    gradient, = torch.autograd.grad(x0, delta, grad_outputs=grad_latent)
    norms = {name: float(t.float().norm()) for name, t in
             (("feature", weights), ("decoded", grad_image), ("latent", grad_latent), ("bias", gradient))}
    if not all(math.isfinite(v) and v > 0 for v in norms.values()):
        raise ValueError(f"Invalid VJP {norms}")
    return gradient.cpu(), {"norms": norms, "clean_feature_max_abs_error": feat_error,
                            "exact_guided_noise_latent_decoded_and_pil": True}


def pack_bias(vector):
    packer = NunchakuWeightPacker(bits=4)
    vec = vector.bfloat16().reshape(-1, 1)
    return packer.pack_scale(packer.pad_scale(vec, group_size=-1), group_size=-1)


def checked_checkpoint(path, expected):
    obj = load_tensors(path)
    if any(obj.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Checkpoint identity changed at {path}")
    return obj


def main():
    from pixart_fid_cotangent import fid_cotangent

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/pixart/terminal_gradient_pilot")
    p.add_argument("--train-per-category", type=int, default=1)
    p.add_argument("--eval-per-category", type=int, default=2)
    p.add_argument("--step-rms", type=float, nargs="+", default=[0.05, 0.20],
                   help="Proposed RMS update as a fraction of original logical bias RMS")
    p.add_argument("--dry-run", action="store_true", help="Validate panel, base model and feature-bank provenance on CPU")
    args = p.parse_args()
    if (any(not math.isfinite(v) or v <= 0 for v in args.step_rms)
            or len(set(args.step_rms)) != len(args.step_rms)):
        raise ValueError("Require distinct positive RMS fractions")
    rows = load_manifest(ANCHOR)
    train, test = register_panels(rows, args.train_per_category, args.eval_per_category)
    parent = json.loads(CONFIG.read_text())
    if (parent["model"] != "pixart" or parent["backend"] != "native" or parent["denoising_steps"] != 20
            or parent["resolution"] != 1024 or state_fingerprint(STATE) != parent["state_fingerprint"]):
        raise ValueError("Unexpected or modified base checkpoint")
    for name, checksum in parent["runtime_sha256"].items():
        if digest(ROOT / "src/blackwell_quant" / name) != checksum:
            raise ValueError(f"Parent runtime changed at {name}")
    root = BANK / "anchor/bias_+0.0000"
    config = json.loads((root / "config.json").read_text())
    if (load_manifest(root / "manifest.json") != rows or config["strength"] != 0.
            or config["design_sha256"] != digest(BANK / "design.json")
            or config["direction_sha256"] != digest(BANK / "channel_directions.npz")
            or json.loads((BANK / "design.json").read_text())["source_sha256"] != digest(CONFIG)):
        raise ValueError("Anchor provenance mismatch")
    realpath, basepath = BANK / "anchor/real.npz", root / "features.npz"
    real = read_bank(realpath, rows, [Path(r["reference_image"]) for r in rows], "MJHQ")
    base = read_bank(basepath, rows, [root / "images" / (r["filename"] + ".png") for r in rows],
                     "pixart native", digest(root / "config.json"))
    out = args.output
    dependencies = [Path(__file__), Path(__file__).with_name("pixart_clean_vjp.py"),
                    Path(__file__).with_name("pixart_fid_cotangent.py"), Path(__file__).with_name("pixart_bias_search.py")]
    design = {"source_sha256": digest(CONFIG), "reference_bank_sha256": digest(realpath), "generated_bank_sha256": digest(basepath),
              "anchor_manifest_sha256": digest(ANCHOR), "scripts": {x.name: digest(x) for x in dependencies},
              "embeddings_sha256": {rows[i]["id"]: digest(ROOT / "artifacts/embeddings/pixart" /
                                      (encoder_cache_key(rows[i]) + ".pt")) for i in train + test},
              "layer": LAYER, "train_ids": [rows[i]["id"] for i in train], "eval_ids": [rows[i]["id"] for i in test],
              "rms_fractions": args.step_rms, "selection": "minimum mixed anchor FID across fresh held-out-row replacements; ties retain zero then listed order",
              "approximation": "all earlier timesteps frozen; identity derivative for additive packed BF16 bias and rounding; exact clean forward, antialiased torch bicubic resize backward",
              "bank": "fresh captures jointly replace training rows; other rows fixed for the feature gradient. Evaluation replaces disjoint rows of original bank for each candidate.",
              "supervision": "one registered anchor-1000 realization per arm. Stochastic native reduction may change matched-seed outcomes."}
    if args.dry_run:
        print(json.dumps({"train": len(train), "eval": len(test), "anchor_fid": fid_terms(base, real)["fid"],
                          "generated_bank_sha256": design["generated_bank_sha256"]}, indent=2))
        return
    exclusive()
    torch.set_num_threads(4)
    record(out / "design.json", design, immutable=True)
    run = digest(out / "design.json")
    device = torch.device("cuda")
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    layer = pipe.transformer.get_submodule(LAYER)
    original = layer.bias.detach().float()
    if (layer.outer != "unit" or layer.rank != 32 or layer is not pipe.transformer.transformer_blocks[-1].ff.net[2]
            or not torch.equal(pack_bias(original), layer.native.bias)):
        raise ValueError("Unexpected original physical bias")
    evaluator = ImageEvaluator(device="cuda", batch_size=1)
    evaluator._inception().eval().requires_grad_(False)
    fitted_bank = base.copy()
    samples = {}
    for i in train:
        row = rows[i]
        path = out / "capture" / (row["filename"] + ".pt")
        png = path.with_suffix(".png")
        identity = {"run": run, "id": row["id"]}
        if path.exists():
            c = checked_checkpoint(path, identity)
            if digest(png) != c["png_sha256"]:
                raise ValueError(f"Capture PNG changed: {png}")
        else:
            c, image = capture(pipe, row, parent["denoising_steps"], parent["resolution"])
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save_png(image, png)
            c.update(**identity, png_sha256=digest(png))
            save_tensors(path, c)
        del c
        with score_precision():
            fitted_bank[i] = evaluator.fid_features([png])[0]
        samples[i] = (path, png)
        print("CAPTURE", i, row["id"], flush=True)
    fit_fid, feature_gradients = fid_cotangent(fitted_bank, real)
    exact_fid = fid_terms(fitted_bank, real)["fid"]
    if not np.isclose(fit_fid, exact_fid, rtol=1e-9, atol=1e-8):
        raise ValueError("FID derivative uses a different forward objective")
    learned = torch.zeros_like(original, device="cpu")
    audits = []
    for i in train:
        path, png = samples[i]
        gpath = out / "vjp" / path.name
        identity = {"run": run, "capture_sha256": digest(path),
                    "feature_cotangent_sha256": hashlib.sha256(feature_gradients[i].tobytes()).hexdigest()}
        if gpath.exists():
            saved = checked_checkpoint(gpath, identity)
        else:
            torch.cuda.reset_peak_memory_stats()
            gradient, audit = row_gradient(pipe, evaluator, path, png, fitted_bank[i], feature_gradients[i], device)
            audit["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
            saved = {**identity, "gradient": gradient, "audit": audit}
            save_tensors(gpath, saved)
        learned += saved["gradient"]
        audits.append({"id": rows[i]["id"], **saved["audit"]})
        print("VJP", rows[i]["id"], saved["audit"], flush=True)
    grad_rms = learned.square().mean().sqrt()
    if not torch.isfinite(grad_rms) or not grad_rms > 0:
        raise ValueError("Degenerate accumulated terminal gradient")
    direction = -learned.to(device) / grad_rms * original.square().mean().sqrt()
    checkpoints = {}
    for k in [0., *args.step_rms]:
        logical = (original + k * direction).bfloat16()
        physical = pack_bias(logical)
        file = out / "biases" / f"fraction_{k}.pt"
        ident = {"run": run, "layer": LAYER, "fraction": k}
        obj = {**ident, "logical_bias": logical.cpu(), "packed_bias": physical.cpu(),
               "accumulated_gradient": learned}
        if file.exists():
            previous = checked_checkpoint(file, ident)
            if not all(torch.equal(previous[key], obj[key]) for key in ("packed_bias", "logical_bias", "accumulated_gradient")):
                raise ValueError("Fitted physical checkpoint changed")
        else:
            save_tensors(file, obj)
        checkpoints[k] = {"path": str(file), "sha256": digest(file),
                          "changed_channels": int((logical != original.bfloat16()).sum()),
                          "realized_update_rms": float((logical.float() - original).square().mean().sqrt())}
    record(out / "gradient.json", {"fit_fid": fit_fid, "original_bank_fid": fid_terms(base, real)["fid"],
           "registered_subset_feature_drift_rms": float(np.mean((fitted_bank[train] - base[train]) ** 2) ** 0.5),
           "gradient_rms": float(grad_rms), "rows": audits, "checkpoints": checkpoints})
    del fitted_bank
    results = {}
    try:
        for k, ckpt in checkpoints.items():
            item = load_tensors(ckpt["path"], device)
            with torch.no_grad():
                layer.native.bias.copy_(item["packed_bias"])
                zero = torch.zeros(1, 8, layer.in_features, device=device, dtype=torch.bfloat16)
                if not torch.equal(layer(zero)[0, 0], item["logical_bias"]):
                    raise ValueError("Native zero-input check failed after physical fold")
            folder = out / "evaluation" / f"fraction_{k}"
            folder.mkdir(parents=True, exist_ok=True)
            cache = folder / "features.pt"
            ident = {"run": run, "bias_sha256": ckpt["sha256"]}
            paths = [folder / (rows[i]["filename"] + ".png") for i in test]
            if cache.exists():
                saved = checked_checkpoint(cache, ident)
                if saved["png_hashes"] != [digest(path) for path in paths]:
                    raise ValueError("Evaluation PNGs changed")
                measured = saved["features"].numpy()
            else:
                for i, path in zip(test, paths, strict=True):
                    if path.exists():
                        with Image.open(path) as image:
                            image.verify()
                    else:
                        image = generate_one(pipe, "pixart", rows[i], parent["resolution"], parent["denoising_steps"])
                        atomic_save_png(image, path)
                with score_precision():
                    measured = evaluator.fid_features(paths)
                save_tensors(cache, {**ident, "features": torch.from_numpy(measured), "png_hashes": [digest(p) for p in paths]})
            mixed = base.copy()
            mixed[test] = measured
            results[k] = {"mixed_fid1000": fid_terms(mixed, real)["fid"],
                          "standalone_subset_fid": fid_terms(measured, real[test])["fid"]}
            print("VALIDATION", k, results[k], flush=True)
    finally:
        with torch.no_grad():
            layer.native.bias.copy_(pack_bias(original))
    winner = min(results, key=lambda k: results[k]["mixed_fid1000"])
    record(out / "selection.json", {"run": run, "eval_count": len(test), "scores": results,
           "winner_fraction": winner, "checkpoint": checkpoints[winner],
           "delta_vs_fresh_zero": results[winner]["mixed_fid1000"] - results[0.]["mixed_fid1000"],
           "scope": "anchor pilot only; held-out large-panel performance and latency unmeasured"}, immutable=True)


if __name__ == "__main__":
    main()
