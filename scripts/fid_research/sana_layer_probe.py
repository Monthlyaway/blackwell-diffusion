"""SANA same-input BF16 layer references and matched activation / weight statistics."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn

from blackwell_quant.artifacts import load_state
from blackwell_quant.runtime import eligible_pointwise
from search_fid_features import digest


def rms(t):
    return t.float().square().mean().sqrt()


def tokens(t):
    if t.ndim == 4:  # Conv2d NCHW -> N(HW)C, same raster order as PointwiseQuant
        return t.flatten(2).transpose(1, 2)
    if t.ndim != 3:
        raise ValueError(f"Expected [2,T,C] or [2,C,H,W], got {tuple(t.shape)}")
    return t


def bf16_reference(layer, x):
    """Evaluate the original BF16 module at the sampled pre-wrapper input."""
    x = x.to(layer.weight.device)
    if eligible_pointwise(layer):
        return tokens(layer(x.transpose(1, 2).unsqueeze(-1))).cpu()
    if not isinstance(layer, nn.Linear):
        raise ValueError("Expected a linear projection or a 1x1 dense Conv2d")
    return layer(x).cpu()


def weight_profile(layer, state, gain):
    """Weight-only estimate in original input coordinates from the saved decoded residual."""
    if state.get("permutation") is not None or state["config"]["activation_outer"] != "unit":
        raise ValueError("Weight profile expects the recorded unpermuted unit-outer SVD")
    smooth = state["smooth"].bfloat16().float()
    w = layer.weight.detach().cpu().float().reshape(layer.weight.shape[:2])
    residual = state["residual"].float()
    down = (state["down"].bfloat16().float() / smooth).bfloat16().float()
    up = (state["up"].bfloat16().float() * gain).bfloat16().float()
    delta = residual / smooth + up @ down - w
    col_error = delta.square().mean(0)
    stats = {
        "shape": list(w.shape), "ref_rms": float(rms(w)), "ref_max_abs": float(w.abs().max()),
        "gain": gain, "weight_relative_l2": float(rms(delta) / rms(w)),
        "residual_zero_fraction": float((residual == 0).float().mean()),
        "smooth_min": float(smooth.min()), "smooth_max": float(smooth.max()),
        "e4m3_scale_zero_fraction": float((state["scales"] == 0).float().mean()),
    }
    return smooth, col_error, stats


def local_statistics(x, y, yref, smooth, col_error):
    raw, err, truth = x.float(), y.float() - yref.float(), yref.float()
    transformed = raw / smooth
    scale = rms(truth).clamp_min(1e-12)
    return {
        "raw_x_rms": float(rms(raw)),
        "raw_x_abs_p999": float(torch.quantile(raw.abs(), .999)),
        "smoothed_x_rms": float(rms(transformed)),
        "smoothed_x_tail_ratio": float(torch.quantile(transformed.abs(), .999) / rms(transformed).clamp_min(1e-12)),
        "local_relative_l2": float(rms(err) / scale),
        "mean_signed_error_over_ref_rms": float(err.mean() / scale),
        "channel_bias_rms_over_ref_rms": float(rms(err.mean(0)) / scale),
        "error_abs_p99_over_ref_rms": float(torch.quantile(err.abs(), .99) / scale),
        "diag_weight_predicted_relative_rms": float((raw.square().mean(0) @ col_error).sqrt() / scale),
    }


class LayerProbe:
    def __init__(self, teacher, native, state_dir, gains, nsteps):
        self.native = native
        self.names = [f"transformer_blocks.{i}.{suffix}" for i in (0, len(native.transformer_blocks)//2, len(native.transformer_blocks)-1)
                      for suffix in ("attn1.to_out.0", "ff.conv_point")]
        self.steps = {1, (nsteps + 1) // 2, nsteps}
        self.teacher, self.profiles, self.weights = {}, {}, {}
        for name in self.names:
            ref = teacher.get_submodule(name)
            if ref.weight.dtype != torch.bfloat16:
                raise TypeError("Pretrained reference must have BF16 weights")
            self.teacher[name] = ref
            state_path = Path(state_dir) / (name + ".pt")
            state = load_state(state_path)
            self.weights[name] = {"state_sha256": digest(state_path)}
            for method, gain in (("svd", 1.), ("gain", gains[0 if ".attn" in name else 1])):
                smooth, col_error, summary = weight_profile(ref, state, gain)
                self.profiles[name, method] = smooth, col_error
                self.weights[name][method] = summary

    @contextmanager
    def capture(self, trace, seed, method):
        samples = {}
        indices = {}

        def observe(name, module, args, output):
            step = len(trace["timesteps"]) + 1
            if step not in self.steps:
                return
            key = (name, step)
            if key in samples:
                raise ValueError(f"Repeated invocation of selected SANA projection: {key}")
            x, y = tokens(args[0]), tokens(output)
            if x.shape[:2] != y.shape[:2] or x.shape[0] != 2 or x.shape[1] < 16:
                raise ValueError(f"Expected two CFG branches of aligned image tokens at {name}")
            n = x.shape[1]
            if n not in indices:
                pos = np.random.default_rng(seed).choice(n, size=16, replace=False)
                indices[n] = torch.as_tensor(np.sort(pos), device=x.device)
            idx = indices[n]
            samples[key] = (idx.cpu().tolist(), x.index_select(1, idx).detach().cpu(),
                            y.index_select(1, idx).detach().cpu())

        with ExitStack() as stack:
            for name in self.names:
                layer = self.teacher[name] if method == "bf16" else self.native.get_submodule(name)
                stack.enter_context(layer.register_forward_hook(partial(observe, name)))
            yield samples
        if set(samples) != {(name, step) for name in self.names for step in self.steps}:
            raise ValueError("Missing selected SANA layer or step")

    @torch.inference_mode()
    def summarize(self, trace, samples, method):
        result = {}
        for (name, step), (positions, x, y) in samples.items():
            expected = bf16_reference(self.teacher[name], x)
            if expected.shape != y.shape:
                raise ValueError("Same-input BF16 reference shapes differ")
            smooth, col_error = self.profiles[name, "gain" if method == "gain" else "svd"]
            for branch, label in enumerate(("unconditional", "conditional")):
                result[f"{name}/step{step}/{label}"] = {
                    "timestep": trace["timesteps"][step-1], "positions": positions,
                    "metrics": local_statistics(x[branch], y[branch], expected[branch], smooth, col_error),
                }
        return result


def layer_correlations(samples, anchor, candidate, terminal):
    """Match layer, time, branch across prompts. Quant/quant contrasts difference both sides."""
    keys = samples[0]["layer_samples"][candidate].keys()
    result = {}
    for key in keys:
        metrics = {}
        for name in samples[0]["layer_samples"][candidate][key]["metrics"]:
            vals = []
            for row in samples:
                entry = row["layer_samples"][candidate][key]
                value = entry["metrics"][name]
                if anchor != "bf16":
                    base = row["layer_samples"][anchor][key]
                    if entry["positions"] != base["positions"] or entry["timestep"] != base["timestep"]:
                        raise ValueError("Nonmatching native layer sample positions or time")
                    value -= base["metrics"][name]
                vals.append(value)
            metrics[name] = {"mean": float(np.mean(vals)), "spearman": {
                target: float(spearmanr(vals, y).statistic) if np.ptp(vals) and np.ptp(y) else None
                for target, y in terminal.items()}}
        result[key] = metrics
    return result
