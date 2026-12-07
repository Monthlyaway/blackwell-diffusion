"""Replay the first 24 SANA search prompts on BF16, native SVD and the fitted gain.

The scheduler hook observes real guided flow predictions and updated latents.
Terminal features come from the very images produced during replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, generate_one, load_pipeline
from search_fid_features import cache_features, digest, fid_terms
from search_gains import Experiment, record
from sana_layer_probe import LayerProbe, layer_correlations
from single_image_io import atomic_save_png


METHODS = ("bf16", "svd", "gain", "svd_repeat")
PAIRS = (("bf16", "svd"), ("bf16", "gain"), ("svd", "gain"),
         ("svd", "svd_repeat"), ("svd_repeat", "gain"))
COUNT = 24


@contextmanager
def capture_scheduler(scheduler):
    """Preserve the step signature used by SanaPipeline.prepare_extra_step_kwargs."""
    original = scheduler.step
    trace = {"initial": None, "timesteps": [], "prediction": [], "latent": []}

    @wraps(original)
    def observe(model_output, timestep, sample, *args, **kwargs):
        if trace["initial"] is None:
            trace["initial"] = sample.detach().to("cpu", copy=True)
        trace["timesteps"].append(float(timestep))
        trace["prediction"].append(model_output.detach().to("cpu", copy=True))
        result = original(model_output, timestep, sample, *args, **kwargs)
        trace["latent"].append(result[0].detach().to("cpu", copy=True))
        return result

    with patch.object(scheduler, "step", observe):
        yield trace


def step_errors(anchor, candidate, steps):
    if (len(anchor["timesteps"]) != steps or candidate["timesteps"] != anchor["timesteps"]
            or not torch.equal(candidate["initial"], anchor["initial"])):
        raise ValueError("Differing initial noise, scheduler timesteps or number of steps")
    result = []
    for i, timestep in enumerate(anchor["timesteps"]):
        entry = {"step": i + 1, "timestep": timestep}
        for key in ("prediction", "latent"):
            a, b = anchor[key][i].float(), candidate[key][i].float()
            if a.shape != b.shape:
                raise ValueError(f"Differing {key} shapes at step {i + 1}")
            na = float(torch.linalg.vector_norm(a))
            if not np.isfinite(na) or na == 0:
                raise ValueError(f"Invalid {key} denominator at step {i + 1}")
            entry[key + "_relative_l2"] = float(torch.linalg.vector_norm(b - a)) / na
            entry[key + "_exact"] = torch.equal(a, b)
        result.append(entry)
    return result


def terminal_differences(anchor, candidate, real):
    """One whole-set FID perturbation per prompt, plus ordinary paired distances."""
    a, b, real = (x.astype(np.float64) for x in (anchor, candidate, real))
    reference_fid = fid_terms(a, real)["fid"]
    replaced = a.copy()
    values = []
    for i in range(len(real)):
        replaced[i] = b[i]
        values.append(fid_terms(replaced, real)["fid"] - reference_fid)
        replaced[i] = a[i]
    return {
        "feature_drift_l2": np.linalg.norm(b - a, axis=1),
        "paired_mjhq_distance_change": np.linalg.norm(b - real, axis=1) - np.linalg.norm(a - real, axis=1),
        "one_prompt_replacement_fid_change": np.array(values),
    }


def summarize_curve(errors, terminal):
    """A separate descriptive Spearman coefficient across prompts at each timestep."""
    result = []
    times = [e["timestep"] for e in errors[0]]
    if any([e["timestep"] for e in sample] != times for sample in errors):
        raise ValueError("Inconsistent time grids across prompts")
    for i, timestep in enumerate(times):
        entry = {"step": i + 1, "timestep": timestep}
        for key in ("prediction_relative_l2", "latent_relative_l2"):
            x = np.array([sample[i][key] for sample in errors])
            entry[key] = {
                "mean": float(np.mean(x)), "median": float(np.median(x)),
                "spearman": {
                    name: float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None
                    for name, y in terminal.items()
                },
            }
        result.append(entry)
    return result


def compare_replay(image, archived):
    """Compare RGB pixels, independently of PNG compression or metadata."""
    with Image.open(archived) as reference:
        template = np.asarray(reference.convert("RGB"), dtype=np.int16)
    actual = np.asarray(image.convert("RGB"), dtype=np.int16)
    if template.shape != actual.shape:
        raise ValueError(f"Different replay resolution at {archived}")
    delta = np.abs(actual - template)
    return {"exact": bool(np.max(delta) == 0), "max_abs_8bit": int(np.max(delta)),
            "mean_abs_8bit": float(np.mean(delta)), "rmse_8bit": float(np.sqrt(np.mean(delta.astype(np.float64)**2)))}


def repeat_summary(samples, features):
    first_steps = {}
    for sample in samples:
        errors = sample["errors"]["svd_to_svd_repeat"]
        first_steps[sample["id"]] = {
            key: next((e["step"] for e in errors if not e[key + "_exact"]), None)
            for key in ("prediction", "latent")
        }
    base_fid = fid_terms(features["svd"], features["real"])["fid"]
    repeat_fid = fid_terms(features["svd_repeat"], features["real"])["fid"]
    historical_fid = fid_terms(features["historical_svd"], features["real"])["fid"]
    fit_base_fid = fid_terms(features["fit_svd"], features["real"])["fid"]
    gain_fid = fid_terms(features["gain"], features["real"])["fid"]
    return {
        "order": list(METHODS), "first_nonidentical_step_by_id": first_steps,
        "first_nonidentical_step_counts": {
            key: dict(Counter(str(d[key]) if d[key] is not None else "identical" for d in first_steps.values()))
            for key in ("prediction", "latent")
        },
        "exact_pixels_repeat_vs_first": sum(s["repeat_vs_first"]["exact"] for s in samples),
        "median_pixel_rmse_8bit_repeat_vs_first": float(np.median([s["repeat_vs_first"]["rmse_8bit"] for s in samples])),
        "median_pixel_rmse_8bit_first_vs_fit_base": float(np.median([s["replay_vs_archive"]["svd"]["rmse_8bit"] for s in samples])),
        "median_pixel_rmse_8bit_fit_base_vs_historical": float(np.median([s["fit_base_vs_historical"]["rmse_8bit"] for s in samples])),
        "fid_repeat_minus_first": repeat_fid - base_fid,
        "fid_first_minus_fit_base": base_fid - fit_base_fid, "fid_fit_base_minus_historical": fit_base_fid - historical_fid,
        "fid_gain_minus_first": gain_fid - base_fid, "fid_gain_minus_repeat": gain_fid - repeat_fid,
        "interpretation": "Same-process SVD repeat after the gain run and reset probes repeatability of the deployed path. The archived baseline comparison also spans processes, execution history and potentially runtime state. The two deltas cannot identify a common cause or isolate a specific kernel. One paired repetition does not estimate a noise floor confidence interval.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, default=ROOT / "results/sana/direct_fid_v1")
    p.add_argument("--output", type=Path)
    p.add_argument("--layer-probe", action="store_true",
                   help="Capture 32 matched token rows at six layers, three timesteps, on all four replays.")
    args = p.parse_args()
    fit = args.fit.resolve()
    out = args.output.resolve() if args.output else fit / ("trajectory_layers_search24" if args.layer_probe else "trajectory_search24")
    selection = json.loads((fit / "selection.json").read_text())
    gains = selection["chosen"]
    if len(gains) != 2 or not np.isfinite(gains).all():
        raise ValueError("Invalid frozen gain vector")
    search_file = ROOT / "artifacts/data/search.json"
    design = json.loads((fit / "design.json").read_text())
    search_rows = load_manifest(search_file)
    if (design["model"] != "sana" or design["train_count"] != len(search_rows)
            or design["search_sha256"] != digest(search_file) or len(search_rows) != 128
            or any(r["split"] != "search" for r in search_rows)):
        raise ValueError("Expected the recorded SANA gain fit on search128")
    rows = search_rows[:COUNT]
    if len({row["id"] for row in rows}) != COUNT:
        raise ValueError("Duplicated diagnostic prompt IDs")

    gain_dir = fit / "search" / ("a%.6f_f%.6f" % tuple(gains))
    svd_dir = fit / "search/a1.000000_f1.000000"
    native_source = ROOT / "results/sana/search1024/svd_iter_r32"
    bf16_source = ROOT / "results/sana/search1024/bf16"
    archives = {"gain": gain_dir, "svd": svd_dir, "svd_repeat": svd_dir, "bf16": bf16_source}
    for path in {*archives.values(), native_source}:
        if load_manifest(path / "manifest.json")[:COUNT] != rows:
            raise ValueError(f"Archival images have a different prompt or seed at {path}")
    if json.loads((gain_dir / "gains.json").read_text()) != gains:
        raise ValueError("Gain artifact differs from selection")

    bf16_config, svd_config = (json.loads((d / "config.json").read_text()) for d in (bf16_source, native_source))
    common = ("model", "resolution", "denoising_steps", "torch", "diffusers", "runtime_sha256", "encoder_provenance")
    if (any(bf16_config[k] != svd_config[k] for k in common) or bf16_config["execution_kind"] != "bf16"
            or svd_config["torch"] != str(torch.__version__) or svd_config["diffusers"] != version("diffusers")
            or svd_config["encoder_provenance"] != embedding_provenance("sana")):
        raise ValueError("Generation protocol differs from source")
    fitted = json.loads((fit / "source.json").read_text())
    if (fitted["config_sha256"] != digest(native_source / "config.json")
            or fitted["generator_sha256"] != digest(Path(__file__).with_name("search_gains.py"))):
        raise ValueError("Gain source or gain installation implementation changed since fitting")

    exclusive()
    torch.set_num_threads(4)
    exp = Experiment("sana", out / "native_source", native_source)
    teacher = load_pipeline("sana")
    probe = LayerProbe(teacher.transformer, exp.pipe.transformer, svd_config["state_dir"], gains, exp.steps) if args.layer_probe else None
    scheduler = type(teacher.scheduler).__name__
    prediction_type = teacher.scheduler.config.prediction_type
    if type(exp.pipe.scheduler) != type(teacher.scheduler) or exp.pipe.scheduler.config != teacher.scheduler.config:
        raise ValueError("Diverging schedulers")
    identity = {
        "model": "sana", "count": COUNT, "selection_sha256": digest(fit / "selection.json"),
        "fit_source_sha256": digest(fit / "source.json"), "manifest_sha256": digest(search_file),
        "script_sha256": digest(Path(__file__)), "feature_math_sha256": digest(ROOT / "scripts/search_fid_features.py"),
        "rows": rows, "gains": gains, "scheduler": scheduler, "prediction_type": prediction_type,
        "steps": exp.steps, "resolution": exp.resolution, "bf16_source_sha256": digest(bf16_source / "config.json"),
        "raw_feature_policy": exp.feature_policy, "gpu": torch.cuda.get_device_name(),
        "generation_cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "generation_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "historical_svd": str(native_source), "fit_svd": str(svd_dir), "prompt_run_order": list(METHODS),
        "layer_sampling": None if not probe else {
            "names": probe.names, "steps_one_based": sorted(probe.steps), "rows_per_branch": 16,
            "indices": "Fixed per-prompt random 16 spatial positions, identical for both CFG branches and all methods.",
            "layer_probe_sha256": digest(Path(__file__).with_name("sana_layer_probe.py")),
            "reference": "Original BF16 Linear/Conv2d evaluated on sampled unmodified pre-wrapper input; conditional and unconditional branches separate. BF16-vs-BF16 sampled-shape residual records the numerical reference floor.",
            "weight_profile": "Saved decoded NVFP4 residual divided by BF16 smooth plus scaled BF16 up times BF16(down/smooth), in original weight coordinates. Per-input-channel mean squared weight error weighted by observed activation second moments omits channel cross terms. End-to-end and local output measurements use actual native kernels.",
            "weights": probe.weights,
        },
        "interpretation": "Exploratory first 24 prompts of the 128 used to select gains. Free-running trajectories, guided predictions at scheduler input, and latents after each scheduler update. Capture runs are excluded from latency benchmarks.",
    }
    record(out / "design.json", identity, immutable=True)
    samples = []
    pipe = None
    for row in rows:
        name = row["filename"]
        record_path = out / "rows" / (name + ".json")
        paths = {method: out / method / "images" / (name + ".png") for method in METHODS}
        if record_path.exists():
            existing = json.loads(record_path.read_text())
            if existing["id"] == row["id"] and all(
                paths[m].exists() and digest(paths[m]) == existing["image_sha256"][m] for m in METHODS
            ):
                samples.append(existing)
                continue
        traces, pixel_checks, captured_layers = {}, {}, {}
        for method in METHODS:
            pipe = teacher if method == "bf16" else exp.pipe
            if method != "bf16":
                exp.set_gains(gains if method == "gain" else [1.0, 1.0])
            with capture_scheduler(pipe.scheduler) as trace:
                layer_context = probe.capture(trace, row["seed"], method) if probe else nullcontext(None)
                with layer_context as captured:
                    image = generate_one(pipe, "sana", row, exp.resolution, exp.steps)
                captured_layers[method] = captured
            traces[method] = trace
            archived = archives[method] / "images" / (name + ".png")
            pixel_checks[method] = compare_replay(image, archived)
            if method == "svd_repeat":
                repeat_vs_first = compare_replay(image, paths["svd"])
            paths[method].parent.mkdir(parents=True, exist_ok=True)
            atomic_save_png(image, paths[method])
        with Image.open(svd_dir / "images" / (name + ".png")) as fitted_image:
            fit_vs_historical = compare_replay(fitted_image, native_source / "images" / (name + ".png"))
        sample = {
            "id": row["id"], "seed": row["seed"], "category": row["category"], "replay_vs_archive": pixel_checks,
            "repeat_vs_first": repeat_vs_first, "fit_base_vs_historical": fit_vs_historical,
            "image_sha256": {m: digest(path) for m, path in paths.items()},
            "errors": {a + "_to_" + b: step_errors(traces[a], traces[b], exp.steps) for a, b in PAIRS},
        }
        if probe:
            sample["layer_samples"] = {m: probe.summarize(traces[m], captured_layers[m], m) for m in METHODS}
        record(record_path, sample)
        samples.append(sample)
        print("REPLAY", len(samples), "/", COUNT, name, flush=True)
    evaluator, policy = exp.evaluator, exp.feature_policy
    del teacher, exp, pipe, probe
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    features = {}
    for method in (*METHODS, "real", "historical_svd", "fit_svd"):
        if method == "real":
            paths = [Path(row["reference_image"]) for row in rows]
        else:
            image_root = {"historical_svd": native_source, "fit_svd": svd_dir}.get(method, out / method)
            paths = [image_root / "images" / (row["filename"] + ".png") for row in rows]
        features[method] = cache_features(out / method / "features.npz", evaluator, rows, paths, policy,
                                          {"method": method, "design_sha256": digest(out / "design.json")})
    real = features["real"]
    report = {
        "design": str(out / "design.json"), "count": len(rows), "category_counts": dict(Counter(r["category"] for r in rows)),
        "search_overlap": "All diagnostic prompts contributed to fitted gain selection. Cross-prompt correlations describe free-run associations.",
        "statistics": "Relative L2 divides by the paired anchor norm. One-prompt replacement FID change replaces just its anchor feature with its candidate feature in the full 24-image set, versus the fixed 24 MJHQ images. Values need not sum to the whole-method delta. Paired MJHQ distance is ordinary feature L2, not single-image FID.",
        "archived_pixel_exact_counts": {m: sum(s["replay_vs_archive"][m]["exact"] for s in samples) for m in METHODS},
        "fid_vs_mjhq": {m: fid_terms(features[m], real) for m in METHODS},
        "repeat_control": repeat_summary(samples, features),
        "comparisons": {},
    }
    for anchor, candidate in PAIRS:
        key = anchor + "_to_" + candidate
        terminal = terminal_differences(features[anchor], features[candidate], real)
        report["comparisons"][key] = {
            "mean_by_feature_metric": {k: float(np.mean(v)) for k, v in terminal.items()},
            "by_prompt": [{"id": row["id"], **{k: float(v[i]) for k, v in terminal.items()}}
                          for i, row in enumerate(rows)],
            "by_step": summarize_curve([s["errors"][key] for s in samples], terminal),
        }
        if args.layer_probe:
            report["comparisons"][key]["same_input_layer_diagnostics"] = layer_correlations(samples, anchor, candidate, terminal)
    if args.layer_probe:
        report["layer_correlation_interpretation"] = (
            "Each coefficient uses 24 prompts for one fixed layer, solver step and CFG branch. BF16-anchored comparisons use the native candidate's same-input local metrics; native-native comparisons use paired differences in those metrics. All correlations are exploratory and unadjusted. Signed errors are native minus BF16. The BF16 replay's local-relative-L2 estimates sampled-row reference shape effects."
        )
        floors = [v["metrics"]["local_relative_l2"] for s in samples for v in s["layer_samples"]["bf16"].values()]
        report["bf16_sampled_shape_relative_l2"] = {"median": float(np.median(floors)), "max": float(np.max(floors))}
    record(out / "report.json", report)
    print("REPORT", out / "report.json", report["archived_pixel_exact_counts"], flush=True)


if __name__ == "__main__":
    main()
