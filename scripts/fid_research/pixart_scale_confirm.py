"""Confirm the FID100-fitted native PixArt microscales on the shared held-out 800 prompts."""

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, encode_manifest, encoder_cache_key, load_pipeline, replace_layers
from confirm_pixart_terminal import timing_order
from pixart_bias_search import score_precision
import pixart_fullpanel_confirm as peer
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, objhash, paired_estimates
from pixart_scale_fit import OUT as FIT
from pixart_terminal_packed import capture_packed, layer_for, pilot
from pixart_terminal_scale import FP8, _forward, canonical_scales, pack_scales, replay_scales
from pixart_terminal_up import replay_up
import pixart_up_confirm as common
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record
from single_image_io import atomic_save_png

OUT = ROOT / "results/pixart/terminal_scale_confirm800_v1"
SCALE_ARMS = ("original", "paired_last_step", "ordinary_last_step")


def prepare():
    rows, labels, parent = peer.prepare()
    fit = read(FIT / "design.json")["design"]
    ids = {r["id"] for r in rows}
    if (
        fit["parent_sha256"] != parent["fit_design_sha256"]
        or len(rows) != 800
        or ids.intersection(fit["fit_ids"] + fit["rerank_ids"])
        or fit["sources"]["pixart_terminal_scale.py"]
        != digest(Path(__file__).with_name("pixart_terminal_scale.py"))
        or fit["sources"]["pixart_scale_fit.py"] != digest(Path(__file__).with_name("pixart_scale_fit.py"))
    ):
        raise ValueError("Held-out panel, scale fitter or replay code changed")
    record(OUT / "manifest.json", rows, immutable=True)
    if digest(OUT / "manifest.json") != parent["manifest_sha256"]:
        raise ValueError("Expected byte-identical fullpanel FID800 manifest")
    spec = dict(
        fit_design_sha256=digest(FIT / "design.json"),
        parent_preregistration_sha256=digest(peer.OUT / "preregistration.json"),
        manifest_sha256=parent["manifest_sha256"],
        rows=800,
        native_config_sha256=parent["native_config_sha256"],
        native_state_fingerprint=parent["native_state_fingerprint"],
        model_files=parent["model_files"],
        reference_ordered_sha256=parent["reference_ordered_sha256"],
        deletion_groups_sha256=parent["deletion_groups_sha256"],
        scoring=parent["scoring"],
        source_sha256=digest(Path(__file__)),
        gate="Honor the FID100-fit winner and the frozen FID160 promotion. Skip all confirmation rendering if it failed.",
        primary="On each of 800 rows use one original 20-step native realization. The original E4M3 suffix must "
        "reproduce its exact RGB. Replay the chosen E4M3 scales only at final block/call 20. "
        "Compute actual clean FID800 and ten balanced paired delete-group t(9) intervals versus SVD32.",
        secondary="Generate a separate ordinary deployed scale-switched trajectory for each prompt. "
        "Report its FID800 against the same control. Check the first eight deployed trajectories "
        "against a captured intervention on their own realized native prefix.",
        peer="If and only if the FID400-fitted BF16 up update passed the same frozen FID160 gate, replay "
        "it on each very same original activation, giving a shared-prefix scale-vs-up FID800 contrast. "
        "Time both deployed policies and SVD32 on the same prompts in rotated order. No model selection "
        "using peer outcomes or optional reruns. The existing up study separately measures its ordinary FID800.",
        latency="Native 20-step complete generation including terminal device scale copy/restore and PIL, "
        "3 paired warmups then 10 synchronized runs per arm at batch 1. First 13 manifest prompts.",
        data_use="This panel is independent of the 100/400 fitted and shared 160 rerank rows. Reuse as a "
        "cross-method confirmation panel requires a fresh final panel for subsequent winner selection.",
        cache="Generate fresh shared-prefix controls and features. Reuse only matching receipts/checksums of this exact run.",
        promotion="Both paired and ordinary scale FID800 must improve versus SVD32; median deployed time <=1.05x SVD32.",
        budget=dict(
            ordinary_trajectories_without_peer=1634, extra_ordinary_if_peer=13, extra_replays_if_peer=800
        ),
    )
    path = OUT / "preregistration.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("Scale FID800 design changed")
    else:
        if (
            (FIT / "fit_selection.json").exists()
            or (FIT / "selection.json").exists()
            or (OUT / "execution.json").exists()
        ):
            raise ValueError("Scale winner already known before preregistration")
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=spec), immutable=True)
    return rows, labels, spec


def winner():
    design = read(FIT / "design.json")["design"]
    fit, sel = [read(FIT / f) for f in ("fit_selection.json", "selection.json")]
    ckpt = FIT / "frozen_scales.safetensors"
    trials = fit["training"]
    values = [r["fid"] for r in trials] + [sel["rerank_fid"], sel["rerank_baseline_fid"]]
    if (
        sel["design_sha256"] != digest(FIT / "design.json")
        or sel["checkpoint_sha256"] != digest(ckpt)
        or sel["fit_selection_sha256"] != digest(FIT / "fit_selection.json")
        or any(sel[k] != v for k, v in fit.items())
        or (sel["fit_count"], sel["rerank_count"], sel["rerank_metric"])
        != (100, 160, "shared_standalone_FID160")
        or not np.isfinite(values).all()
        or [x["fraction"] for x in trials] != design["budgets"]
    ):
        raise ValueError("Invalid native scale selection provenance")
    i = min(range(len(trials)), key=lambda j: trials[j]["fid"])
    items = load_file(str(ckpt), device="cpu")
    if set(items) != {"original_scales", "logical_scales"} or any(
        x.shape != (1152, 288) or x.dtype != FP8 for x in items.values()
    ):
        raise ValueError("Malformed frozen scale checkpoint")
    original, chosen = items["original_scales"], items["logical_scales"]
    a, b = [x.view(torch.uint8) for x in (original, chosen)]
    changed = int((a != b).sum())
    promoted = sel["rerank_fid"] < sel["rerank_baseline_fid"] - 1.0e-6
    if (
        sel["fit_winner_index"] != i
        or sel["fraction"] != trials[i]["fraction"]
        or sel["run_independent"] != promoted
        or trials[i]["weight"] != sha_tensor(chosen)
        or not trials[0]["weight"] == sha_tensor(original) == design["original_scale_sha256"]
        or (a > 126).any()
        or (b > 126).any()
        or (a.short() - b.short()).abs().max() > 1
        or changed != trials[i]["changed_groups"]
        or (promoted and not changed)
    ):
        raise ValueError("Frozen scale bytes, winner or promotion gate mismatch")
    return sel, items


class InstalledScales(common.InstalledUp):
    """Use the same step-20 hook as the up controller, targeting native wscales."""

    def __init__(self, pipe, original, chosen):
        self.pipe = pipe
        self.target = layer_for(pipe).native.wscales
        if sha_tensor(canonical_scales(pipe)) != sha_tensor(original):
            raise ValueError("Installed native scales differ from registered baseline")
        self.original = pack_scales(original).to(self.target)
        self.chosen = pack_scales(chosen).to(self.target)
        if torch.equal(self.original.view(torch.uint8), self.chosen.view(torch.uint8)):
            raise ValueError("Expected a distinct native scale intervention")


def equivalence(pipe, ctrl, chosen, ev, rows, run):
    path = OUT / "deployment_equivalence.json"
    if path.exists():
        if read(path)["run"] != run or read(path)["checked"] != [r["id"] for r in rows[:8]]:
            raise ValueError("Changed deployment equivalence record")
        return
    for row in rows[:8]:
        captured = []

        def observe(p, model, r, resolution, steps):
            c, image = capture_packed(p, r, steps, resolution)
            captured.append(c)
            return image

        with patch.object(common, "generate_one", observe):
            actual = ctrl.render("ordinary_last_step", row)
        (c,) = captured
        ff, _, latent, decoded, image, _, _ = _forward(pipe, c, chosen, ev)
        for k, t in (("ff", ff), ("x0", latent), ("decoded", decoded)):
            pilot.exact_tensor(k, t, c[k].to(t.device))
        if not np.array_equal(np.asarray(actual), np.asarray(image)):
            raise ValueError("Deployed native-scale RGB differs from paired replay on the same realization")
    record(
        path,
        dict(run=run, checked=[r["id"] for r in rows[:8]], exact=["native FF", "latent", "decoded", "RGB"]),
        immutable=True,
    )


def render_rows(pipe, ctrl, weights, peer_weights, ev, rows, arms, run):
    receipts = []
    for i, row in enumerate(rows):
        paths = [OUT / k / (row["filename"] + ".png") for k in arms]
        receipt = OUT / "rows" / (row["filename"] + ".json")
        identity = dict(
            run=run, id=row["id"], seed=row["seed"], arms=list(arms), original_replay_bit_exact=True
        )
        if receipt.exists():
            item = read(receipt)
            if any(item[k] != v for k, v in identity.items()):
                raise ValueError("Invalid confirmation row")
            if len(paths) == len(item["png_sha256"]) and all(
                p.is_file() and digest(p) == h for p, h in zip(paths, item["png_sha256"])
            ):
                receipts.append(digest(receipt))
                continue
        free = ctrl.render("ordinary_last_step", row) if i % 2 else None
        c, original = capture_packed(pipe, row, 20, 1024)
        replay, _ = replay_scales(pipe, c, weights["original_scales"], ev)
        if not np.array_equal(np.asarray(original), np.asarray(replay)):
            raise ValueError("Original E4M3 replay did not reproduce full native RGB")
        matched, _ = replay_scales(pipe, c, weights["logical_scales"], ev)
        peer_image = None if peer_weights is None else replay_up(pipe, c, peer_weights["logical_up"], ev)[0]
        del c, replay
        if free is None:
            free = ctrl.render("ordinary_last_step", row)
        images = [original, matched, free] if peer_image is None else [original, matched, free, peer_image]
        for path, image in zip(paths, images, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save_png(image, path)
        record(receipt, {**identity, "png_sha256": [digest(p) for p in paths]})
        receipts.append(digest(receipt))
        if (i + 1) % 25 == 0:
            print("SCALE CONFIRM", i + 1, len(rows), flush=True)
    return objhash(receipts)


def benchmark(ctrl, peer_ctrl, rows, run):
    keys = ["original", "ordinary_last_step"] + ([] if peer_ctrl is None else ["ordinary_up"])
    samples = {k: [] for k in keys}
    for i, row in enumerate(rows[:13]):
        for k in timing_order(keys, i):
            target, arm = (peer_ctrl, "ordinary_last_step") if k == "ordinary_up" else (ctrl, k)
            exclusive()
            torch.cuda.synchronize()
            start = time.perf_counter()
            target.render(arm, row)
            torch.cuda.synchronize()
            sec = time.perf_counter() - start
            if not np.isfinite(sec) or sec <= 0:
                raise ValueError("Invalid end-to-end time")
            if i >= 3:
                samples[k].append(dict(id=row["id"], seed=row["seed"], seconds=sec))
    record(
        OUT / "latency.json",
        dict(
            run=run,
            samples=samples,
            warmup=3,
            timed=10,
            batch=1,
            device=torch.cuda.get_device_name(),
            scope="ordinary 20-step native generation including step-20 hook, weight copy/restore and PIL",
            median_seconds={k: median(x["seconds"] for x in s) for k, s in samples.items()},
        ),
        immutable=True,
    )


def execute(rows, labels, spec):
    sel, weights = winner()
    evidence = dict(
        preregistration_sha256=digest(OUT / "preregistration.json"),
        selection_sha256=digest(FIT / "selection.json"),
        checkpoint_sha256=sel["checkpoint_sha256"],
    )
    if not sel["run_independent"]:
        record(
            OUT / "completion.json",
            dict(
                **evidence,
                status="not_advanced",
                rendered_triples=0,
                reason="FID100 fit winner failed the predeclared FID160 threshold.",
                rerank_fid=sel["rerank_fid"],
                rerank_original=sel["rerank_baseline_fid"],
            ),
            immutable=True,
        )
        return
    peer_selection, peer_weights = peer.winner()
    if not peer_selection["run_independent"]:
        peer_weights = None
    arms = SCALE_ARMS + (() if peer_weights is None else ("paired_up",))
    native = read(CONFIG)
    for name, sha in spec["model_files"].items():
        if digest(ROOT / "artifacts/models/pixart" / name) != sha:
            raise ValueError("PixArt model asset changed")
    if any(
        digest(ROOT / "src/blackwell_quant" / name) != sha for name, sha in native["runtime_sha256"].items()
    ):
        raise ValueError("Native runtime changed")
    exclusive()
    if torch.cuda.get_device_capability() != (12, 0) or "5090" not in torch.cuda.get_device_name():
        raise ValueError("Expected RTX 5090/SM120")
    torch.set_num_threads(4)
    cache = encode_manifest("pixart", rows, encoder_override=str(T5))
    packed = pack_scales(weights["logical_scales"]).contiguous()
    export = OUT / "deployed_scales.safetensors"
    if not export.exists():
        temp = export.with_suffix(".tmp")
        save_file({"wscales": packed}, str(temp))
        temp.replace(export)
    if sha_tensor(load_file(str(export), device="cpu")["wscales"]) != sha_tensor(packed):
        raise ValueError("Changed packed-scale export")
    record(
        OUT / "execution.json",
        dict(
            **evidence,
            packed_scales_sha256=digest(export),
            arms=list(arms),
            ordered_embedding_sha256=objhash([digest(cache / (encoder_cache_key(r) + ".pt")) for r in rows]),
            gpu=torch.cuda.get_device_name(),
            peer_selection_sha256=digest(peer.FIT / "selection.json"),
            peer_checkpoint_sha256=peer_selection["checkpoint_sha256"],
            math_settings=dict(
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32
            ),
        ),
        immutable=True,
    )
    run = digest(OUT / "execution.json")
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    ctrl = InstalledScales(pipe, weights["original_scales"], weights["logical_scales"])
    peer_ctrl = (
        None
        if peer_weights is None
        else common.InstalledUp(pipe, peer_weights["original_up"], peer_weights["logical_up"])
    )
    ev = ImageEvaluator(device="cuda", batch_size=8)
    equivalence(pipe, ctrl, weights["logical_scales"], ev, rows, run)
    receipt = render_rows(pipe, ctrl, weights, peer_weights, ev, rows, arms, run)
    mats = {}
    with score_precision():
        for arm in (*arms, "reference"):
            paths = [
                Path(r["reference_image"]) if arm == "reference" else OUT / arm / (r["filename"] + ".png")
                for r in rows
            ]
            mats[arm] = cache_features(
                OUT / "features" / (arm + ".npz"),
                ev,
                rows,
                paths,
                spec["scoring"],
                dict(source=arm, run=run, ordered_receipts_sha256=receipt),
            )
    real = mats["reference"]
    scores = {k: fid_terms(mats[k], real) for k in arms}
    contrasts = {k: paired_estimates(mats[k], mats["original"], real, labels) for k in arms[1:]}
    if peer_weights is not None:
        contrasts["scale_minus_up_on_shared_prefix"] = paired_estimates(
            mats["paired_last_step"], mats["paired_up"], real, labels
        )
    record(
        OUT / "fid.json",
        dict(
            run=run,
            n=len(rows),
            scores=scores,
            contrasts=contrasts,
            ordered_receipts_sha256=receipt,
            feature_sha256={k: digest(OUT / "features" / (k + ".npz")) for k in mats},
        ),
        immutable=True,
    )
    if not (OUT / "latency.json").exists():
        benchmark(ctrl, peer_ctrl, rows, run)
    timings = read(OUT / "latency.json")
    if timings["run"] != run:
        raise ValueError("Changed deployed timing")
    m = timings["median_seconds"]
    ratio = m["ordinary_last_step"] / m["original"]
    improve = all(scores[k]["fid"] < scores["original"]["fid"] for k in SCALE_ARMS[1:])
    record(
        OUT / "completion.json",
        dict(
            **evidence,
            run=run,
            status="measured",
            rendered_triples=len(rows),
            peer_arm=peer_weights is not None,
            fid_sha256=digest(OUT / "fid.json"),
            latency_sha256=digest(OUT / "latency.json"),
            deployment_equivalence_sha256=digest(OUT / "deployment_equivalence.json"),
            candidate_over_svd32_latency=ratio,
            svd32_over_candidate_speedup=1 / ratio,
            scale_over_up_latency=None if peer_ctrl is None else m["ordinary_last_step"] / m["ordinary_up"],
            eligible_for_larger_final=bool(improve and ratio <= 1.05),
        ),
        immutable=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = prepare()
        if not args.prepare:
            execute(*data)
