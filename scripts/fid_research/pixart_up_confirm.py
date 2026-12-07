"""Verify a frozen PixArt last-step rank32 up matrix on the 320 remaining search400 prompts.

Prepare the panel on CPU before the fit winner exists. Full GPU evaluation uses
one ordinary native prefix for each primary pair and an independently executed
ordinary last-step policy for the secondary comparison. search400 already
contributed to static-bias development results.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
from pathlib import Path
from statistics import median
import time
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load_file
from scipy.stats import t
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import (
    ROOT,
    embedding_provenance,
    encoder_cache_key,
    generate_one,
    load_pipeline,
    replace_layers,
)
from confirm_pixart_terminal import policy, timing_order
from pixart_bias_search import score_precision
from pixart_last_step_fit import CONFIG, LAYER, STATE, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_packed import capture_packed, layer_for
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from search_gains import record
from single_image_io import atomic_save_png

BASE = ROOT / "results/pixart"
FIT = BASE / "terminal_up_fid_v1"
OLD = BASE / "last_step_replay_v2"
OUT = BASE / "terminal_up_confirm"
PANELS = ROOT / "results/fid_protocol"
ARMS = ("original", "paired_last_step", "ordinary_last_step")


def group_labels(rows):
    labels = np.full(len(rows), -1, dtype=int)
    for category in sorted({r["category"] for r in rows}):
        positions = [i for i, row in enumerate(rows) if row["category"] == category]
        positions.sort(
            key=lambda i: hashlib.sha256(("pixart-terminal-up-confirm320/" + rows[i]["id"]).encode()).digest()
        )
        for j, i in enumerate(positions):
            labels[i] = j % 8
    if set(Counter(labels).values()) != {40} or set(labels) != set(range(8)):
        raise ValueError("Expected eight balanced 40-row deletion groups")
    return labels


def prepare():
    parent = read(FIT / "design.json")
    if FIT.name == "terminal_up_kid_v1":
        kid = parent["design"]
        parent = read(BASE / "terminal_up_fid_v1/design.json")
        if (kid["matched_fid_design_sha256"] != digest(BASE / "terminal_up_fid_v1/design.json")
                or any(kid[k] != parent[k] for k in ("fit_ids", "rerank_ids"))):
            raise ValueError("KID and FID supervisors do not use identical native captures")
    prior = read(OLD / "independent/design.json")
    source = read(CONFIG)
    panel = PANELS / "search400.json"
    anchor = PANELS / "anchor1000.json"
    registry = read(PANELS / "protocol.json")["panels"]
    if (
        registry["search400"] != {"n": 400, "sha256": digest(panel)}
        or prior["dataset_sha256"] != digest(panel)
        or registry["anchor1000"] != {"n": 1000, "sha256": digest(anchor)}
        or parent["parent"] != digest(OLD / "design.json")
        or parent["layer"] != LAYER
        or parent["rank"] != 32
        or read(OLD / "design.json")["source_sha256"] != digest(CONFIG)
        or source["model"] != "pixart"
        or source["execution_kind"] != "native"
        or source["backend"] != "native"
        or (source["resolution"], source["denoising_steps"], source["batch_size"]) != (1024, 20, 1)
    ):
        raise ValueError("Fit study, native model or source panels changed")
    all_rows, anchors = load_manifest(panel), load_manifest(anchor)
    removed = set(prior["row_ids"])
    fit_ids, rank_ids = set(parent["fit_ids"]), set(parent["rerank_ids"])
    all_ids = {r["id"] for r in all_rows}
    anchor_ids = {r["id"] for r in anchors}
    rows = [row for row in all_rows if row["id"] not in removed]
    if (
        len(rows) != 320
        or len(removed) != 80
        or not removed <= all_ids
        or len(all_rows) != len(all_ids)
        or len(fit_ids) != 40
        or len(rank_ids) != 40
        or fit_ids & rank_ids
        or not (fit_ids | rank_ids) <= anchor_ids
        or all_ids & anchor_ids
        or {lexical(r["prompt"]) for r in all_rows} & {lexical(r["prompt"]) for r in anchors}
        or len({lexical(r["prompt"]) for r in rows}) != 320
        or sorted(Counter(r["category"] for r in rows).values()) != [32] * 10
    ):
        raise ValueError("Invalid or overlapping 40/40/320 prompt sets")
    assets = read(ROOT / "artifacts/data/image_assets.json")["files"][0]
    if digest(Path(assets["path"])) != assets["sha256"]:
        raise ValueError("Historical MJHQ archive checksum changed")
    references, embeddings = [], []
    with ZipFile(assets["path"]) as archive:
        for row in rows:
            path = Path(row["reference_image"])
            name = row["filename"]
            if (
                Path(name).name != name
                or row["id"] != "mjhq:" + name
                or path.read_bytes() != archive.read(row["category"] + "/" + name + ".jpg")
            ):
                raise ValueError(f"Invalid MJHQ reference for {name}")
            references.append(digest(path))
            embeddings.append(digest(ROOT / "artifacts/embeddings/pixart" / (encoder_cache_key(row) + ".pt")))
    labels = group_labels(rows)
    record(OUT / "manifest.json", rows, immutable=True)
    spec = dict(
        model="PixArt-Sigma",
        native_parent_sha256=digest(CONFIG),
        native_state_fingerprint=source["state_fingerprint"],
        fit_design_sha256=digest(FIT / "design.json"),
        source_search400_sha256=digest(panel),
        excluded_independent80_sha256=digest(OLD / "independent/design.json"),
        manifest_sha256=digest(OUT / "manifest.json"),
        rows=320,
        category_counts=dict(sorted(Counter(r["category"] for r in rows).items())),
        groups=8,
        deletion_labels_sha256=objhash(labels.tolist()),
        ordered_reference_sha256=objhash(references),
        ordered_embedding_sha256=objhash(embeddings),
        reference_archive_sha256=assets["sha256"],
        encoder=source["encoder_provenance"]["sha256"],
        scoring=policy(),
        resolution=1024,
        steps=20,
        guidance_scale=4.5,
        batch=1,
        advance=f"Honor the immutable {FIT.name} fit/rerank decision. Require a physically distinct BF16 packed up update for promotion.",
        primary="Full FID320 of the frozen last-step up minus original, with the same realized first 19 native steps and final FF input. Every zero-change suffix must reproduce ordinary native output and RGB.",
        secondary="Full FID320 of a separately generated ordinary native trajectory with a step-20 up switch minus the same ordinary control. Reuses prompt and seed; native reductions rerun independently. No subsequent selection.",
        uncertainty="Per contrast, eight stratified paired delete-groups of 40, each deleting four rows per category simultaneously from candidate, original and reference. t(7), conditional on native realizations.",
        timing="Ordinary complete native control vs deployed last-step policy. Same first 13 prompts of this 320-row subset, alternating arm order; three warmups and ten synchronized measurements per arm.",
        data_use="Developmental confirmation. All 320 rows contributed to prior static-bias FID400. They are disjoint from current fit/rerank and prior independent80. A fresh independent panel is required for a final claim.",
    )
    path = OUT / "preregistration.json"
    if path.exists():
        if read(path)["design"] != spec:
            raise ValueError("Registered terminal-up confirmation differs")
    else:
        if (FIT / "selection.json").exists():
            raise ValueError("A new prospective registration requires an unfrozen fit")
        record(
            path,
            dict(registered_utc=datetime.now(timezone.utc).isoformat(), selection_existed=False, design=spec),
            immutable=True,
        )
    return rows, labels, spec


def winner():
    sel = read(FIT / "selection.json")
    path = FIT / "frozen_up.safetensors"
    if sel["design_sha256"] != digest(FIT / "design.json") or sel["checkpoint_sha256"] != digest(path):
        raise ValueError("Changed selected up checkpoint")
    items = load_file(str(path), device="cpu")
    if set(items) != {"logical_up", "original_up"} or any(
        x.dtype != torch.bfloat16 or x.shape != (1152, 32) or not torch.isfinite(x).all()
        for x in items.values()
    ):
        raise ValueError("Unexpected up weights")
    trials = sel["training"]
    if FIT.name == "terminal_up_kid_v1":
        objective = "kid_delta"
        lower = sel["rerank_kid_delta"] < -1.e-12
    else:
        objective = "fid"
        lower = sel["rerank_fid"] < sel["rerank_baseline_fid"] - 1.e-6
    i = min(range(len(trials)), key=lambda j: trials[j][objective])
    advance = bool(lower and sum(x < 0 for x in sel["fold_deltas"]) >= 3)
    if (
        sel["fit_winner_index"] != i
        or len(sel["fold_deltas"]) != 4
        or advance != sel["run_independent"]
        or trials[i]["weight"] != sha_tensor(items["logical_up"])
        or trials[0]["weight"] != sha_tensor(items["original_up"])
        or (advance and torch.equal(items["logical_up"], items["original_up"]))
    ):
        raise ValueError("Frozen search decision, promotion or tensor mismatch")
    return sel, items


class InstalledUp:
    def __init__(self, pipe, original, chosen):
        from pixart_terminal_up import canonical_up, pack_up

        self.pipe = pipe
        self.target = layer_for(pipe).native.proj_up
        if not torch.equal(canonical_up(pipe), original):
            raise ValueError("Live native up differs from fitted original")
        self.original = pack_up(original).to(self.target)
        self.chosen = pack_up(chosen).to(self.target)
        if torch.equal(self.original, self.chosen) or not torch.equal(self.target, self.original):
            raise ValueError("Unexpected physical up alias")

    @torch.no_grad()
    def render(self, arm, row):
        if arm == "original":
            return generate_one(self.pipe, "pixart", row, 1024, 20)
        if arm != "ordinary_last_step":
            raise ValueError("Unknown ordinary up arm")
        calls = 0

        def switch(_module, _args):
            nonlocal calls
            calls += 1
            if calls == 20:
                self.target.copy_(self.chosen)

        try:
            with self.pipe.transformer.register_forward_pre_hook(switch):
                image = generate_one(self.pipe, "pixart", row, 1024, 20)
            if calls != 20:
                raise ValueError(f"Observed {calls} transformer calls")
            return image
        finally:
            self.target.copy_(self.original)


def paths(row):
    name = row["filename"]
    return [OUT / k / (name + ".png") for k in ARMS], OUT / "rows" / (name + ".json")


def complete(row, run):
    images, path = paths(row)
    if not path.exists():
        return False
    entry = read(path)
    if (entry["run"], entry["id"], entry["seed"], entry["original_replay_bit_exact"]) != (
        run,
        row["id"],
        row["seed"],
        True,
    ):
        raise ValueError(f"Invalid published up intervention for {row['filename']}")
    return all(p.is_file() and digest(p) == h for p, h in zip(images, entry["png_sha256"], strict=True))


def render_rows(pipe, control, weights, rows, run, evaluator):
    from pixart_terminal_up import replay_up

    for i, row in enumerate(rows):
        if complete(row, run):
            continue
        # Alternate the two ordinary trajectory calls; the captured branch supplies the paired intervention.
        free = control.render("ordinary_last_step", row) if i % 2 else None
        cap, original = capture_packed(pipe, row, 20, 1024)
        replay = replay_up(pipe, cap, weights["original_up"], evaluator)[0]
        if not np.array_equal(np.asarray(replay), np.asarray(original)):
            raise ValueError("Original up replay differs from full native RGB")
        matched = replay_up(pipe, cap, weights["logical_up"], evaluator)[0]
        del cap, replay
        if free is None:
            free = control.render("ordinary_last_step", row)
        imgs, receipt = paths(row)
        for path, image in zip(imgs, (original, matched, free), strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save_png(image, path)
        record(
            receipt,
            dict(
                run=run,
                id=row["id"],
                seed=row["seed"],
                original_replay_bit_exact=True,
                png_sha256=[digest(p) for p in imgs],
            ),
        )
        if (i + 1) % 25 == 0:
            print("UP CONFIRM", i + 1, "/", len(rows), flush=True)


def score(rows, labels, run, spec, evaluator):
    if not all(complete(row, run) for row in rows):
        raise ValueError("Incomplete 320 triple panel")
    receipt = objhash([digest(paths(row)[1]) for row in rows])
    matrices = {}
    feature_hashes = {}
    with score_precision():
        for k in (*ARMS, "reference"):
            images = [
                Path(r["reference_image"]) if k == "reference" else OUT / k / (r["filename"] + ".png")
                for r in rows
            ]
            path = OUT / "features" / (k + ".npz")
            matrices[k] = cache_features(
                path,
                evaluator,
                rows,
                images,
                spec["scoring"],
                dict(source=k, run=run, ordered_receipts_sha256=receipt),
            )
            feature_hashes[k] = digest(path)
    scores = {k: fid_terms(matrices[k], matrices["reference"]) for k in ARMS}
    deleted = {k: [] for k in ARMS}
    for g in range(8):
        keep = labels != g
        real = matrices["reference"][keep]
        for k in ARMS:
            deleted[k].append(fid_terms(matrices[k][keep], real)["fid"])
    contrasts = {}
    for k in ARMS[1:]:
        center = scores[k]["fid"] - scores["original"]["fid"]
        v = np.subtract(deleted[k], deleted["original"])
        se = float(np.sqrt(7 / 8 * np.square(v - v.mean()).sum()))
        width = float(t.ppf(0.975, 7) * se)
        contrasts[k + "_minus_original"] = dict(
            delta_fid=center,
            delete_group_delta=v.tolist(),
            se=se,
            approximate_t95=[center - width, center + width],
        )
    record(
        OUT / "fid.json",
        dict(
            run=run,
            n=len(rows),
            scores=scores,
            feature_sha256=feature_hashes,
            contrasts=contrasts,
            groups=8,
            ordered_receipts_sha256=receipt,
            developmental_search400_reuse=True,
        ),
        immutable=True,
    )


def benchmark(control, rows, run):
    ks = ["original", "ordinary_last_step"]
    samples = {k: [] for k in ks}
    for i, row in enumerate(rows[:13]):
        for k in timing_order(ks, i):
            exclusive()
            torch.cuda.synchronize()
            start = time.perf_counter()
            control.render(k, row)
            torch.cuda.synchronize()
            sec = time.perf_counter() - start
            if not np.isfinite(sec) or sec <= 0:
                raise ValueError("Invalid deployed latency")
            if i >= 3:
                samples[k].append(dict(id=row["id"], seed=row["seed"], seconds=sec))
    record(
        OUT / "latency.json",
        dict(
            run=run,
            scope="20-step ordinary native including hook installation, physical up copy+restore and PIL",
            warmup=3,
            timed=10,
            batch=1,
            device=torch.cuda.get_device_name(),
            samples=samples,
            median_seconds={k: median(v["seconds"] for v in s) for k, s in samples.items()},
        ),
        immutable=True,
    )


def execute(rows, labels, spec):
    sel, weights = winner()
    base = dict(
        preregistration_sha256=digest(OUT / "preregistration.json"),
        selection_sha256=digest(FIT / "selection.json"),
        checkpoint_sha256=sel["checkpoint_sha256"],
        fit_design_sha256=sel["design_sha256"],
    )
    if not sel["run_independent"]:
        record(
            OUT / "completion.json", dict(**base, status="not_advanced", rendered_triples=0), immutable=True
        )
        return
    native = read(CONFIG)
    if (
        embedding_provenance("pixart") != native["encoder_provenance"]
        or state_fingerprint(STATE) != native["state_fingerprint"]
        or any(digest(ROOT / "src/blackwell_quant" / p) != h for p, h in native["runtime_sha256"].items())
    ):
        raise ValueError("Native model, runtime, or text encoder changed")
    files = [
        "pixart_up_confirm.py",
        "pixart_terminal_up.py",
        "pixart_terminal_packed.py",
        "pixart_last_step_paired2000.py",
    ]
    code = {k: digest(Path(__file__).with_name(k)) for k in files}
    if any(code[k] != v for k, v in read(FIT / "design.json")["source"].items() if k in code):
        raise ValueError("Up replay differs from the fit")
    exclusive()
    if "5090" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("Require RTX 5090 SM120")
    record(
        OUT / "execution.json",
        dict(
            **base,
            code=code,
            device=torch.cuda.get_device_name(),
            generation_tf32=dict(
                matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32
            ),
        ),
        immutable=True,
    )
    run = digest(OUT / "execution.json")
    torch.set_num_threads(4)
    pipe = load_pipeline("pixart")
    replace_layers(pipe.transformer, STATE, "native")
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    ctrl = InstalledUp(pipe, weights["original_up"], weights["logical_up"])
    ev = ImageEvaluator(device="cuda", batch_size=8)
    render_rows(pipe, ctrl, weights, rows, run, ev)
    score(rows, labels, run, spec, ev)
    lp = OUT / "latency.json"
    if not lp.exists():
        benchmark(ctrl, rows, run)
    elif read(lp)["run"] != run:
        raise ValueError("Changed timing provenance")
    record(
        OUT / "completion.json",
        dict(
            **base,
            run=run,
            status="measured",
            rendered_triples=len(rows),
            fid_sha256=digest(OUT / "fid.json"),
            latency_sha256=digest(lp),
        ),
        immutable=True,
    )


def main():
    global FIT, OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supervisor", choices=("fid", "kid"), default="fid")
    p.add_argument(
        "--prepare", action="store_true", help="CPU registration of the held-out development subset"
    )
    a = p.parse_args()
    if a.supervisor == "kid":
        FIT = BASE / "terminal_up_kid_v1"
        OUT = BASE / "terminal_up_kid_confirm"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, labels, spec = prepare()
        if a.prepare:
            print(
                "Registered",
                len(rows),
                "developmental rows in eight stratified groups. Previous static FID400 reused these rows.",
            )
        else:
            execute(rows, labels, spec)


if __name__ == "__main__":
    main()
