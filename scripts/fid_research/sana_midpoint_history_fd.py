"""Fit SANA solver history damping on matched latent updates and test on held-out trajectories."""
import argparse
import inspect
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import sana_midpoint_moments as moments
import sana_midpoint_replay as replay
from pixart_last_step_paired2000 import objhash
from pixart_poll_winner import store_result

terminal = replay.terminal
ls = terminal.fit
read, digest, freeze, require = ls.read, ls.digest, ls.freeze, ls.require
OUT = ls.cap.OUT.parent / "midpoint_history_fd_v1"
RUNS = ("native", "native_repeat")
GRID = np.linspace(1., 0., 65)
METRICS = ("fd", "mean", "covariance", "mse")
CAPTURE = "d6ec08558de7edd7aec77a656d86bb67e485bbe50b029828314800ab3e26d43c"


def register():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only study")
    binding = read(ls.OUT / "binding.json")
    capture = read(ls.cap.OUT / "capture.json")
    design = read(ls.cap.OUT / "design.json")
    require(digest(ls.cap.OUT / "capture.json") == binding["capture_sha256"] == CAPTURE
            and binding["ordered_receipts"] == capture["ordered_receipts"]
            and digest(ls.cap.OUT / "design.json") == capture["design_sha256"] == binding["run"],
            "Changed trajectory register")
    ids = binding["fit"] + binding["heldout"]
    by_id = {r["id"]: r for r in read(ls.ROOT / "artifacts/data/calibration.json")}
    rows = [by_id[key] for key in ids]
    require(len(set(ids)) == len(rows) == 16 and len(binding["fit"]) == 8 and objhash(rows) == design["rows_sha256"]
            and binding["fit"] == design["fit"] and binding["heldout"] == design["heldout"], "Wrong data split")
    s = replay.scheduler()
    files = [Path(__file__), Path(replay.__file__), Path(moments.__file__), Path(ls.__file__),
             Path(terminal.__file__), Path(inspect.getfile(moments.gaussian_fd)), Path(inspect.getfile(type(s))),
             replay.SCHEDULER / "scheduler_config.json", ls.OUT / "binding.json", terminal.OUT / "render.json"]
    plan = dict(fit=binding["fit"], heldout=binding["heldout"], capture=CAPTURE,
                sources={str(p.resolve().relative_to(ls.ROOT)): digest(p) for p in files},
                quantized_checkpoint=binding["public"], teacher=binding["teacher"], torch=torch.__version__,
                timesteps=s.timesteps.tolist(), sigmas=s.sigmas.tolist(), grid=GRID.tolist(),
                data="First eight fixed native trajectories for fitting, next eight for one-step diagnostics. Both sets have been used by previous studies. No held-out capture is opened by this study before fit.json.",
                update="On each shared FP32 stock input use each branch's actual x0_i=x_i-sigma_i*v_i and its own prior x0. Compute native, native_repeat and teacher first and midpoint updates. Cross-check both endpoints with unmodified Diffusers for every input. The teacher target uses full midpoint and the same two input states. Only the first native midpoint advances the shared stock path.",
                fit_objectives="Divide each 32D per-token update by signed delta sigma. Separately each step and each native repeat, compute pooled matched MSE or full 32-dimensional population Gaussian squared Frechet distance per channel against the teacher. Minimize arithmetic mean over two native passes. Use 65 grid points including first and midpoint, ties towards stock. Endpoints unchanged. Sufficient moments use the affine update before final FP32 addition rounding.",
                evaluation="Evaluate each frozen k with the FP32 addition used in deployment. Equal prompt, spatial token and step weight. Report both realization scores and their arithmetic mean, individual steps, held-out prompt deletions, jitter and amplitude. No modified trajectory is advanced. No new GPU images.")
    freeze(OUT / "design.json", plan)
    return rows, binding


def merge(records):
    return {k: np.mean([r[k] for r in records], axis=0) for k in records[0]}


def deploy_stats(x, y):
    return {"x": x.mean(0), "xx": x.T @ x / len(x), "y": y.mean(0), "yy": y.T @ y / len(y),
            "mse": np.square(x - y).mean()}


def deploy_score(block):
    mx, my = block["x"], block["y"]
    return moments.gaussian_fd(mx, block["xx"] - np.outer(mx, mx), my, block["yy"] - np.outer(my, my)) | {
        "mse": float(block["mse"])}


def load_split(rows, binding, split, schedules=None):
    require([r["id"] for r in rows] == binding[split], "Unexpected trajectory split")
    all_ids = binding["fit"] + binding["heldout"]
    terminal_receipts = read(terminal.OUT / "render.json")["row_sha256"]
    result = []
    for row in rows:
        index = all_ids.index(row["id"])
        capture_file = ls.cap.OUT / "captures" / (row["filename"] + ".json")
        receipt = read(capture_file)
        require(digest(capture_file) == binding["ordered_receipts"][index]
                and receipt["id"] == row["id"] and receipt["seed"] == row["seed"]
                and receipt["sha256"] == digest(ls.ROOT / receipt["file"]), "Changed captured tensors")
        data = ls.load_row(row, binding)
        term = terminal.OUT / "rows" / (row["filename"] + ".json")
        require(digest(term) == terminal_receipts[index], "Changed independent replay receipt")
        rec = {"id": row["id"], "steps": [], "audit": [], "jitter": [], "deployed": []}
        for fields, deployed, audit in replay.replay(data, row["seed"], read(term), schedules):
            y = fields["teacher"][2]
            stats = {r: moments.sufficient(*fields[r][:2], y) for r in RUNS}
            rec["steps"].append(stats)
            rec["audit"].append(audit)
            # Removing k across all calls only changes the history contribution.
            jitter = {key: np.mean(np.square(fields[RUNS[0]][j] - fields[RUNS[1]][j])) / 2
                      for j, key in enumerate(("first_repeat_half_mse", "history_repeat_half_mse", "stock_repeat_half_mse"))}
            jitter.update(teacher_history_mse=np.mean(np.square(fields["teacher"][1])),
                          teacher_increment_mse=np.mean(np.square(y)))
            rec["jitter"].append(jitter)
            if schedules:
                rec["deployed"].append({r: {name: deploy_stats(x, y) for name, x in deployed[r].items()} for r in RUNS})
        result.append(rec)
    return result


def archive_stats(rows, split):
    arrays = {"ids": np.array([row["id"] for row in rows])}
    for key in rows[0]["steps"][0][RUNS[0]]:
        arrays[key] = np.array([[[step[r][key] for r in RUNS] for step in row["steps"]] for row in rows])
    path = OUT / (split + "_moments.npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == set(arrays) and all(np.array_equal(archive[k], v) for k, v in arrays.items()),
                    "Replayed prompt moment archive differs")
    else:
        with tempfile.NamedTemporaryFile(dir=OUT, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays)
                stream.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return digest(path)


def choose(rows):
    schedules = {"stock": [1.] * 20, "fd": [], "mse": []}
    traces = []
    for i in range(20):
        stats = [merge([row["steps"][i][r] for row in rows]) for r in RUNS]
        choice, trace = moments.fit_step(stats, GRID)
        if i in (0, 19):
            require(all(k == 1 for k in choice.values()), "Endpoints must retain stock")
        for metric, k in choice.items():
            schedules[metric].append(k)
        traces.append(trace)
    return schedules, traces


def fit(rows, binding):
    records = load_split(rows, binding, "fit")
    archive = archive_stats(records, "fit")
    schedules, traces = choose(records)
    result = dict(design=digest(OUT / "design.json"), fit=binding["fit"], fit_moments_sha256=archive,
                  schedules=schedules, grid=GRID.tolist(), losses=traces, prefix={r["id"]:r["audit"] for r in records})
    store_result(OUT / "fit.json", result)
    return records, read(OUT / "fit.json")


def evaluate(records, weights):
    # Each array entry is a single, complete 32-D Gaussian FD, or a paired token MSE.
    score = {}
    for r in RUNS:
        score[r] = {}
        for arm in weights:
            steps = []
            for i, k in enumerate(weights[arm]):
                actual = deploy_score(merge([row["deployed"][i][r][arm] for row in records]))
                affine = moments.score(merge([row["steps"][i][r] for row in records]), k)
                require(all(abs(affine[m] - actual[m]) < 1e-6 for m in METRICS), "Affine approximation differs from FP32 deployment")
                steps.append(actual | {key: affine[key] for key in ("history_rms", "amplitude_rms")})
            score[r][arm] = dict(steps=steps, average=merge(steps))
    avg = {arm: merge([score[r][arm]["average"] for r in RUNS]) for arm in weights}
    return dict(per_realization=score, average=avg,
                jitter_steps=[merge([row["jitter"][i] for row in records]) for i in range(20)])


def holdout(rows, binding, fitrec, fit_result):
    weights = fit_result["schedules"]
    records = load_split(rows, binding, "heldout", weights)
    archive = archive_stats(records, "heldout")
    main = evaluate(records, weights)
    # Refit and score prompt deletions independently; full fit weights stay fixed on every holdout deletion.
    fit_deletes = {row["id"]: choose(fitrec[:j] + fitrec[j+1:])[0] for j, row in enumerate(fitrec)}
    test_deletes = {row["id"]: evaluate(records[:j] + records[j+1:], weights)["average"] for j, row in enumerate(records)}
    per_prompt = {row["id"]: evaluate([row], weights)["average"] for row in records}
    result = dict(design_sha256=digest(OUT / "design.json"), fit_sha256=digest(OUT / "fit.json"),
                  heldout_ids=binding["heldout"], heldout_moments_sha256=archive, **main,
                  heldout_prefix={r["id"]: r["audit"] for r in records}, fit_delete_schedules=fit_deletes,
                  heldout_delete_scores=test_deletes, per_heldout_prompt=per_prompt)
    store_result(OUT / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        rows, binding = register()
        if args.stage != "prepare":
            if args.stage == "evaluate":
                require((OUT / "fit.json").is_file(), "Freeze the fit before heldout evaluation")
            fitrec, frozen = fit(rows[:8], binding)
            if args.stage == "evaluate":
                holdout(rows[8:], binding, fitrec, frozen)
