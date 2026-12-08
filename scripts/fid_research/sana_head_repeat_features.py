"""Retrospective repeatability of SANA head effects on matched Inception feature vectors."""
import itertools
import json

import numpy as np

from pixart_fid_kid_panel400 import orders
from pixart_last_step_paired2000 import groups, objhash
from pixart_poll_winner import store_result
from sana_null_value_repeat import confidence
from search_fid_features import digest, fid_terms
from verify_deployment_table import ROOT, checked_path, features

SOURCE = ROOT / "results/sana/public_velocity_fid_v1"
OUT = ROOT / "results/sana/head_repeat_feature_effect_v1"
PASSES = ("search-a", "search-b")
ARMS = ("stock", "static", "late")
PAIRS = (("static", "stock"), ("late", "stock"), ("late", "static"))
TERMS = ("fid", "mean_squared_distance", "covariance_distance")


def read(path):
    return json.loads(path.read_bytes())


def load():
    protocol = read(SOURCE / "protocol.json")
    selection = read(SOURCE / "selection.json")
    checked_path(SOURCE / "protocol.json", selection["protocol"])
    panel = protocol["panel_audit"]["panels"]["search"]
    rows = read(checked_path(panel["manifest"], panel["manifest_sha256"]))
    ids = [r["id"] for r in rows]
    label = groups(rows)
    if len(rows) != len(set(ids)) or len(rows) != 400 or objhash(label.tolist()) != panel["groups_sha256"]:
        raise ValueError("Search rows or deletion groups differ")
    banks, runs, schedules, processes = {}, {}, {}, []
    extractors = set()
    for phase, receipt_hash in zip(PASSES, selection["sessions"], strict=True):
        folder = SOURCE / phase
        receipt = read(checked_path(folder / "completion.json", receipt_hash))
        run = read(checked_path(folder / "execution.json", receipt["run"]))
        observed = receipt["ordinary"]
        schedules[phase] = orders(rows, list(ARMS), "masked-kv/" + phase)
        if (observed["n"] != len(ids) or observed["run"] != receipt["run"]
                or run["cohort"] != panel or run["physical"] != protocol["physical"]
                or run["protocol_sha256"] != selection["protocol"] or run["stage"] != phase
                or run["order_sha256"] != observed["order_sha256"] or objhash(schedules[phase]) != run["order_sha256"]
                or run["scorer"] != protocol["scorer"] or receipt["calls"]["unique_images"] != 3 * len(ids)
                or receipt["calls"]["observed_schedule"] != protocol["schedule"]):
            raise ValueError(f"Different deployment, order or cohort in {phase}")
        processes.append({tuple(p) for p in receipt["calls"]["processes"]})
        banks[phase] = {}
        for arm in (*ARMS, "reference"):
            path = folder / "features" / (arm + ".npz")
            data, extractor = features(checked_path(path, observed["feature_sha256"][arm]), ids)
            extractors.add(extractor)
            banks[phase][arm] = data.astype(np.float64)
        runs[phase] = dict(completion_sha256=receipt_hash, execution_sha256=receipt["run"],
                           feature_sha256=observed["feature_sha256"], scores=observed["scores"],
                           processes=receipt["calls"]["processes"])
    if (len(extractors) != 1 or processes[0] & processes[1] or not all(processes)
            or not np.array_equal(banks[PASSES[0]]["reference"], banks[PASSES[1]]["reference"])):
        raise ValueError("Cross-session scorer, process or reference mismatch")
    return rows, label, banks, runs, schedules, selection


def row_dots(x, y):
    return np.einsum("ij,ij->i", x, y)


def geometry(xa, ya, xb, yb):
    d1, d2 = xa - ya, xb - yb
    norm1, norm2 = row_dots(d1, d1), row_dots(d2, d2)
    cross = row_dots(d1, d2)
    avg_energy = (norm1.mean() + norm2.mean()) / 2
    half_difference = row_dots(d1 - d2, d1 - d2).mean() / 2
    x_repeat, y_repeat = xb - xa, yb - ya
    repeat_x = row_dots(x_repeat, x_repeat).mean() / 2
    repeat_y = row_dots(y_repeat, y_repeat).mean() / 2
    repeat_cross = row_dots(x_repeat, y_repeat).mean()
    np.testing.assert_allclose([cross.mean() + half_difference, repeat_x + repeat_y - repeat_cross],
                               [avg_energy, half_difference], atol=1e-10, rtol=1e-12)
    if avg_energy == 0 or np.any(norm1 * norm2 == 0):
        raise ValueError("Zero head effect, row cosine or normalized inner product undefined")
    return dict(first_energy=norm1.mean(), second_energy=norm2.mean(), average_energy=avg_energy,
                repeat_cross_dot=cross.mean(), cross_fraction=cross.mean() / avg_energy,
                row_cosine_mean=np.mean(cross / np.sqrt(norm1 * norm2)),
                effect_repeat_half_difference=half_difference, candidate_repeat_half_difference=repeat_x,
                comparator_repeat_half_difference=repeat_y, arm_repeat_cross_dot=repeat_cross)


def compute():
    rows, labels, banks, runs, schedules, selection = load()
    contrasts = {f"{a}-minus-{b}": [] for a, b in PAIRS}
    for omitted in [None, *range(10)]:
        keep = slice(None) if omitted is None else labels != omitted
        scores = {p: {a: fid_terms(banks[p][a][keep], banks[p]["reference"][keep]) for a in ARMS} for p in PASSES}
        if omitted is None:
            for p, a in itertools.product(PASSES, ARMS):
                for key in TERMS:
                    np.testing.assert_allclose(scores[p][a][key], runs[p]["scores"][a][key], atol=1e-7, rtol=0)
        for a, b in PAIRS:
            q = geometry(*(banks[p][arm][keep] for p in PASSES for arm in (a, b)))
            for term in TERMS:
                for p in PASSES:
                    q[f"{p}/{term}"] = scores[p][a][term] - scores[p][b][term]
                q["mean/" + term] = (q[f"{PASSES[0]}/{term}"] + q[f"{PASSES[1]}/{term}"]) / 2
            contrasts[f"{a}-minus-{b}"].append(q)
    summary = {}
    for a, b in PAIRS:
        name = f"{a}-minus-{b}"
        full, *deletes = contrasts[name]
        stats = {k: confidence(v, [d[k] for d in deletes]) for k, v in full.items()}
        for phase in (*PASSES, "mean"):
            original = selection["contrast"][f"{phase}/{name}"]
            for k in ("value", "deleted", "t95"):
                np.testing.assert_allclose(stats[f"{phase}/fid"][k], original[k], atol=1e-7, rtol=0)
        before = [[order[r["id"]].index(a) < order[r["id"]].index(b) for r in rows]
                  for order in schedules.values()]
        changed = sum(x != y for x, y in zip(*before, strict=True))
        summary[name] = dict(relative_arm_order_changed=changed, effects=stats)
    return dict(n=len(rows), feature_dimension=2048, arms=list(ARMS), source=str(SOURCE.relative_to(ROOT)),
                protocol_sha256=selection["protocol"], selection_sha256=digest(SOURCE / "selection.json"),
                source_passes=runs, deletion_groups_sha256=objhash(labels.tolist()), contrasts=summary)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    store_result(OUT / "analysis.json", compute())
