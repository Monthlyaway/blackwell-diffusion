"""Retrospective cross-session transfer of size-dependent PixArt image FID rankings."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from compare_flux_supervisors import read_feature
import pixart_kv_forecast5000 as previous
from pixart_kv_pooled_holdout import ARMS, distinct_panels, read_cohort, verify_result
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid

ROOT, read, sha, require = previous.ROOT, previous.read, previous.digest, previous.require
OUT = previous.pool.PIX / "pixart_multisize_fid_transfer_v1"
SALT = "pixart-multisize-fid-transfer-v1"
REPEATS = 8
PAIRS = previous.PAIRS


def partitions(rows, rep):
    """Rotating category-balanced quarters, nested within a given start and repetition."""
    by_category = defaultdict(list)
    for i, row in enumerate(rows):
        by_category[row["category"]].append(i)
    require(len(by_category) == 10 and set(map(len, by_category.values())) == {len(rows)//10}
            and len(rows) % 40 == 0, "Unexpected source panel balance")
    quarters = [[] for _ in range(4)]
    for group in by_category.values():
        key = lambda i: hashlib.sha256(f'{SALT}/{rep}/{rows[i]["id"]}'.encode()).digest()
        ordered = sorted(group, key=key)
        width = len(ordered)//4
        for j, q in enumerate(quarters):
            q.extend(ordered[j*width:(j+1)*width])
    require(sorted(sum(quarters, [])) == list(range(len(rows))), "Quarter assignment changed")
    for start in range(4):
        prefix = []
        for j in range(3):
            prefix.extend(quarters[(start + j) % 4])
            yield start, j + 1, sorted(prefix)


def measure_panel(rows, bank, full_terms):
    scores, averages = [], {}
    for rep in range(REPEATS):
        for start, count, indices in partitions(rows, rep):
            actual = {arm: fid_terms(bank[arm][indices], bank["reference"][indices])["fid"] for arm in ARMS}
            scores.append(dict(repetition=rep, start=start, quarter_count=count, size=len(indices),
                               ids_sha256=previous.objhash([rows[i]["id"] for i in indices]), fid=actual))
    for n in (len(rows)//4, len(rows)//2, 3*len(rows)//4):
        subset = [s for s in scores if s["size"] == n]
        require(len(subset) == 4*REPEATS, "Wrong number of nested blocks")
        averages[n] = {a: float(np.mean([s["fid"][a] for s in subset])) for a in ARMS}
    averages[len(rows)] = {a: full_terms[a]["fid"] for a in ARMS}
    return dict(averages=averages, replicates=scores)


def predict(by_size, target):
    sizes = np.array(sorted(by_size))
    n = sizes[-1]
    full = by_size[n]
    preds = {"carry": dict(full), "inverse_n_two": {}, "inverse_n_four": {}}
    for arm in ARMS:
        y = np.array([by_size[s][arm] for s in sizes])
        # Equal weight per distinct sample size for the four-point descriptive fit.
        # Scaling the inverse-count axis by n keeps the regression well conditioned.
        beta = np.polyfit(n/sizes, y, 1)
        preds["inverse_n_four"][arm] = float(np.polyval(beta, n/target))
        preds["inverse_n_two"][arm] = float(y[-1] + (1-n/target)*(y[-1] - by_size[n//2][arm]))
    return preds


def compare(prediction, truth):
    ranking = sorted(ARMS, key=prediction.__getitem__)
    best = min(ARMS, key=truth.__getitem__)
    contrasts = {}
    for a, b in PAIRS:
        estimated, actual = prediction[a] - prediction[b], truth[a] - truth[b]
        contrasts[a+"_minus_"+b] = dict(estimate=estimated, actual=actual,
            absolute_error=abs(actual-estimated), sign_correct=bool(np.sign(actual) == np.sign(estimated)))
    return dict(predicted_fid=prediction, rank=ranking, actual_best=best, selected_fid=truth[ranking[0]],
                regret=truth[ranking[0]] - truth[best], contrasts=contrasts,
                correctly_ranked_pairs=sum(v["sign_correct"] for v in contrasts.values()),
                contrast_mae=float(np.mean([v["absolute_error"] for v in contrasts.values()])),
                absolute_fid_mae=float(np.mean([abs(prediction[a]-truth[a]) for a in ARMS])))


def read_final(rows, scorer):
    end = read(previous.FINAL/"completion.json")
    score = read(previous.FINAL/"confirmation.json")
    require(end["status"] == "measured" and end["n"] == score["n"] == len(rows) == 5000
            and end["confirmation_sha256"] == sha(previous.FINAL/"confirmation.json")
            and end["selection_sha256"] == score["selection_sha256"] == sha(previous.FINAL/"selection.json")
            and end["run"] == score["run"] == sha(previous.FINAL/"execution.json")
            and end["protocol_sha256"] == sha(previous.FINAL/"protocol.json")
            and score["roles"] == previous.ROLES, "Final deployment receipts do not match")
    bank, real_hashes = {}, []
    for key in ("reference", *ARMS):
        bank[key], meta = read_feature(previous.FINAL/"ordinary/features"/(key+".npz"), rows,
            score["feature_sha256"][key], dict(scorer, source=key, run=end["run"],
            ordered_receipts_sha256=score["ordered_receipts_sha256"]))
        require(bank[key].shape == (5000,2048) and bank[key].dtype == np.float32 and np.isfinite(bank[key]).all()
                and len(meta["image_hashes"]) == 5000, "Wrong final feature bank")
        if key == "reference":
            real_hashes = meta["image_hashes"]
    final_scores = {a: gaussian_fid(bank[a], bank["reference"]) for a in ARMS}
    require(all(abs(final_scores[a] - score["scores"][a]["fid"]) < 1e-7 for a in ARMS),
            "Recomputed final image FID changed")
    return final_scores, real_hashes


def measure():
    source, _ = previous.bound_sources()
    require(sha(previous.PARENT) == "c59e334e15b030c7988432055dc9833d72e19fd79488230061de47b6ba76d653",
            "Different development panel identity")
    cohorts = ((previous.TRAJ, previous.TRAJ/"confirm.json", previous.TRAJ/"confirm/completion.json", "grid_center"),
               (previous.GRID, previous.GRID/"confirm800.json", previous.GRID/"confirmation.json", previous.HALF))
    files = [Path(__file__), Path(previous.__file__), Path(previous.pool.__file__), previous.PARENT,
             previous.MANIFEST, *[previous.FINAL/(s+".json") for s in ("execution","protocol","selection","confirmation","completion")]]
    tables, rows, hashes, actual = {}, {}, {}, {}
    for folder, manifest, report, physical in cohorts:
        r, bank, images, full = read_cohort(folder/"confirm", manifest, read(report), source["scorer"], physical, False)
        n = len(r)
        rows[str(n)], hashes[n] = r, images["reference"]
        actual[n] = {a: full[a]["fid"] for a in ARMS}
        tables[n] = measure_panel(r, bank, full)
        files.extend([manifest, report, folder/"confirm/execution.json"])
    rows["5000"] = read(previous.MANIFEST)
    distinct_panels(rows)
    all_rows = sum(rows.values(), [])
    require(len({r["seed"] for r in all_rows}) == len(all_rows), "Duplicate seed across panels")
    actual[5000], hashes[5000] = read_final(rows["5000"], source["scorer"])
    all_hashes = sum(hashes.values(), [])
    require(len(set(all_hashes)) == len(all_rows) == len(all_hashes), "Duplicate reference images")
    comparisons = {}
    for n, data in tables.items():
        for target in (1200 - n, 5000):
            preds = predict(data["averages"], target)
            results = {k: compare(v, actual[target]) for k, v in preds.items()}
            # Refit each rotation/repetition's three nested subpanels plus full panel.
            # These overlapping allocations describe sensitivity to the subsampling recipe.
            winner_counts = {k: Counter() for k in preds}
            for rep in range(REPEATS):
                for start in range(4):
                    nested = {s["size"]:s["fid"] for s in data["replicates"]
                              if (s["repetition"],s["start"]) == (rep,start)}
                    nested[n] = actual[n]
                    for k,v in predict(nested, target).items():
                        winner_counts[k][min(ARMS, key=v.__getitem__)] += 1
            comparisons[f"{n}_to_{target}"] = dict(methods=results, nested_winner_counts=winner_counts)
    return dict(scope="Retrospective, three previously scored fixed physical PixArt deployments; 400 and 800 "
                "are disjoint measured generation sessions. The 5000-image endpoint is reused. Nested "
                "resamples and the three contrasts are dependent; no inferential tests or new image generation.",
                protocol=dict(salt=SALT, repeats=REPEATS, arms=list(ARMS), tie_order=list(ARMS),
                  estimator="Ordinary matched clean image FID, both real and generated panels subset together. "
                  "Within each MJHQ category sort SHA256(salt/repetition/id) and partition into four equal quarters. "
                  "Start at each quarter and cumulate one, two and three consecutive quarters circularly. "
                  "Mean FID at each size averages the 32 balanced blocks. Fit per arm and target separately. "
                  "Carry uses full source FID. Two-point uses source n/2 and n. Four-point OLS uses n/4, n/2, "
                  "3n/4 and n with equal size weights. Both linear models evaluate at finite target 1/N. "
                  "Per-allocation winner counts include individual balanced blocks to assess stability.",
                  scorer=source["scorer"], settings=source["settings"], files_sha256={str(p.relative_to(ROOT)):sha(p) for p in files}),
                actual=actual, source_panels=tables, transfers=comparisons)


if __name__ == "__main__":
    require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"))
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Use single-thread CPU evaluation")
    result = json.loads(json.dumps(measure(), allow_nan=False))
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/"result.json"
    if path.exists():
        verify_result(read(path), result)
    else:
        atomic_write_text(path, json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:{m:[v["rank"][0],v["regret"],v["correctly_ranked_pairs"],v["contrast_mae"]]
                         for m,v in s["methods"].items()} for k,s in result["transfers"].items()},indent=2))
