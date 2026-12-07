"""Advance the frozen block-wise V update only when actual held-out FID improves."""
import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path

import numpy as np

import pixart_group_v_fit as fit
import pixart_kv_fid_search as grid
import pixart_physical_line_search as line
import pixart_poll_winner as poll
import pixart_trajectory_gain as parent
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, paired_estimates
from pixart_terminal_gradient import digest, record
from pixart_trajectory_panel import load
from search_fid_features import fid_terms


def register():
    files = [Path(__file__), Path(line.__file__), Path(poll.__file__), Path(grid.__file__)]
    path = fit.OUT / "panel_implementation.json"
    record(path, dict(design=digest(fit.OUT / "design.json"), fit_impl=fit.register(),
                      files={str(p.relative_to(parent.ROOT)): digest(p) for p in
                             (f.resolve() for f in files)}), immutable=True)
    return digest(path)


def fit_decision(info, spec):
    scores = info["scores"]
    order = (fit.ANCHOR, fit.DOWN, fit.UP)
    if set(scores) != set(order) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Expected three measured FID40 values")
    best = min(order, key=scores.__getitem__)
    if (info["winner"] != best or info["advance"] != (best != fit.ANCHOR)
            or info["manifest"] != spec["panels"]["fit"]["manifest"]
            or (info["fit_n"], info["real_n"], info["new_images"]) != (40, 2500, 80)
            or info["impl"] != digest(fit.OUT / "implementation.json")
            or info["run"] != digest(fit.OUT / "fit/execution.json")):
        raise ValueError("Group fit differs from the frozen three-arm FID40 comparison")
    return best


def select(scores, challenger):
    values = [scores[k]["fid"] for k in (fit.ANCHOR, challenger)]
    if not np.isfinite(values).all():
        raise ValueError("Incomplete group FID100 comparison")
    return challenger if values[1] < values[0] else fit.ANCHOR


def evaluate(stage, spec, rows, impl, trained, candidate):
    folder = fit.OUT / stage
    selection = fit.OUT / "search/selection.json"
    out = selection if stage == "search" else folder / "completion.json"
    common = dict(stage=stage, impl=impl, fit=digest(fit.OUT / "fit.json"),
                  manifest=spec["panels"][stage]["manifest"],
                  selection=digest(selection) if stage == "confirm" else None,
                  fit_candidate=candidate)
    if candidate == fit.ANCHOR or (stage == "confirm" and not read(selection)["advance"]):
        receipt = dict(**common, status="not_advanced", advance=False, n=0, new_images=0,
                       reason="no strict improvement at FID40" if candidate == fit.ANCHOR
                       else "no strict improvement at FID100")
        poll.store_result(out, receipt)
        return

    weights, all_hashes, _ = fit.weights()
    if all_hashes != trained["physical"]:
        raise ValueError("Group fit and evaluation use different packed weights")
    roles = ([fit.ANCHOR, candidate] if stage == "search" else
             [candidate, fit.ANCHOR, fit.CENTER, fit.BASE])
    if stage == "confirm":
        saved = read(selection)
        if (saved["fit"] != common["fit"] or saved["impl"] != impl
                or saved["winner"] != select(saved["scores"], candidate) or saved["winner"] != candidate
                or saved["selected_physical"] != all_hashes[candidate]):
            raise ValueError("The confirmed arm must be the strict FID100 winner")

    physical = {k: all_hashes[k] for k in roles}
    embeddings = line.embedding_receipt(rows)
    catalog, real, ref_sha, _, peers, prior = line.add_prior_banks(stage, spec, rows, embeddings)
    if stage == "search" and prior["physical"][poll.POLL] != physical[fit.ANCHOR]:
        raise ValueError("The matched FID100 archive must include the actual V=.375 endpoint")
    needed = []
    known = set(catalog)
    for arm, signature in physical.items():
        if signature not in known:
            needed.append(arm)
            known.add(signature)
    allowed = {candidate} if stage == "search" else {candidate, fit.ANCHOR}
    if not set(needed) <= allowed:
        raise ValueError("A required common control bank is missing")

    ex = folder / "execution.json"
    record(ex, dict(**common, reduction="fixed" if stage == "search" else "ordinary",
                    embeddings=embeddings, physical=physical, generated=needed, peers=peers,
                    scorer=spec["scorer"], reference_sha256=ref_sha), immutable=True)
    run = digest(ex)
    deploy = None
    if (needed or stage == "confirm") and not out.exists():
        parent.runtime()
        deploy = grid.Deployment({a:weights[a] for a in dict.fromkeys([fit.BASE, *roles])}, mixed=False)
    if needed:
        context = (parent.FixedPixArtDown(deploy.native.transformer).enabled()
                   if deploy is not None and stage == "search" else nullcontext())
        with context:
            banks, meta = grid.measure(folder, rows, needed, run, spec["scorer"], deploy)
        if not np.array_equal(banks["reference"], real):
            raise ValueError("New and reused banks have different matched reference features")
        for arm in needed:
            catalog[physical[arm]] = banks[arm], folder, arm, meta["feature_sha256"][arm]
    matrices, sources = {}, {}
    for arm, signature in physical.items():
        matrix, origin, label, archive = catalog[signature]
        matrices[arm] = matrix
        sources[arm] = dict(physical=signature, feature_sha256=archive,
                            features=str((origin / "features" / (label + ".npz")).relative_to(parent.ROOT)))
    scores = {arm:fid_terms(matrix, real) for arm,matrix in matrices.items()}
    report = dict(**common, run=run, status="measured", n=len(rows), real_n=len(real),
                  scores=scores, sources=sources, physical=physical, reference_sha256=ref_sha,
                  new_images=len(rows)*len(needed), generated_labels=needed)
    if stage == "search":
        winner = select(scores, candidate)
        report.update(winner=winner, selected_physical=physical[winner], advance=winner==candidate,
                      delta_to_anchor=scores[candidate]["fid"]-scores[fit.ANCHOR]["fid"])
    else:
        reps = {}
        timed = {a:reps.setdefault(h, a) for a,h in physical.items()}
        path = folder / "latency.json"
        if out.exists() and not path.exists():
            raise ValueError("Missing ordinary FID400 timing session")
        seconds = grid.benchmark(folder, deploy, rows, list(reps.values()), run)
        timing = dict(session=run, path=str(path.relative_to(parent.ROOT)), sha256=digest(path),
                      arm=timed, seconds={a:seconds[k] for a,k in timed.items()},
                      new_warmup_calls=3*len(reps), new_timed_calls=10*len(reps))
        labels = groups(rows)
        contrasts = {k:paired_estimates(matrices[candidate], matrices[k], real, labels)
                     for k in (fit.ANCHOR, fit.CENTER, fit.BASE)}
        report.update(winner=candidate, selected_physical=physical[candidate], timing=timing,
                      contrasts=contrasts)
    poll.store_result(out, report)
    print(f"Group V {stage}: {[(k, round(v['fid'], 4)) for k,v in scores.items()]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["register", "search", "confirm"])
    stage = parser.parse_args().stage
    with (fit.OUT / ".panels.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        impl = register()
        if stage == "register":
            return
        spec, panels = load()
        trained = read(fit.OUT / "fit.json")
        candidate = fit_decision(trained, spec)
        if stage == "confirm":
            if not (fit.OUT / "search/selection.json").exists():
                raise ValueError("Complete group search before ordinary confirmation")
            evaluate("search", spec, panels["search"], impl, trained, candidate)
        evaluate(stage, spec, panels[stage], impl, trained, candidate)


if __name__ == "__main__":
    main()
