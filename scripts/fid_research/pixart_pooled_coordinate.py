"""Choose the K gain at V=.375 using physical native FID on 140 generated and 2,500 real images."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

import pixart_pooled_physical_fid as pool
from audit_next_round_data import lexical
from pixart_terminal_gradient import digest, load_tensors, record, save_tensors

parent, grid, line, data = pool.parent, pool.grid, pool.line, pool.data
read = pool.read
OUT = parent.OUT.parent / "pooled_coordinate_fid_v1"
DESIGN = "a7fe9dbb3818ce65ed5cf38d5f6b0cd63d57df8234359dc6ec22b062389b67ce"
BASE, CENTER, ANCHOR = parent.BASE, parent.CENTER, "v_anchor"
LOW, HIGH, FAR_LOW, FAR_HIGH = "k_lower", "k_higher", "k_lower_pattern", "k_higher_pattern"
POINTS = {BASE:[0.,0.], CENTER:[.5,.5], ANCHOR:[.5,.375], LOW:[.375,.375],
          HIGH:[.625,.375], FAR_LOW:[.25,.375], FAR_HIGH:[.75,.375]}
FIELD = "fid140_real2500"


def choose_neighbors(scores):
    order = (ANCHOR, LOW, HIGH)
    if set(scores) != set(order) or not np.isfinite([scores[a] for a in order]).all():
        raise ValueError("Expected three finite measured FID140 values")
    winner = min(order, key=scores.__getitem__)
    return winner, {ANCHOR:None, LOW:FAR_LOW, HIGH:FAR_HIGH}[winner]


def choose_pattern(winner, previous_fid, pattern_label, pattern_fid):
    if ((winner,pattern_label) not in ((LOW,FAR_LOW),(HIGH,FAR_HIGH))
            or not np.isfinite([previous_fid,pattern_fid]).all()):
        raise ValueError("Continuation must follow the measured improving neighbor")
    return pattern_label if pattern_fid < previous_fid else winner


def weights():
    banks, aliases, physical = parent.packed_weights(POINTS)
    if set(aliases) != set(aliases.values()) or len(set(physical.values())) != len(POINTS):
        raise ValueError("Frozen physical coordinate points must be distinct")
    return banks, physical


def register():
    path = OUT/"design.json"
    plan = read(path)
    if digest(path) != DESIGN or any(digest(parent.ROOT/p) != h for p,h in plan["sources"].items()):
        raise ValueError("The FID140 coordinate plan or its measured starting inputs changed")
    parent_impl = parent.implementation()
    pooled_impl = pool.bind()
    previous = read(pool.OUT/"selection.json")
    _, physical = weights()
    if (previous["implementation"] != pooled_impl or previous["gains"] != POINTS[ANCHOR]
            or physical[ANCHOR] != previous["selected_physical"]
            or physical[CENTER] != previous["physical"][CENTER]):
        raise ValueError("Pooled winner and coordinate center use different physical gains")
    # These training measurements predate this plan. Only the anchor has an existing
    # bank at the frozen coordinate gains; confirm this on the actual packed tensors.
    archives = [parent.OUT/"search/selection.json", pool.fd.OUT/"search/selection.json",
                pool.fd.OUT/"fit/completion.json", pool.poll.OUT/"search/selection.json",
                OUT.parent/"gradient_group_fid_v1/fit.json", line.OUT/"fit/execution.json"]
    prior_hashes = {h for p in archives for h in read(p)["physical"].values()}
    if any(physical[a] in prior_hashes for a in (LOW,HIGH,FAR_LOW,FAR_HIGH)):
        raise ValueError("A proposed coordinate aliases an already measured checkpoint")
    archive_ids = {str(p.relative_to(parent.ROOT)):digest(p) for p in archives}
    modules = [Path(__file__), Path(pool.__file__), Path(line.__file__), Path(grid.__file__),
               Path(data.__file__), parent.ROOT/"scripts/search_fid_features.py"]
    impl = OUT/"implementation.json"
    record(impl, dict(design=DESIGN, parent=parent_impl, pooled=pooled_impl, physical=physical,
                      prior_training_sources=archive_ids, packed_points=POINTS, native_state=read(parent.CONFIG)["state_fingerprint"],
                      sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in modules}), immutable=True)
    return digest(impl)


def inputs():
    spec = read(parent.OUT/"protocol.json")["spec"]
    panels = {}
    for part in ("fit","search"):
        path = parent.OUT/(part+".json")
        rows = read(path)
        if (digest(path) != spec["panels"][part]["manifest"] or len(rows) != spec["panels"][part]["n"]
                or line.objhash([digest(Path(r["reference_image"])) for r in rows]) != spec["panels"][part]["images"]):
            raise ValueError("Coordinate training IDs or matched images changed")
        panels[part] = rows
    rows = panels["fit"] + panels["search"]
    if (len(panels["fit"])!=40 or len(panels["search"])!=100 or len({r["id"] for r in rows})!=140
            or len({lexical(r["prompt"]) for r in rows}) != 140):
        raise ValueError("Expected 140 distinct fit and search prompts")
    # The pooled reader checks its reference against these rows. Its optional extra exclusion set
    # is empty here, so coordinate training never opens an ordinary confirmation image or score.
    anchor = pool.select(spec, dict(panels,confirm=[]), digest(pool.OUT/"implementation.json"))
    real = data.training_reference(rows)
    if (anchor["gains"] != POINTS[ANCHOR] or data.array_sha(real) != anchor["real_features"]
            or anchor["ordered_ids_and_seeds"] != line.objhash([[r["id"],r["seed"]] for r in rows])):
        raise ValueError("Coordinate training differs from the measured pooled objective")
    return spec, rows, real, anchor


def measure_phase(folder, arms, rows, real, physical, scorer, run, previous, runtime, *, replay):
    marker = folder/"scores.json"
    execution = folder/"execution.json"
    if replay and not (marker.is_file() and execution.is_file()):
        raise ValueError("Missing completed FID140 coordinate phase")
    first = read(execution)["first_started_utc"] if execution.exists() else datetime.now(timezone.utc).isoformat()
    record(execution, dict(run=run, first_started_utc=first, arms=arms, previous=previous,
                           physical={a:physical[a] for a in arms}), immutable=True)
    session = digest(execution)
    start = time.monotonic()
    if marker.exists():
        banks, raw = grid.measure(folder,rows,arms,session,scorer,deployment=None)
    else:
        deployment, control = runtime()
        with control.enabled():
            banks, raw = grid.measure(folder,rows,arms,session,scorer,deployment)
    fit = {physical[a]:banks[a][:40] for a in arms}
    query = {physical[a]:banks[a][40:] for a in arms}
    scores, _ = pool.scored_points(arms, physical, fit, query, real)
    sources = {}
    for arm in arms:
        archive = folder/"features"/(arm+".npz")
        if digest(archive) != raw["feature_sha256"][arm] or data.array_sha(banks[arm]) != scores[arm]["pooled_features_sha256"]:
            raise ValueError("Coordinate feature archive differs from generated training rows")
        sources[arm] = dict(physical=physical[arm], archive=str(archive.relative_to(parent.ROOT)),
                            archive_sha256=raw["feature_sha256"][arm], rows_dir=str((folder/"rows").relative_to(parent.ROOT)),
                            ordered_receipts_sha256=raw["ordered_receipts_sha256"], row_order_sha256=raw["order_sha256"],
                            subset_features_sha256=dict(fit=data.array_sha(fit[physical[arm]]),
                                                        search=data.array_sha(query[physical[arm]])))
    if marker.exists():
        times = read(marker)["timing"]
    else:
        times = dict(wall_seconds_this_attempt=time.monotonic()-start,
                     first_to_completion_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(first)).total_seconds())
    detail = dict(run=session, arms=arms, n=len(rows), real_n=len(real), scores=scores, sources=sources,
                  new_images=len(rows)*len(arms), timing=times, matched_reference_archive=raw["feature_sha256"]["reference"])
    pool.poll.store_result(marker, detail)
    return read(marker)


def fit(*, replay=False):
    marker = OUT/"fit.json"
    if replay and not (marker.is_file() and (OUT/"implementation.json").is_file()):
        raise ValueError("Complete coordinate training before verifying the deployed winner")
    replay = replay or marker.is_file()
    start = time.monotonic()
    impl = register()
    spec, rows, real, anchor = inputs()
    banks, physical = weights()
    key = anchor["winner"]
    scores = {ANCHOR:{k:v for k,v in anchor["scores"][key].items() if k!="fid100_matched"}}
    sources = {ANCHOR:anchor["sources"][key]}
    manifests = anchor["manifests"]
    execution = OUT/"fit/execution.json"
    if replay and not execution.is_file():
        raise ValueError("Missing completed coordinate execution")
    identity = dict(implementation=impl, design=DESIGN, pooled_selection=digest(pool.OUT/"selection.json"),
                    fixed_down=True, settings=spec["settings"], scorer=spec["scorer"], manifests=manifests,
                    ordered_rows=[dict(id=r["id"],filename=r["filename"],seed=r["seed"],split=r["split"]) for r in rows],
                    embeddings=line.embedding_receipt(rows), real_features=anchor["real_features"], physical=physical)
    record(execution,identity,immutable=True)
    run = digest(execution)
    deployment = None
    control = None

    def runtime():
        nonlocal deployment,control
        if replay:
            raise ValueError("A frozen training measurement is missing")
        if deployment is None:
            parent.runtime()
            deployment = grid.Deployment(banks, mixed=False)
            control = parent.FixedPixArtDown(deployment.native.transformer)
        return deployment, control

    phases = {}
    def query(phase, arms, previous):
        folder = OUT/"fit"/phase
        result = measure_phase(folder, arms, rows, real, physical, spec["scorer"], run, previous, runtime, replay=replay)
        scores.update(result["scores"])
        sources.update(result["sources"])
        phases[phase] = dict(scores_sha256=digest(folder/"scores.json"), new_images=result["new_images"],
                             timing=result["timing"])

    query("neighbors", [LOW,HIGH], digest(pool.OUT/"selection.json"))
    values = {a:s[FIELD] for a,s in scores.items()}
    winner, pattern = choose_neighbors(values)
    steps = [dict(phase="neighbors", before=ANCHOR, candidates=[LOW,HIGH], after=winner, decision_scores=values)]
    if pattern is not None:
        query("pattern", [pattern], phases["neighbors"]["scores_sha256"])
        prior = winner
        winner = choose_pattern(prior,scores[prior][FIELD],pattern,scores[pattern][FIELD])
        steps.append(dict(phase="pattern", before=prior, candidates=[pattern], after=winner,
                          decision_scores={a:scores[a][FIELD] for a in (prior,pattern)}))
    frozen = OUT/"fit/winner_packed.pt"
    if not frozen.exists():
        if replay:
            raise ValueError("Missing frozen coordinate winner")
        save_tensors(frozen,banks[winner])
    tensors = load_tensors(frozen)
    if (set(tensors) != set(grid.KV) or any(not torch.equal(v,banks[winner][k]) for k,v in tensors.items())
            or line.objhash({n:line.sha_tensor(v) for n,v in tensors.items()}) != physical[winner]):
        raise ValueError("Exported native coordinate weights differ from FID140 selection")
    duration = read(marker)["wall_seconds_this_attempt"] if replay else time.monotonic()-start
    summary = dict(impl=impl,run=run,design=DESIGN,phase_receipts=phases,n=len(rows),fit_n=len(rows),real_n=len(real),
                   n40=40,n100=100,manifests=manifests,real_features=anchor["real_features"],
                   ordered_ids_and_seeds=anchor["ordered_ids_and_seeds"],sources=sources,physical=physical,scores=scores,
                   steps=steps,winner=winner,gains=POINTS[winner],fid=scores[winner][FIELD],advance=winner!=ANCHOR,
                   anchor_physical=physical[ANCHOR],selected_physical=physical[winner],new_images=sum(p["new_images"] for p in phases.values()),
                   reused_images=len(rows),native_base=str(parent.STATE.relative_to(parent.ROOT)),
                   base_fingerprint=read(parent.CONFIG)["state_fingerprint"],packed_weights=str(frozen.relative_to(parent.ROOT)),
                   packed_sha256=digest(frozen),wall_seconds_this_attempt=duration)
    pool.poll.store_result(marker,summary)
    print("Coordinate FID140", {a:r[FIELD] for a,r in scores.items()}, "selected",POINTS[winner],flush=True)
    return read(marker)


def verify_fit():
    return fit(replay=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register","fit"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "register":
            print(register(),flush=True)
        else:
            fit()
