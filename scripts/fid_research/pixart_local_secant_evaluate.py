"""Select a local K/V secant update by empirical FID and confirm it on ordinary deployment."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

import numpy as np

import pixart_gain_finite_difference as fd
import pixart_trajectory_gain as parent
import pixart_kv_fid_search as grid
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, paired_estimates
from pixart_terminal_gradient import digest, record
from pixart_trajectory_panel import RADII, load
from search_fid_features import fid_terms

OUT = parent.OUT.parent / "trajectory_local_kv_secant_v1"
CENTER = parent.CENTER
OPTIONS = (CENTER, "local_025", "local_050")
CONTROLS = (CENTER, "full", "finite_difference")


def register(spec):
    path = OUT / "evaluation_protocol.json"
    panel_spec = {k: spec["panels"][k] for k in ("fit", "search", "confirm")}
    if [s["n"] for s in panel_spec.values()] != [40, 100, 400] or RADII != [.25, .5]:
        raise ValueError("Parent sample sizes or radii changed")
    plan = dict(fit_protocol=digest(OUT/"fit_protocol.json"), parent=digest(parent.OUT/"protocol.json"), finite_difference=digest(fd.OUT/"protocol.json"),
        panels=panel_spec, center=spec["center"], radii=RADII, scorer=spec["scorer"],
        gate="Fit consumes the same 40 center generations, training references and feature cotangents. "
             "Require nonzero local gain gradient and a defined positive cosine against the measured physical FID40 "
             "secant strictly greater than the original full STE cosine. The full-STE baseline agreement is zero if its "
             "gradient vanishes. Otherwise both stages record n=0 if the gate closes.",
        search="Fixed native reduction. Evaluate center first, then center minus 0.25 and 0.5 times the local "
               "gradient normalized by its maximum absolute component. Use FP32 gains, then static BF16 up-matrix "
               "packing. Choose the first minimum of matched FID100. Report center, full STE winner and true "
               "FID40 finite-difference winner on the same FID100 prompts against one canonical real feature matrix.",
        confirm="Strict FID100 improvement over center triggers ordinary FID400 on the registered 400 rows. "
                "Record a zero-image outcome otherwise. Compare the frozen update against grid center, full STE "
                "winner and physical FID40 finite-difference winner. Use paired category-balanced deletion groups "
                "and same-round interleaved 3-warmup/10-timed deployment latency per distinct packed checkpoint.",
        reuse="Require equal checkpoint hashes in the same panel, row and seed order, embedding identity, native "
              "reduction mode, PNG, feature provenance, feature archive and canonical reference. Prefer already "
              "measured parent banks, then measured finite-difference banks; generate each remaining checkpoint once.")
    if path.exists():
        if read(path)["design"] != plan:
            raise ValueError("Frozen evaluation protocol changed")
    else:
        if (OUT/"fit.json").exists() or (parent.OUT/"fit/completion.json").exists() or (fd.OUT/"fit/completion.json").exists():
            raise ValueError("Register before FID40 fit outcomes are available")
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=plan), immutable=True)


def bind():
    sources = [Path(__file__), Path(fd.__file__), Path(parent.__file__), Path(grid.__file__),
               Path(__file__).with_name("pixart_trajectory_panel.py"),
               Path(__file__).with_name("pixart_last_step_paired2000.py"), parent.ROOT/"scripts/search_fid_features.py"]
    path = OUT/"evaluation_implementation.json"
    record(path, dict(protocol=digest(OUT/"evaluation_protocol.json"),
                      sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in sources}), immutable=True)
    return digest(path)


def decide(fit):
    g, physical, ste = [np.asarray(fit[k], dtype=np.float64) for k in ("gradient", "physical", "original_ste")]
    if any(v.shape != (2,) or not np.isfinite(v).all() for v in (g, physical, ste)):
        raise ValueError("Expected finite physical K,V vectors")
    a, b = fd.cosine(g, physical), fd.cosine(ste, physical)
    advance = a is not None and a > 0 and a > (0.0 if b is None else b)
    if type(fit["advance"]) is not bool or fit["advance"] != advance:
        raise ValueError("Producer gate differs from the pre-specified cosine comparison")
    return advance


def proposals(center, gradient):
    points = fd.candidate_points(center, gradient)
    return {parent.BASE:points[parent.BASE], CENTER:points[CENTER],
            **{local:points[peer] for local, peer in zip(OPTIONS[1:], fd.OPTIONS[1:], strict=True)}}


def winner(scores):
    losses = [scores[k]["fid"] for k in OPTIONS]
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite search score")
    return OPTIONS[int(np.argmin(losses))]


def peer_banks(stage, spec, rows, embeddings):
    """Verify the parent and finite-difference physical banks, PNG receipts, and public scores."""
    banks, report, available, parent_result = fd.verified_peer(stage, spec, rows, embeddings)
    reference = banks["reference"]
    ref_digest = report["feature_sha256"]["reference"]
    catalog = {h:(banks[a], parent_result.parent, a, report["feature_sha256"][a]) for h,a in available.items()}
    folder = fd.OUT/stage
    search_path = fd.OUT/"search/selection.json"
    fd_path = search_path if stage == "search" else folder/"completion.json"
    result = read(fd_path)
    fit_path = fd.OUT/"fit/completion.json"
    fit = read(fit_path)
    measured_points = fd.candidate_points(spec["center"], fit["fid_secant"]["components"])
    if (fit["run"] != digest(fd.OUT/"fit/execution.json") or fit["points"] != measured_points):
        raise ValueError("Changed finite-difference fit")
    search = read(search_path)
    full = read(parent.OUT/"search/selection.json")
    if (search["fit"] != digest(fit_path) or search["points"] != measured_points or
            search["winner"] != fd.winner(search["scores"]) or search["parent_result"] != digest(parent.OUT/"search/selection.json")):
        raise ValueError("Changed finite-difference FID100 selection")
    controls = {CENTER:spec["center"], "full":full["points"][full["winners"]["full"]],
                "finite_difference":measured_points[search["winner"]]}
    points = dict(measured_points)
    labels = list(fd.OPTIONS)
    if stage == "confirm":
        points.update(secant=controls["finite_difference"], full=controls["full"])
        labels = ["secant", CENTER, "full"]
    _, _, packed = parent.packed_weights(points)
    mapping, needed = fd.routing(labels, packed, available)
    execution = folder/"execution.json"
    fd.measured_source(execution, dict(impl=digest(fd.OUT/"implementation.json"), fit=digest(fit_path),
        selection=digest(search_path) if stage=="confirm" else None, manifest=spec["panels"][stage]["manifest"],
        embeddings=embeddings, physical=packed, parent_result=digest(parent_result),
        parent_execution=digest(parent_result.parent/"execution.json"),
        mapping={k:list(v) for k,v in mapping.items()}, generated=needed, fixed_down=stage=="search"))
    run = digest(execution)
    fd.measured_source(fd_path, dict(run=run, fit=digest(fit_path), parent_result=digest(parent_result),
        n=len(rows), points=points, physical=packed, reference_sha256=ref_digest, new_images=len(rows)*len(needed)))
    if needed:
        fresh, fresh_report = grid.measure(folder, rows, needed, run, spec["scorer"], deployment=None)
        for a in needed:
            catalog[packed[a]] = (fresh[a], folder, a, fresh_report["feature_sha256"][a])
    for a in labels:
        matrix, source_folder, source_arm, archive = catalog[packed[a]]
        src = result["sources"][a]
        expected = dict(dataset=mapping[a][0], arm=source_arm, physical=packed[a], feature_sha256=archive,
                        relative_features=str((source_folder/"features"/(source_arm+".npz")).relative_to(parent.ROOT)))
        score = fid_terms(matrix, reference)
        if (src != expected or score.keys() != result["scores"][a].keys() or
                any(abs(x-result["scores"][a][k])>1e-7 for k,x in score.items())):
            raise ValueError("Finite-difference source or canonical FID changed for "+a)
    return catalog, reference, ref_digest, controls, {k:digest(v) for k,v in
            {"parent":parent_result, "finite_difference":fd_path}.items()}


def evaluate(stage, spec, rows, impl):
    started = time.monotonic()
    fit_path = OUT/"fit.json"
    fit = read(fit_path)
    active = decide(fit)
    if read(fd.OUT/"fit/completion.json")["fid_secant"]["components"] != fit["physical"]:
        raise ValueError("Physical secant source changed")
    fd.measured_source(parent.OUT/"fit/completion.json", {"full_gradient":fit["original_ste"]})
    selection = OUT/"search/selection.json"
    folder = OUT/stage
    done = selection if stage == "search" else folder/"completion.json"
    common = dict(fit=digest(fit_path), impl=impl, stage=stage, manifest=spec["panels"][stage]["manifest"])
    if not active:
        record(done, dict(**common, status="fit_gate_closed", n=0, new_images=0), immutable=True)
        return
    points = proposals(spec["center"], fit["gradient"])
    if stage == "confirm":
        selected = read(selection)
        if (selected["impl"] != impl or selected["fit"] != digest(fit_path) or selected["status"] != "measured" or
                selected["winner"] != winner(selected["scores"]) or
                any(selected["points"][a] != points[a] for a in OPTIONS)):
            raise ValueError("Changed local search selection")
        common["selection"] = digest(selection)
        if selected["winner"] == CENTER:
            record(done, dict(**common, status="center_won_search", n=0, new_images=0), immutable=True)
            return
        points["local"] = points[selected["winner"]]
    parent.runtime()
    embeddings = parent.embeddings(rows)
    catalog, reference, ref_digest, controls, peers = peer_banks(stage, spec, rows, embeddings)
    points.update(controls)
    labels = list(OPTIONS if stage == "search" else ("local", CENTER)) + ["full", "finite_difference"]
    bank, aliases, packed = parent.packed_weights(points)
    available = {h:"existing" for h in catalog}
    _, needed = fd.routing(labels, packed, available)
    ex = folder/"execution.json"
    record(ex, dict(**common, points=points, physical=packed, embeddings=embeddings, peers=peers, generated=needed,
                    ordinary=stage=="confirm", reference_sha256=ref_digest), immutable=True)
    run = digest(ex)
    deploy = None
    if not done.exists() and (needed or stage == "confirm"):
        deploy = grid.Deployment({parent.BASE:bank[parent.BASE], **{a:bank[aliases[a]] for a in labels}}, mixed=False)
    if needed:
        context = (parent.FixedPixArtDown(deploy.native.transformer).enabled()
                   if stage == "search" and deploy is not None else nullcontext())
        with context:
            fresh, receipt = grid.measure(folder, rows, needed, run, spec["scorer"], deploy)
        for a in needed:
            catalog[packed[a]] = (fresh[a], folder, a, receipt["feature_sha256"][a])
    matrices = {a:catalog[packed[a]][0] for a in labels}
    sources = {a:dict(physical=packed[a], feature_sha256=catalog[packed[a]][3],
                      relative_features=str((catalog[packed[a]][1]/"features"/(catalog[packed[a]][2]+".npz")).relative_to(parent.ROOT)))
               for a in labels}
    scores = {a:fid_terms(m, reference) for a,m in matrices.items()}
    result = dict(**common, status="measured", run=run, n=len(rows), points=points, physical=packed, peers=peers,
                  scores=scores, sources=sources, reference_sha256=ref_digest, new_images=len(needed)*len(rows))
    if stage == "search":
        result["winner"] = winner(scores)
        result["gains"] = points[result["winner"]]
    else:
        distinct = {}
        for a in labels:
            distinct.setdefault(packed[a], a)
        if done.exists() and not (folder/"latency.json").is_file():
            raise ValueError("Missing published co-timing receipt")
        times = grid.benchmark(folder, deploy, rows, list(distinct.values()), run)
        result.update(seconds={a:times[distinct[packed[a]]] for a in labels}, latency_sha256=digest(folder/"latency.json"),
                      contrasts={a:paired_estimates(matrices["local"], matrices[a], reference, groups(rows)) for a in CONTROLS})
    if done.exists():
        # The duration belongs to the first completed attempt. Recomputed numeric scores can
        # differ at the last decimal across host BLAS worker counts.
        old = read(done)
        for a in labels:
            if (old["scores"][a].keys() != scores[a].keys() or
                    any(abs(v-old["scores"][a][k])>1e-7 for k,v in scores[a].items())):
                raise ValueError("Published local score differs for "+a)
        for k in ("fit","impl","run","points","sources","peers","reference_sha256","selection","winner","latency_sha256"):
            if old.get(k) != result.get(k):
                raise ValueError("Published evaluation receipt differs at "+k)
    else:
        result["wall_seconds_this_attempt"] = time.monotonic()-started
        record(done, result, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("registration", "search", "confirm"))
    stage = parser.parse_args().stage
    spec, panels = load()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/".evaluation.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        register(spec)
        impl = bind()
        if stage != "registration":
            evaluate(stage, spec, panels[stage], impl)


if __name__ == "__main__":
    main()
