"""Publish PixArt FID140 coordinate and reference-choice comparisons from completed runs."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import pixart_pooled_coordinate as fit
import pixart_pooled_coordinate_confirm as panel
import pixart_pooled_coordinate_final5000 as coord
import pixart_reference_final5000 as ref
import plot_pixart_line as line_chart
import plot_pixart_reference_choice as ref_chart

ORDINARY = "pixart_coordinate400"
COORD_FINAL = "pixart_coordinate5000"
REF_FINAL = "pixart_reference_choice5000"
TITLES = {ORDINARY:"PixArt-Σ · physical FID140 coordinate search · ordinary FID400",
          COORD_FINAL:"PixArt-Σ · physical FID140 coordinate search · final MJHQ5000",
          REF_FINAL:"PixArt-Σ · matched and fixed-reference FID selection · final MJHQ5000"}
COORD_NAMES = {panel.CANDIDATE:"FID140 coordinate", panel.ANCHOR:"FID140 anchor",
               panel.CENTER:"Grid center", panel.BASE:"SVD32", panel.SECANT:"FID secant"}
NAMES = {ORDINARY:COORD_NAMES, COORD_FINAL:COORD_NAMES, REF_FINAL:ref_chart.NAMES}
COORD_STYLES = {panel.CANDIDATE:"terminal", panel.ANCHOR:"local", panel.CENTER:"gain",
                panel.BASE:"svd", panel.SECANT:"stable"}


@contextmanager
def archived():
    with line_chart.archived(), ExitStack() as stack:
        for module in (fit, fit.pool, panel, coord, ref, ref.choice):
            stack.enter_context(patch.object(module, "record", panel.parent.record))
        stack.enter_context(patch.object(fit, "save_tensors", panel.line.save_tensors))
        yield


def emit_measurement(plot, protocol, rows, report, scores_path, selection_path, ordered, sources, primary,
                     deltas, timing, group_hash, points, intervals):
    """Combine physical aliases while preserving every paired control contrast."""
    candidate, *controls = ordered
    physical = report["physical"]
    n = 400 if protocol == ORDINARY else 5000
    plot.require(len(rows) == report["n"] == n and set(ordered) == set(physical) == set(report["scores"])
                 == set(sources) == set(timing["arm"]) == set(timing["seconds"]) and set(controls) == set(deltas),
                 "Incomplete PixArt FID panel or role bindings")
    clock = plot.ROOT / timing["path"]
    plot.require(plot.digest(clock) == timing["sha256"], "Changed PixArt deployment timing archive")
    raw = plot.read(clock)
    timed = list(raw["samples"])
    panel.grid.validate_timing(raw, timed, rows, timing["session"], panel.grid.timing_order(rows,timed))
    representatives = {}
    roles = {k:representatives.setdefault(physical[k],k) for k in ordered}
    names = {}
    for role, rep in roles.items():
        plot.require(sources[role] == sources[rep] and report["scores"][role] == report["scores"][rep]
                     and plot.digest(plot.ROOT/sources[role]["path"]) == sources[role]["archive"],
                     "Missing or inconsistent scored archive for physical PixArt weights")
        names[role] = " = ".join(NAMES[protocol][k] for k,a in roles.items() if a == rep)
    labels = {}
    for control in controls:
        delta, ci = deltas[control]
        expected = report["scores"][candidate]["fid"] - report["scores"][control]["fid"]
        plot.require(abs(delta-expected) <= 1e-7 and len(ci)==2 and np.isfinite([*ci,delta]).all()
                     and ci[0] <= delta <= ci[1], "Invalid paired PixArt FID contrast")
        labels[control] = dict(name=candidate+"_minus_"+control, candidate=candidate, primary=control==primary,
                               delta=delta, ci=ci, groups=group_hash)
    reference = report["reference_sha256"] if protocol==ORDINARY else report["reference"]["archive"]
    scope = timing.get("scope") or ("reused timing session" if timing.get("reused") else "ordinary joint timing session")
    styles = ref_chart.STYLES if protocol==REF_FINAL else COORD_STYLES
    line_chart.emit(plot, report, rows, labels, roles, sources, physical, dict(timing,scope=scope),
                    (names,styles,dict(reference_sha256=reference)), report["manifest"], scores_path,
                    selection_path, protocol, points, intervals)
    return dict(status="measured", n=n, new_images=report["new_images"], physical=physical, roles=roles,
                fid={k:v["fid"] for k,v in report["scores"].items()}, reference_sha256=reference,
                sources=sources, timing=timing, contrasts=labels, source=plot.rel(scores_path),
                sha256=plot.digest(scores_path), selection=plot.rel(selection_path),
                selection_sha256=plot.digest(selection_path))


def closed(plot, protocol, end, done, selection, rejected):
    plot.require(end["status"]=="not_advanced" and end["n"]==end["new_images"]==0
                 and not end.get("scores") and not end.get("timing"), "Unexpected measurements in closed PixArt gate")
    item = dict(model="pixart", study=protocol, status=end["status"], n=0, new_images=0, source=plot.rel(done),
                sha256=plot.digest(done), selection=plot.rel(selection), selection_sha256=plot.digest(selection))
    rejected.append(item)
    return item


def ordinary(plot, done, selection, points, intervals, rejected):
    trained = fit.verify_fit()
    spec, panels = panel.parent.load()
    rows = panels["confirm"]
    panel.confirm(spec,rows,trained)
    end = plot.read(done)
    plot.require(end["fit"]==plot.digest(selection) and end["manifest"]==spec["panels"]["confirm"]["manifest"],
                 "Changed PixArt FID140 training or ordinary holdout")
    if not trained["advance"]:
        return closed(plot, ORDINARY, end, done, selection, rejected)
    plot.require(end["status"]=="measured" and end["real_n"]==400, "Incomplete ordinary coordinate holdout")
    sources = {k:dict(path=v["features"],archive=v["feature_sha256"]) for k,v in end["sources"].items()}
    deltas = {k:(v["full"]["delta"]["fid"],v["intervals"]["fid"]["approximate_t95"]) for k,v in end["contrasts"].items()}
    return emit_measurement(plot,ORDINARY,rows,end,done,selection,[panel.CANDIDATE,*coord.CONTROLS],sources,
                            panel.ANCHOR,deltas,end["timing"],fit.line.objhash(panel.groups(rows).tolist()),points,intervals)


def verified_final_scores(plot, metrics, plan, rows, report, path, ordered):
    """Recompute full and delete-group Gaussians against the authenticated final reference."""
    labels = panel.groups(rows)
    group_hash = fit.line.objhash(labels.tolist())
    plot.require(len(rows)==report["n"]==5000 and len(set(labels))==10 and
                 report["manifest"]==plan["final_manifest_sha256"] and group_hash==plan["labels_sha256"]==report["labels"],
                 "Mismatched PixArt FID5000 sample or deletion groups")
    sources = report["sources"]
    by_hash = {}
    def matrix(source):
        sha = source["archive"]
        archive = plot.ROOT/source["path"]
        if sha not in by_hash:
            x,_ = ref.read_feature(archive,rows,sha,plan["scorer"])
            plot.require(x.dtype==np.float32 and x.shape==(len(rows),2048) and np.isfinite(x).all(),
                         "Invalid PixArt final feature matrix")
            by_hash[sha] = x
        else:
            plot.require(plot.digest(archive)==sha, "Changed aliased PixArt final archive")
        return by_hash[sha]
    real = matrix(report["reference"])
    matrices = {k:matrix(sources[k]) for k in ordered}
    key = "/".join(("pixart-coordinate-final-v1",plot.digest(Path(ref.peer.previous.__file__)),group_hash,
                    report["reference"]["archive"],*(k+"="+sources[k]["archive"] for k in ordered)))
    if key not in metrics.values:
        unique = {sources[k]["archive"]:v for k,v in matrices.items()}
        curve = []
        for subset in [slice(None),*(labels!=j for j in range(10))]:
            scores = ref.peer.previous.gaussian_scores(unique,real,subset)
            curve.append({k:scores[sources[k]["archive"]] for k in ordered})
        metrics.values[key] = curve
    curve = metrics.values[key]
    candidate, primary, *rest = ordered
    contrasts = {}
    for k in [primary,*rest]:
        result = ref.line.contrast([v[candidate] for v in curve],[v[k] for v in curve])
        contrasts[k] = dict(result,candidate=candidate,control=k,primary=k==primary)
    panel.poll.store_result(path,dict(report,scores=curve[0],deleted_scores=curve[1:],contrasts=contrasts))
    return group_hash


def terminal(plot, metrics, protocol, module, ordered, done, selection, points, intervals, rejected):
    decision = module.select(module.register())
    if not decision["advance"]:
        return closed(plot, protocol, plot.read(done), done, selection, rejected)
    root = done.parent
    path = root/"confirmation.json"
    plot.require(path.is_file() and (root/"execution.json").is_file(), "Missing PixArt final execution or FID report")
    module.evaluate(decision)
    end, report = plot.read(done), plot.read(path)
    plan,_,_,rows = ref.peer.register()
    plot.require(end["status"]=="measured" and end["n"]==report["n"] and end["new_images"]==report["new_images"]
                 and end["confirmation"]==plot.digest(path) and end["selection"]==report["selection"]==plot.digest(selection)
                 and end["timing"]==report["timing"]["sha256"] and end["run"]==report["run"]==plot.digest(root/"execution.json"),
                 "Mismatched completed PixArt final selection, score or timing")
    groups = verified_final_scores(plot,metrics,plan,rows,report,path,ordered)
    deltas = {k:(v["delta"],v["approximate_t95"]) for k,v in report["contrasts"].items()}
    return emit_measurement(plot,protocol,rows,report,path,selection,ordered,report["sources"],ordered[1],
                            deltas,report["timing"],groups,points,intervals)


def collect(plot, metrics, points, intervals, pending, rejected):
    audit = {}
    for protocol, module, ordered, done, selection in (
            (ORDINARY,None,None,panel.OUT/"confirm/completion.json",fit.OUT/"fit.json"),
            (COORD_FINAL,coord,coord.FINAL,coord.OUT/"completion.json",coord.OUT/"selection.json"),
            (REF_FINAL,ref,ref.ROLES,ref.OUT/"completion.json",ref.OUT/"selection.json")):
        if not done.is_file():
            missing = plot.rel(done if selection.is_file() else selection)
            pending.append(dict(model="pixart",study=protocol,missing=[missing]))
            audit[protocol] = dict(status="pending",missing=missing)
            continue
        plot.require(selection.is_file(), "Completed PixArt comparison has no frozen selection")
        with archived():
            if protocol==ORDINARY:
                result = ordinary(plot,done,selection,points,intervals,rejected)
            else:
                result = terminal(plot,metrics,protocol,module,ordered,done,selection,points,intervals,rejected)
        audit[protocol] = result
    return audit


def notes(audit):
    out = []
    for protocol, result in audit.items():
        if result["status"] == "pending":
            continue
        if result["status"] == "not_advanced":
            out.extend([f"{TITLES[protocol]} closed at its registered gate and generated zero evaluation images.", ""])
            continue
        primary = next(v for v in result["contrasts"].values() if v["primary"])
        winner = primary["candidate"]
        control = panel.ANCHOR if protocol!=REF_FINAL else ref.MATCHED
        lo, hi = primary["ci"]
        out.extend([f"{NAMES[protocol][winner]} measured {result['fid'][winner]:.4f} FID on {result['n']:,} prompts "
                    f"at {result['timing']['seconds'][winner]:.3f} s/image. Against {NAMES[protocol][control]}, "
                    f"the paired FID difference was {primary['delta']:+.4f} with a 95% delete-group sensitivity "
                    f"interval of [{lo:+.4f}, {hi:+.4f}].", ""])
    return out
