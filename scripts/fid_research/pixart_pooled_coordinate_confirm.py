"""Measure the FID140 coordinate-search winner on the untouched ordinary FID400 panel."""
import fcntl
from pathlib import Path

import pixart_physical_line_search as line
from pixart_last_step_paired2000 import groups, paired_estimates
from pixart_terminal_gradient import digest, record
from search_fid_features import fid_terms

parent, grid, poll, fd = line.parent, line.grid, line.poll, line.fd
OUT = parent.OUT.parent / "pooled_coordinate_fid_v1"
BASE, CENTER = parent.BASE, parent.CENTER
CANDIDATE, ANCHOR, SECANT = "coordinate", "pooled_anchor", "physical_fd"


def points_for_confirmation(trained, spec):
    pooled = line.read(parent.OUT.parent / "trajectory_pooled_fid_v1/selection.json")
    secant = line.read(fd.OUT / "search/selection.json")
    points = {BASE:[0., 0.], CENTER:spec["center"], ANCHOR:pooled["gains"],
              SECANT:secant["points"][secant["winner"]], CANDIDATE:trained["gains"]}
    if (points[ANCHOR] != [.5, .375] or secant["winner"] != fd.winner(secant["scores"])
            or pooled["selected_physical"] != trained["anchor_physical"]
            or trained["advance"] != (points[CANDIDATE] != points[ANCHOR])
            or trained["advance"] != (trained["fid"] < pooled["fid"])):
        raise ValueError("Coordinate winner or shared FID140 incumbent is inconsistent")
    return points


def confirm(spec, rows, trained):
    folder = OUT / "confirm"
    done = folder / "completion.json"
    points = points_for_confirmation(trained, spec)
    common = dict(stage="confirm", fit=digest(OUT / "fit.json"), design=digest(OUT / "design.json"),
                  manifest=spec["panels"]["confirm"]["manifest"], gains=points[CANDIDATE],
                  selected_physical=trained["selected_physical"])
    if not trained["advance"]:
        poll.store_result(done, dict(**common,status="not_advanced",n=0,new_images=0,
                                     reason="original FID140 anchor retained",physical_alias=ANCHOR))
        return
    embeddings = line.embedding_receipt(rows)
    catalog, ref, refhash, _, peers, prior = line.add_prior_banks("confirm", spec, rows, embeddings)
    weights, aliases, physical = parent.packed_weights(points)
    if (physical[CANDIDATE] != trained["selected_physical"] or physical[ANCHOR] != trained["anchor_physical"]
            or physical[ANCHOR] != prior["physical"][poll.POLL]
            or physical[SECANT] != prior["physical"][poll.EXTRAPOLATED]):
        raise ValueError("A published ordinary control or the fitted physical weights changed")

    roles = [CANDIDATE, ANCHOR, CENTER, BASE, SECANT]
    _, needed = fd.routing(roles, physical, catalog)
    if set(needed) - {CANDIDATE}:
        raise ValueError("A completed ordinary control bank is missing")
    ex = folder / "execution.json"
    record(ex, dict(**common, code=digest(Path(__file__)), physical=physical, points=points,
                    embeddings=embeddings, peers=peers, reference_sha256=refhash, scorer=spec["scorer"],
                    reduction="ordinary", generated=needed), immutable=True)
    run = digest(ex)
    timing = line.timing_from_prior(prior, physical)
    deploy = None
    if (needed or timing is None) and not done.exists():
        parent.runtime()
        deploy = grid.Deployment({a:weights[aliases[a]] for a in points}, mixed=False)
    if needed:
        fresh, meta = grid.measure(folder, rows, needed, run, spec["scorer"], deploy)
        catalog[physical[CANDIDATE]] = fresh[CANDIDATE], folder, CANDIDATE, meta["feature_sha256"][CANDIDATE]
    matrices, sources = {}, {}
    for arm in roles:
        mat, root, name, sha = catalog[physical[arm]]
        matrices[arm] = mat
        sources[arm] = dict(features=str((root/"features"/(name+".npz")).relative_to(parent.ROOT)),
                            physical=physical[arm], feature_sha256=sha)
    scores = {a:fid_terms(m,ref) for a,m in matrices.items()}
    if timing is None:
        distinct = {}
        timed = {a:distinct.setdefault(physical[a],a) for a in roles}
        path = folder / "latency.json"
        if done.exists() and not path.is_file():
            raise ValueError("Missing published ordinary timing")
        secs = grid.benchmark(folder, deploy, rows, list(distinct.values()), run)
        timing = dict(session=run,path=str(path.relative_to(parent.ROOT)),sha256=digest(path),
                      arm=timed,seconds={a:secs[k] for a,k in timed.items()},
                      new_warmup_calls=3*len(distinct),new_timed_calls=10*len(distinct))
    label = groups(rows)
    contrasts = {a:paired_estimates(matrices[CANDIDATE],matrices[a],ref,label) for a in roles[1:]}
    result = dict(**common,status="measured",run=run,n=len(rows),real_n=len(ref),
                  physical=physical,points=points,reference_sha256=refhash,scores=scores,sources=sources,
                  contrasts=contrasts,timing=timing,new_images=len(needed)*len(rows),generated_labels=needed)
    poll.store_result(done,result)
    print("Ordinary coordinate FID400", {k:round(v["fid"],4) for k,v in scores.items()}, flush=True)


def main():
    import pixart_pooled_coordinate as fit

    with (OUT/".confirm.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT/"fit.json").is_file():
            raise ValueError("Complete physical FID140 before ordinary confirmation")
        trained = fit.verify_fit()
        spec, panels = line.load()
        confirm(spec, panels["confirm"], trained)


if __name__ == "__main__":
    main()
