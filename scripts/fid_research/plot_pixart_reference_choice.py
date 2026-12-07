"""Publish the ordinary FID400 comparison of matched- and large-reference FID100 selection."""
from unittest.mock import patch

import pixart_search_reference_choice as study
import plot_pixart_line as line_chart

PANEL = "pixart_reference_choice400"
TITLE = "PixArt-Σ · matched and fixed-reference FID selection · ordinary FID400"
NAMES = {study.LARGE:"FID pick (2,500 refs)", study.MATCHED:"FID pick (100 refs)",
         study.BASE:"SVD32", study.CENTER:"Grid center"}
STYLES = {study.LARGE:"terminal", study.MATCHED:"gain", study.BASE:"svd", study.CENTER:"local"}


def collect(plot, points, intervals, pending):
    selection = study.OUT / "selection.json"
    done = study.OUT / "confirm/completion.json"
    if not done.is_file():
        missing = done if selection.is_file() else selection
        pending.append(dict(model="pixart", study=study.OUT.name, missing=[plot.rel(missing)]))
        return None
    end = plot.read(done)
    if end["status"] == "not_advanced":
        plot.require(end["n"] == end["new_images"] == 0 and not end.get("scores") and not end.get("timing"),
                     "A closed reference-choice comparison cannot have measured FID or timing")
        return dict(status=end["status"], source=plot.rel(done), sha256=plot.digest(done))
    plot.require(end["status"] == "measured" and selection.is_file(),
                 "Ordinary reference-choice measurements require a frozen search selection")
    spec, panels = study.parent.load()
    with line_chart.archived(), patch.object(study, "record", study.parent.record):
        impl = study.register(spec, panels["fit"])
        selected = study.select(spec, panels, impl)
        end = study.confirm(spec, panels["confirm"], selected)

    rows = panels["confirm"]
    plot.require(end["n"] == end["real_n"] == len(rows) == 400 and end["stage"] == "confirm"
                 and end["manifest"] == spec["panels"]["confirm"]["manifest"]
                 and end["primary"] == study.LARGE+"_minus_"+study.MATCHED,
                 "Reference-choice plot requires the 400-prompt ordinary deployment panel")
    group_hash = study.objhash(study.groups(rows).tolist())
    contrasts = {k:dict(name=study.LARGE+"_minus_"+k, candidate=study.LARGE,
                         primary=k==study.MATCHED, delta=v["full"]["delta"]["fid"],
                         ci=v["intervals"]["fid"]["approximate_t95"], groups=group_hash)
                 for k,v in end["contrasts"].items()}
    sources = {k:dict(path=v["path"], archive=v["sha256"]) for k,v in end["sources"].items()}
    roles = end["roles"]
    names = {k:" = ".join(NAMES[r] for r,a in roles.items() if a==arm) for k,arm in roles.items()}
    stats = dict(reference_sha256=end["reference_sha256"], search_references=selected["real_n"])
    line_chart.emit(plot, end, rows, contrasts, roles, sources, end["physical"], end["timing"],
                    (names, STYLES, stats), end["manifest"], done, selection, PANEL, points, intervals)
    return dict(status=end["status"], source=plot.rel(done), sha256=plot.digest(done),
                selection=plot.rel(selection), selection_sha256=plot.digest(selection), design_sha256=study.DESIGN,
                implementation_sha256=impl, search_winners=selected["winners"], search_scores=selected["scores"],
                search_references=selected["reference_features_sha256"], roles=roles, physical=end["physical"],
                confirm_manifest=end["manifest"], reference_sha256=end["reference_sha256"], sources=end["sources"],
                timing=end["timing"], new_images=end["new_images"], contrasts=contrasts)


def notes(audit):
    if not audit or audit["status"] != "measured":
        return []
    winners = audit["search_winners"]
    pair = audit["contrasts"][study.MATCHED]
    lo, hi = pair["ci"]
    return [f"Using the same six banks of 100 PixArt generations, 2,500 fixed reference images selected "
            f"{winners[study.LARGE]} and 100 matched references selected {winners[study.MATCHED]}. "
            f"On 400 independent prompts the former minus the latter was {pair['delta']:+.4f} FID "
            f"with paired 95% sensitivity interval [{lo:+.4f}, {hi:+.4f}].", ""]
