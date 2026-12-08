"""Promote one FID-selected SANA midpoint schedule to the common 5000-image panel."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import math
from pathlib import Path

import numpy as np
import torch

import sana_midpoint_image_fid as midpoint
import sana_public_velocity_final5000 as final
from atomic_metadata import atomic_write_text
from sana_masked_kv_final5000 import estimates


ROOT = midpoint.ROOT
OUT = midpoint.OUT.parent / "midpoint_history_final5000_v1"
PARENT = "2ccbdfe6bd5733d153439ad0d89d9edb6c838f43ca7610abfb80b4453ac58980"
COMMON_SOURCE = "4afdc272a11c18daa1e1647e6ab89d09a00ad2d6895dcc85f23e145c8a28b916"
read, digest, freeze, require, objhash = midpoint.read, midpoint.digest, midpoint.freeze, midpoint.require, midpoint.objhash


def prepare():
    parent = midpoint.OUT / "protocol.json"
    source = final.OUT / "protocol.json"
    require(digest(parent) == PARENT and digest(source) == COMMON_SOURCE, "Changed midpoint or common-panel registration")
    spec, base = read(parent), read(source)
    donor_path = final.archived.public.OUT / "protocol.json"
    donor = read(donor_path)
    require(digest(donor_path) == base["stock_protocol_sha256"]
            and spec["stock_transformer"] == base["physical"]["released"]
            and spec["scorer"] == base["scorer"] == donor["scorer"]
            and spec["wheel"] == base["wheel"] and spec["settings"] == base["settings"]
            and spec["tf32"] == base["gen_tf32"] and spec["native_projections"] == 160,
            "Different release, scorer, sampling settings or precision")
    for path, sha in spec["source_sha256"].items():
        require(digest(ROOT/path) == sha, "Midpoint implementation differs: " + path)
    rows = final.final_rows()
    panel = base["panel"]
    groups = midpoint.study.groups(rows)
    require(digest(ROOT/panel["manifest"]) == panel["manifest_sha256"] == donor["manifest_sha256"]
            and objhash(rows) == panel["ordered_rows_sha256"] == donor["ordered_rows_sha256"]
            and base["reference_sha256"] == panel["references_sha256"] == donor["reference_sha256"]
            and objhash(groups.tolist()) == base["group_assignments_sha256"] == donor["group_assignments_sha256"]
            and all(sorted(Counter(r["category"] for r, g in zip(rows, groups) if g == i).values()) == [50]*10 for i in range(10)),
            "Unmatched final prompts, JPEG registration or paired groups")
    require(spec["confirm"]["exclusions"][panel["manifest"]] == panel["manifest_sha256"],
            "Independent midpoint development split omitted the final-panel exclusion")
    final_keys = midpoint.head.panels.identities(rows, [])
    for phase, path in (("search", midpoint.SEARCH), ("confirm", midpoint.CONFIRM)):
        require(digest(path) == spec[phase]["manifest_sha256"], "Changed development manifest")
        midpoint.head.panels.no_overlap(final_keys, midpoint.head.panels.identities(read(path), []), phase + "-final")

    plan = {key:base[key] for key in ("panel", "reference_sha256", "group_assignments_sha256", "common_protocol_sha256",
                                     "stock_protocol_sha256", "stock_decision_sha256", "physical", "settings", "gen_tf32",
                                     "gpu", "wheel", "scorer")}
    files = [Path(__file__), Path(final.__file__), Path(final.archived.__file__), Path(estimates.__code__.co_filename),
             Path(final.validate_timing.__code__.co_filename), Path(final.gaussian_scores.__code__.co_filename)]
    plan.update(parent_protocol_sha256=PARENT, common_source_protocol_sha256=COMMON_SOURCE,
                schedules=spec["schedules"], timesteps=spec["timesteps"], sigmas=spec["sigmas"],
                source_sha256={str(path.relative_to(ROOT)):digest(path) for path in files},
                eligibility="Global repeated-search winner differs from stock, independent native winner FID400 minus stock < 0 and native winner/stock median seconds <= 1.05. Exact ties in search prefer stock, fd, mse.",
                quantity="At most one deployment and 5000 additional ordinary generated images, selected before any final outcome access. A closed gate allocates zero images and zero timing calls.",
                quality="Reuse verified original-wheel stock images and real features from public_bias_final5000_v1 on the identical 5000 ordered prompts and seeds. Report ordinary full-panel FIDs, candidate minus stock and ten paired balanced deletions with t(9) interval. Quality arms run in separate sessions.",
                timing="New interleaved 3 warmups plus 10 synchronized timed images per deployment, one release transformer with two resident schedulers, cached embedding through PIL, both arms use the parent observer-free timing path.")
    if not (OUT/"protocol.json").exists():
        require(not any((midpoint.OUT/k).exists() for k in ("search-a", "search-b", "selection.json", "confirm"))
                and not any((OUT/k).exists() for k in ("decision.json", "ordinary", "execution.json", "completion.json")),
                "Register the final protocol before midpoint search generation")
    freeze(OUT/"protocol.json", plan)
    return rows, spec, plan


def decision_values(spec, selection, confirmation):
    scores = selection["fids"]
    arms = midpoint.ARMS
    require(all(set(scores[p]) == set(arms) and all(math.isfinite(x) for x in scores[p].values()) for p in midpoint.PASSES),
            "Invalid search arms or FIDs")
    mean = {arm:sum(scores[p][arm] for p in midpoint.PASSES)/2 for arm in arms}
    winner = min(arms, key=mean.__getitem__)
    challenger = min(arms[1:], key=mean.__getitem__)
    require(scores["mean"] == mean and selection["winner"] == confirmation["winner"] == winner
            and selection["nonstock"] == confirmation["nonstock"] == challenger
            and selection["winner_schedule"] == spec["schedules"][winner]
            and selection["nonstock_schedule"] == spec["schedules"][challenger]
            and confirmation["roles"] == {k:list(v) for k,v in midpoint.roles_for("confirm", challenger).items()},
            "Global winner, factorial roles or frozen coefficients disagree")
    fids, times = confirmation["fids"], confirmation["timing"]["median_seconds"]
    require(set(times) == set(fids) == set(confirmation["roles"]) and all(math.isfinite(x) for x in fids.values())
            and all(math.isfinite(x) and x > 0 for x in times.values()), "Incomplete holdout FIDs or timings")
    contrast = fids["native_selected"] - fids["native_stock"]
    relative = times["native_selected"] / times["native_stock"]
    delta = 0. if winner == "stock" else contrast
    ratio = 1. if winner == "stock" else relative
    require(math.isclose(contrast, confirmation["contrasts"]["native_selected_minus_stock"]["value"], abs_tol=1e-7, rel_tol=0)
            and math.isclose(delta, confirmation["native_winner_minus_stock"]["value"], abs_tol=1e-7, rel_tol=0)
            and relative == confirmation["timing_ratio"]["native"], "Inconsistent native FID or measured latency ratio")
    promote = winner != "stock" and delta < 0 and ratio <= 1.05
    return dict(selected=winner, promote=promote, new_final_images=5000 if promote else 0,
                new_timed_calls=20 if promote else 0, native_winner_minus_stock400=delta,
                native_winner_over_stock400=ratio, search_mean=mean, holdout_fids=fids, holdout_seconds=times,
                schedule=spec["schedules"][winner], physical=objhash(midpoint.solver.expected_trace(spec, ("native", winner))))


def gate(spec):
    root = midpoint.OUT
    verified = final.archived.verified(root, "verified.sha256")
    done, conf, sel = (read(root/name) for name in ("completion.json", "confirmation.json", "selection.json"))
    sources = {phase:digest(root/phase/"completion.json") for phase in midpoint.PASSES}
    require(done["status"] == "measured" and done["n"] == conf["n"] == sel["prompts"] == 400
            and done["new_search_images"] == sel["fresh_images"] == 2400 and done["new_confirmation_images"] == 1600
            and sel["protocol"] == conf["protocol"] == PARENT and sel["sessions"] == sources
            and done["holdout"] == conf["holdout"] == digest(root/"confirm/completion.json")
            and done["selection"] == conf["selection"] == digest(root/"selection.json")
            and done["confirmation"] == digest(root/"confirmation.json")
            and done["latency"] == conf["timing"]["latency_sha256"] == digest(root/"confirm/latency.json"),
            "Different verified development evidence")
    choice = decision_values(spec, sel, conf)
    choice.update(protocol_sha256=digest(OUT/"protocol.json"), parent=dict(verified_completion=verified,
                  selection=done["selection"], confirmation=done["confirmation"], latency=done["latency"], sessions=sources))
    freeze(OUT/"decision.json", choice)
    return choice


def measure(stage, rows, spec, plan, choice):
    require(choice["promote"] and choice["selected"] in midpoint.ARMS[1:], "No promoted midpoint schedule")
    out = OUT/"confirmation.json"
    end = OUT/"completion.json"
    replay = stage == "verify" or out.is_file()
    require(stage != "verify" or (out.is_file() and end.is_file()), "Missing published FID5000 comparison")
    # Recheck the actual installed weights, wheel, VAE, grid, encoder and scorer against
    # the parent registration at final deployment time, separately from the donor evidence.
    _, live_spec = midpoint.register()
    require(live_spec == spec, "Current midpoint assets or release recipe changed")
    stock, real, donor = final.archived.released(rows, plan)
    embeddings = midpoint.head.panels.embeddings(rows, encode=False)
    require(embeddings == donor["embeddings_sha256"], "Stock and midpoint prompts use different cached embeddings")
    arm = choice["selected"]
    roles = {k:("native", k) for k in ("stock", arm)}
    quality_roles = {arm:roles[arm]}
    physical = {k:objhash(midpoint.solver.expected_trace(spec, role)) for k,role in roles.items()}
    require(choice["physical"] == physical[arm] and choice["schedule"] == spec["schedules"][arm],
            "Midpoint coefficients or native trace differ from the eligible deployment")
    ex = OUT/"execution.json"
    require(not replay or ex.is_file(), "Missing sealed final execution")
    freeze(ex, dict(protocol_sha256=digest(OUT/"protocol.json"), decision_sha256=digest(OUT/"decision.json"),
                    embeddings_sha256=embeddings, physical=physical, score_source=donor["stock_completion_sha256"],
                    stock_run=donor["run"], timed_arms=list(roles), generated_arms=list(quality_roles)))
    run = digest(ex)
    live = None
    if not replay:
        midpoint.prepare_device()
        live = midpoint.solver.Deployment(roles, spec["schedules"], spec)
    ordinary = OUT/"ordinary"
    try:
        traced = None if replay else midpoint.QualityCalls(live, ordinary, run, quality_roles, spec)
        banks, receipt = midpoint.study.measure(ordinary, rows, [arm], run, plan["scorer"], traced)
        calls = midpoint.audit_calls(ordinary, rows, quality_roles, run, spec)
        require(calls["n"] == len(rows) and np.array_equal(real, banks["reference"]), "Different reference or call count")
        clock = OUT/"latency.json"
        require(not replay or clock.is_file(), "Missing raw two-arm clock")
        with nullcontext() if replay else live.timing():
            seconds = midpoint.study.benchmark(OUT, live, rows, list(roles), run)
    finally:
        if live is not None:
            live.restore()
    final.validate_timing(read(clock), list(roles), rows, run, final.timing_order(rows,list(roles)))
    labels = midpoint.study.groups(rows)
    require(objhash(labels.tolist()) == plan["group_assignments_sha256"], "Paired omission groups changed")
    stats = estimates({"stock":stock, arm:banks[arm]}, real, labels, dict(selected=arm,baseline="stock"))
    midpoint.head.verify_numbers(stats["scores"]["stock"], donor["score"])
    require(abs(stats["scores"][arm]["fid"] - receipt["scores"][arm]["fid"]) < 1e-5, "Independent FID mismatch")
    result = dict(n=len(rows), stage="final5000", run=run, selected=arm, physical=physical,
                  new_quality_images=len(rows), reused_stock_images=len(rows), schedule=choice["schedule"], calls=calls,
                  ordinary=receipt, stock_donor=donor, statistics=stats, median_seconds=seconds,
                  clock_sha256=digest(clock), timing_ratio=seconds[arm]/seconds["stock"],
                  decision_sha256=digest(OUT/"decision.json"), groups_sha256=plan["group_assignments_sha256"])
    midpoint.head.store_result(out, result)
    freeze(end, dict(status="measured", n=len(rows), run=run, selected=arm, new_final_images=len(rows),
                     reused_stock_images=len(rows), confirmation_sha256=digest(out), clock_sha256=digest(clock),
                     decision_sha256=result["decision_sha256"], stock_completion_sha256=donor["stock_completion_sha256"]))


def execute(stage):
    rows, spec, plan = prepare()
    if stage == "prepare":
        return
    choice = gate(spec)
    if not choice["promote"]:
        freeze(OUT/"completion.json", dict(status="closed", selected=choice["selected"], new_final_images=0,
                                           reused_stock_images=0, new_timed_calls=0, decision_sha256=digest(OUT/"decision.json")))
    elif stage != "gate":
        measure(stage, rows, spec, plan, choice)
    if stage == "verify":
        end = OUT/"completion.json"
        final.atomic_write_text(OUT/"verified.sha256", f"{digest(end)}  {end.relative_to(ROOT)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "gate", "run", "verify"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(parser.parse_args().stage)
