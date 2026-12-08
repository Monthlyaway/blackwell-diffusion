"""Report the gated pooled-FID final on FLUX.1-dev and its separate BF16 timing."""
from flux_dev_final5000 import BASE, label

STUDY = "pooled_fid_final5000_v1"
PANEL = "flux_dev_pooled5000"
TITLE = "FLUX.1-dev · pooled FID selection · independent FID5000"


def collect(plot, metrics, rows, intervals, pending, rejected):
    root = plot.RESULTS / "flux_dev" / STUDY
    protocol, selection, completion = (root / (name + ".json") for name in ("protocol", "selection", "completion"))
    if not completion.is_file():
        if protocol.is_file():
            path = completion if selection.is_file() else selection
            pending.append(dict(model="flux_dev", study=STUDY, missing=[plot.rel(path)]))
        return None
    plot.require(protocol.is_file() and selection.is_file(), "Missing pooled final protocol or selection")
    import flux_dev_pooled_final5000 as driver

    end = plot.read(completion)
    d = driver.read_decision()
    plot.require(d == plot.read(selection) and end["selection_sha256"] == plot.digest(selection)
                 and end["protocol_sha256"] == d["protocol_sha256"] == plot.digest(protocol),
                 "Pooled final completion does not match its frozen FLUX.1-dev selection")
    audit = dict(status=end["status"], n=end["n"], new_images=end["new_images"], chosen=d["chosen"],
                 fid256=d["confirmation_fid"], seconds256=d["median_seconds"], latency_ratio=d["latency_ratio"],
                 source=plot.rel(completion), sha256=plot.digest(completion), selection=plot.rel(selection),
                 selection_sha256=end["selection_sha256"], protocol_sha256=end["protocol_sha256"])
    study, cohort, search = driver.register()
    if not d["advance"]:
        plot.require(end["status"] == d["status"] and d["status"] in ("inherited", "not_advanced")
                     and end["n"] == end["new_images"] == 0
                     and not any((root / name).exists() for name in
                                 ("design.json", "confirmation.json", "latency.json", "timings", "official", "final5000")),
                     "Closed FLUX.1-dev pooled gate contains final measurements")
        rejected.append(dict(model="flux_dev", study=STUDY, **audit))
        return audit

    scorefile, clock = root / "confirmation.json", root / "latency.json"
    plot.require(d["status"] == "advanced" and end["status"] == "measured" and end["n"] == 5000
                 and end["new_images"] == 2*end["n"] and end["confirmation_sha256"] == plot.digest(scorefile)
                 and end["latency_sha256"] == plot.digest(clock), "Changed pooled FLUX.1-dev final result or timing")
    result, timing = driver.verify_measurement(study, cohort, search, d, cache=metrics.values)
    ids = [r["id"] for r in cohort]
    plot.require(len(ids) == len(set(ids)) == result["n"] == end["n"]
                 and result["selection_sha256"] == end["selection_sha256"] and result["gains"] == d["chosen"],
                 "Changed pooled FLUX.1-dev final cohort or checkpoint")
    manifest = plot.read(root / "design.json")["final_manifest_sha256"]
    arms = (("official", list(BASE), "Official NVFP4", "official"), ("selected", d["chosen"], "Pooled FID pick", "gain"))
    for role, gain, name, style in arms:
        score = result["scores"][role]
        bank = root / "official/final5000" / label(gain) / "features.npz"
        arm = plot.Arm(bank, score["features_sha256"], score["fid"], timing["measurements"][role],
                       dict(gains=gain, reference_sha256=result["reference_sha256"]), [role], role, name, style)
        row = plot.development_row("flux_dev", PANEL, arm, len(ids), ids, manifest, study["steps"],
                                   scorefile, root / "timings/native.json", selection)
        rows.append(dict(row, speedup_vs_bf16=timing["speedup_over_bf16"][role]))
    pair = result["paired_selected_minus_official"]
    intervals.append(dict(model="flux_dev", protocol=PANEL, primary=True, contrast="selected_minus_official",
                          candidate="selected", baseline="official", difference=pair["full"]["difference"],
                          approximate_t95=pair["approximate_t95"], groups=pair["groups"], seed=pair["seed"],
                          source=plot.rel(scorefile), source_sha256=end["confirmation_sha256"]))
    bf = timing["measurements"]["bf16"]
    seconds = plot.timing_values(bf)
    source = root / "timings/bf16.json"
    only = dict(model="flux_dev", protocol=PANEL, label="BF16", calls=len(seconds), seconds=bf["median_seconds"],
                min_seconds=min(seconds), max_seconds=max(seconds), speedup_over_bf16=timing["speedup_over_bf16"],
                source=plot.rel(source), sha256=plot.digest(source))
    return dict(audit, timing_only=only, fid={a:s["fid"] for a,s in result["scores"].items()},
                paired_difference=pair["full"]["difference"], approximate_t95=pair["approximate_t95"])


def notes(audit):
    if not audit:
        return []
    if audit["status"] == "measured":
        b = audit["timing_only"]
        lo, hi = audit["approximate_t95"]
        return [f"The pooled FLUX.1-dev choice scored {audit['fid']['selected']:.4f} on 5,000 independent prompts "
                f"versus {audit['fid']['official']:.4f} for official NVFP4. The paired ΔFID was {audit['paired_difference']:+.4f} "
                f"[{lo:+.4f}, {hi:+.4f}]. BF16 took {b['seconds']:.4f} s/image on the same ten timing prompts, "
                f"giving the selected native configuration a {b['speedup_over_bf16']['selected']:.3f}× speedup.", ""]
    if audit["status"] == "inherited":
        reason = "matched the existing configuration"
    elif audit["fid256"]["selected"] >= audit["fid256"]["official"]:
        reason = "did not lower FID256"
    else:
        reason = "exceeded the registered latency limit"
    return [f"The pooled FLUX.1-dev choice {reason} and generated zero final images. Its ordinary FID256 was "
            f"{audit['fid256']['selected']:.4f} versus {audit['fid256']['official']:.4f} for official NVFP4, "
            f"with a selected-to-official median latency ratio of {audit['latency_ratio']:.4f}.", ""]
