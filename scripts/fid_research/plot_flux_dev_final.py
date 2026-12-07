"""Load the preregistered FLUX.1-dev FID5000 outcome into the common deployment figure."""
import math

import numpy as np
from scipy.stats import t

from flux_dev_final5000 import BASE, GROUP_SEED, LIMIT, label, row_hash, timing_value, verdict


def collect(plot, metrics, rows, intervals, pending, rejected):
    """Append paired deployment rows and return the separately measured BF16 latency, if available."""
    root = plot.RESULTS / "flux_dev/direct_fid_final5000"
    parent = root.parent / "direct_fid_gains_v1"
    marker = root / "completion.json"
    if not marker.is_file():
        pending.append(dict(model="flux_dev", study=root.name, missing=[plot.rel(marker)]))
        return None
    end = plot.read(marker)
    spec = plot.read(root / "protocol.json")["design"]
    decision = plot.read(root / "selection.json")
    parent_design = plot.read(parent / "design.json")
    selected = plot.read(parent / "selection.json")
    report = plot.read(parent / "confirmation.json")
    clock_path = plot.ROOT / "artifacts/data/search.json"
    timed = plot.read(clock_path)
    chosen = selected["chosen"]
    expected = {"selection.json", "rounds/0.json", "rounds/1.json", "confirmation.json", "latency.json"}
    plot.require(end["selection_sha256"] == plot.digest(root / "selection.json")
                 and end["protocol_sha256"] == decision["protocol_sha256"] == plot.digest(root / "protocol.json")
                 and spec["model"] == "FLUX.1-dev" and spec["rows"] == 5000
                 and spec["search_design_sha256"] == selected["design_sha256"] == plot.digest(parent / "design.json")
                 and parent_design["model"] == "dev" and parent_design["controls"] == ["official"]
                 and parent_design["feature_policy"] == spec["feature_policy"]
                 and parent_design["steps"] == 50 and parent_design["train_base"] == "official"
                 and parent_design["search"]["sha256"] == plot.digest(clock_path)
                 and set(decision["search_receipts"]) == expected
                 and all(plot.digest(parent / path) == sha for path, sha in decision["search_receipts"].items())
                 and decision["chosen"] == chosen == report["chosen"]["gains"] == plot.read(parent / "rounds/1.json")["selected"]
                 and report["selection_sha256"] == plot.digest(parent / "selection.json") and report["count"] == 256
                 and report["controls"]["official"]["gains"] == list(BASE), "Changed FLUX.1-dev promotion source")
    quality = {"selected":report["chosen"]["fid"], "official":report["controls"]["official"]["fid"]}
    parent_times = plot.read(parent / "latency.json")["measurements"]["official"]
    baseline = timing_value(parent_times["baseline"], BASE, timed)
    fitted = timing_value(parent_times["baseline" if tuple(chosen) == BASE else "chosen"], chosen, timed)
    ratio = fitted / baseline
    advance = verdict(chosen, quality["selected"], quality["official"], ratio)
    plot.require(decision["confirmation_fid"] == quality and decision["latency_ratio"] == ratio
                 and decision["median_seconds"] == dict(official=baseline, selected=fitted)
                 and decision["advance"] == advance, "Changed FLUX.1-dev FID or latency gate")
    if not advance:
        plot.require(end["status"] == "not_advanced" and end["n"] == 0
                     and not (root / "design.json").exists(), "Invalid FLUX.1-dev non-promotion")
        rejected.append(dict(model="flux_dev", study=root.name, status="not_advanced",
                             source=plot.rel(marker), sha256=plot.digest(marker),
                             unit_gain=tuple(chosen)==BASE, delta_fid256=quality["selected"]-quality["official"],
                             median_latency_ratio=ratio))
        return None

    design = plot.read(root / "design.json")
    dh = plot.digest(root / "design.json")
    scorefile = root / "confirmation.json"
    timefile = root / "latency.json"
    result, timing = plot.read(scorefile), plot.read(timefile)
    cohort_path = plot.RESULTS / "fid_protocol/final5000.json"
    cohort = plot.read(cohort_path)
    ids = [r["id"] for r in cohort]
    controls = {"official":list(BASE), "selected":chosen}
    measurements = timing["measurements"]
    plot.require(len(set(ids)) == len(ids) == end["n"] == result["n"] == 5000 and end["status"] == "measured"
                 and design["protocol_sha256"] == end["protocol_sha256"] and design["source"] == parent_design["source"]
                 and design["selection_sha256"] == result["selection_sha256"] == end["selection_sha256"]
                 and result["design_sha256"] == timing["design_sha256"] == dh
                 and end["confirmation_sha256"] == plot.digest(scorefile) and end["latency_sha256"] == plot.digest(timefile)
                 and result["gains"] == chosen and design["steps"] == 50 and design["resolution"] == 1024
                 and design["guidance"] == 3.5 and design["text_length"] == 512
                 and spec["final_manifest_sha256"] == design["final_manifest_sha256"] == plot.digest(cohort_path)
                 and spec["final_ids_sha256"] == row_hash(ids)
                 and design["feature_policy"] == spec["feature_policy"]
                 and set(result["scores"]) == set(controls) and set(measurements) == {"official", "selected", "bf16"},
                 "Mismatched final FLUX.1-dev deployment or panel")
    refpath = root / "final5000/real.npz"
    ref_ids, ref_matrix, ref_policy = plot.feature_data(refpath)
    ref = (plot.digest(refpath), ref_matrix)
    policy = spec["feature_policy"]
    plot.require(ref_ids.tolist() == ids and ref[0] == result["reference_sha256"] and ref_policy["source"] == "real MJHQ"
                 and len(ref_policy["image_hashes"]) == len(ids) and all(ref_policy[k] == v for k,v in policy.items()),
                 "Changed FLUX.1-dev MJHQ reference features")
    rawpath = root / "timings/native.json"
    native = plot.read(rawpath)
    plot.require(native["design_sha256"] == dh and native["raw"] == dict(baseline=measurements["official"],
                 chosen=measurements["selected"]), "Mismatched interleaved final FLUX.1-dev timing")
    arms = {}
    for role, gain in controls.items():
        folder = root / "official/final5000" / label(gain)
        config = plot.read(folder / "config.json")
        score = result["scores"][role]
        bank = folder / "features.npz"
        feature_hash = plot.digest(bank)
        arm_ids, array, identity = plot.feature_data(bank)
        clock = measurements[role]
        timing_value(clock, gain, timed)
        plot.require(score == plot.read(folder / "fid.json") and score["count"] == len(ids)
                     and score["ref_features_sha256"] == ref[0] and score["features_sha256"] == feature_hash
                     and score["gains"] == config["gains"] == gain and score["control"] == config["control"] == "official"
                     and config["model"] == "flux_dev" and config["execution_kind"] == "native"
                     and config["execution_system"] == "nunchaku_fused_flux_v2" and config["design_sha256"] == dh
                     and (config["generation_batch_size"], config["resolution"], config["denoising_steps"],
                          config["max_sequence_length"], config["guidance"]) == (1,1024,50,512,3.5)
                     and config["encoder_provenance"] == design["source"]["official"]["encoder_provenance"]
                     and config["sample_count"] == len(ids) and plot.read(folder / "manifest.json") == cohort
                     and identity["config_sha256"] == plot.digest(folder / "config.json")
                     and all(identity[k] == v for k,v in policy.items()) and len(identity["image_hashes"]) == len(ids)
                     and arm_ids.tolist() == ids and abs(metrics.fid((feature_hash,array),ref) - score["fid"]) < 1e-7,
                     "Changed final FLUX.1-dev native feature bank, score or timing")
        style = "official" if role == "official" else "gain"
        name = "Official NVFP4" if role == "official" else "FID-selected NVFP4"
        arm = plot.Arm(bank, feature_hash, score["fid"], clock, dict(gains=gain), [role], style, name, style)
        arms[role] = arm
        rows.append(plot.development_row("flux_dev", "fresh_final5000", arm, len(ids), ids, spec["final_manifest_sha256"],
                                         50, scorefile, rawpath, root/"selection.json"))
    delta = arms["selected"].fid - arms["official"].fid
    paired = result["paired_selected_minus_official"]
    leave = np.asarray(paired["leave_group_out_delta"])
    plot.require(paired["groups"] == 10 and paired["group_size"] == 500 and paired["count"] == 5000
                 and paired["seed"] == GROUP_SEED and leave.shape == (10,) and np.isfinite(leave).all(),
                 "Invalid FLUX.1-dev paired group statistics")
    se = float(np.sqrt(.9 * np.square(leave-leave.mean()).sum()))
    bound = t.ppf(.975,9)*se
    ci = [paired["full"]["difference"] - bound, paired["full"]["difference"] + bound]
    plot.require(abs(paired["full"]["candidate"]-arms["selected"].fid) < 1e-6
                 and abs(paired["full"]["control"]-arms["official"].fid) < 1e-6
                 and abs(paired["full"]["difference"]-delta) < 2e-6 and abs(paired["delete_group_se"]-se) < 1e-8
                 and np.allclose(ci, paired["approximate_t95"], rtol=0, atol=1e-7), "Changed FLUX.1-dev paired interval")
    intervals.append(dict(model="flux_dev", protocol="fresh_final5000", candidate="gain", baseline="official",
                          difference=paired["full"]["difference"], approximate_t95=ci, groups=10, seed=GROUP_SEED,
                          source=plot.rel(scorefile), source_sha256=plot.digest(scorefile)))
    bf_file = root / "timings/bf16.json"
    bf = measurements["bf16"]
    plot.require(bf == plot.read(bf_file) and bf["design_sha256"] == dh
                 and set(timing["speedup_over_bf16"]) == set(controls), "Unmatched BF16 timing reference")
    seconds = timing_value(dict(bf, gains=[]), [], timed)
    plot.require(all(math.isclose(timing["speedup_over_bf16"][k], seconds/measurements[k]["median_seconds"],
                                  rel_tol=1e-10) for k in controls), "Changed speedup relative to BF16")
    return dict(model="flux_dev", protocol="fresh_final5000", label="BF16", calls=10, seconds=seconds,
                min_seconds=min(x["seconds"] for x in bf["samples"]), max_seconds=max(x["seconds"] for x in bf["samples"]),
                speedup_over_bf16=timing["speedup_over_bf16"], source=plot.rel(bf_file), sha256=plot.digest(bf_file))


def notes(timing_only, rejected):
    if timing_only:
        x = timing_only
        return [f"FLUX.1-dev BF16 completed the same ten timed 50-step prompts in a median of {x['seconds']:.4f} s. "
                f"Its latency-only measurement gives a {x['speedup_over_bf16']['selected']:.3f}× "
                "speedup for the FID-selected NVFP4 configuration. The two FID5000 markers use native deployments.", ""]
    for x in rejected:
        if x.get("study") == "direct_fid_final5000" and x.get("model") == "flux_dev":
            return [f"FLUX.1-dev generated zero final5000 images after the frozen promotion gate. "
                    f"The FID256 difference was {x['delta_fid256']:+.4f}, and the selected-to-official "
                    f"latency ratio was {x['median_latency_ratio']:.4f} (limit {LIMIT:.2f}). "
                    f"The search selected {'unit' if x['unit_gain'] else 'non-unit'} gains.", ""]
    return []
