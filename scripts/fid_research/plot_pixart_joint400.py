"""Publish the jointly timed eight-policy PixArt comparison with matched ordinary FID400."""
import math
import os

PANEL = "pixart_joint400"
STUDY = "joint_ordinary400_v1"
TITLE = "PixArt-Σ · direct-FID policies on 400 shared prompts · joint deployment timing"
NAMES = {"svd32":"SVD32", "grid_center":"K/V gains (0.5, 0.5)", "full":"FID gradient (20 steps)",
         "terminal":"FID gradient (last step)", "svd32_kv_bf16":"BF16 text K/V", "fixed_reference":"FID pick (2,500 refs)",
         "physical_fd":"FID secant", "poll":"Observed endpoint"}
STYLES = {"svd32":"svd", "grid_center":"gain", "full":"stable", "terminal":"local", "svd32_kv_bf16":"radius",
          "fixed_reference":"gptq", "physical_fd":"other", "poll":"naive"}


def verified():
    from pixart_joint_ordinary400 import verify
    return verify()


def collect(plot, points, intervals, pending):
    root = plot.RESULTS/"pixart"/STUDY
    done = root/"completion.json"
    if not done.is_file():
        pending.append(dict(model="pixart",study=STUDY,missing=[plot.rel(done)]))
        return None
    end = verified()  # CPU producer verifier reopens the four source runs, reference and full joint timing.
    plot.require(end==plot.read(done) and end["status"]=="measured" and end["model"]=="pixart"
                 and end["n"]==400 and end["new_quality_images"]==0, "Unverified joint PixArt FID400 receipt")
    roles, arms = end["role_to_arm"],end["arms"]
    plot.require(set(roles)==set(NAMES) and set(arms)==set(roles.values()) and
                 len({v["physical"] for v in arms.values()})==len(arms) and set(end["timing_only"])=={"bf16"},
                 "Incomplete joint PixArt roles or duplicate physical deployment")
    protocol = root/"protocol.json"
    manifest = plot.ROOT/end["manifest"]["path"]
    clock = plot.ROOT/end["timing"]["path"]
    refs = end["reference"]
    plot.require(plot.digest(protocol)==end["protocol"] and plot.digest(manifest)==end["manifest"]["sha256"]
                 and plot.digest(clock)==end["timing"]["sha256"] and plot.digest(plot.ROOT/refs["path"])==refs["sha256"],
                 "Changed joint timing, reference or manifest")
    rows, raw = plot.read(manifest),plot.read(clock)
    ids = [r["id"] for r in rows]
    order = list(arms)+["bf16"]
    plot.require(len(set(ids))==len(rows)==400 and (end["settings"]["steps"],end["settings"]["resolution"])==(20,1024)
                 and set(raw["samples"])==set(order) and end["new_warmup_calls"]==3*len(order)
                 and end["new_timed_calls"]==10*len(order),"Incorrect joint timing or prompt population")
    times = {}
    for arm in order:
        src = (end["timing_only"] if arm=="bf16" else arms)[arm]
        samples = raw["samples"][arm]
        values = plot.timing_values(dict(samples=samples,median_seconds=raw["median_seconds"][arm]))
        plot.require([(q["id"],q["seed"]) for q in samples]==[(r["id"],r["seed"]) for r in rows[3:13]]
                     and src["median_seconds"]==raw["median_seconds"][arm] and src["min_seconds"]==min(values)
                     and src["max_seconds"]==max(values) and math.isclose(src["bf16_speedup"],
                     raw["median_seconds"]["bf16"]/src["median_seconds"],rel_tol=1e-12), "Different joint timing samples")
        times[arm] = dict(samples=samples,median_seconds=src["median_seconds"])
    bf = end["timing_only"]["bf16"]
    plot.require("scores" not in bf and "paired" not in bf and "fid" not in bf,"Unexpected BF16 quality point")
    timing_only = dict(model="pixart",protocol=PANEL,label="BF16",seconds=bf["median_seconds"],
                       min_seconds=bf["min_seconds"],max_seconds=bf["max_seconds"],calls=10,
                       source=plot.rel(clock),sha256=plot.digest(clock))
    for arm,rec in arms.items():
        source = rec["source"]
        aliases = [k for k in NAMES if roles[k]==arm]
        plot.require(aliases==rec["aliases"] and aliases[0]==arm and plot.digest(plot.ROOT/source["path"])==source["sha256"],
                     "Wrong joint PixArt aliases or image-feature source")
        info = dict(physical=rec["physical"],family=rec["family"],rank=rec["rank"],gains=rec["gains"],trajectory="ordinary",
                    feature_path=source["path"],reference_sha256=refs["sha256"],timing_session=raw["run"])
        quality = rec["scores"]["fid"]
        obj = plot.Arm(plot.ROOT/source["path"],source["sha256"],quality,times[arm],info,aliases,arm,NAMES[arm],STYLES[arm])
        row = plot.development_row("pixart",PANEL,obj,len(rows),ids,end["manifest"]["sha256"],20,done,clock,protocol)
        points.append(dict(row,feature_path=source["path"],feature_sha256=source["sha256"],speedup_vs_bf16=rec["bf16_speedup"],
                           native_projection_count=224 if arm=="svd32_kv_bf16" else 280,total_projection_count=280))
        plot.require(set(rec["paired"])=={"svd32","grid_center"}, "Missing paired joint PixArt controls")
        for control,pair in rec["paired"].items():
            base = roles[control]
            plot.require(len(pair["delete_group_deltas"])==10 and
                         abs(pair["delta"]-(quality-arms[base]["scores"]["fid"]))<1e-7,"Inconsistent joint paired FID")
            if arm==base:
                continue
            intervals.append(dict(model="pixart",protocol=PANEL,contrast=arm+"_minus_"+control,candidate=arm,baseline=base,
                primary=False,difference=pair["delta"],approximate_t95=pair["approximate_t95"],groups=10,
                group_hash=end["group_sha256"],delete_group_deltas=pair["delete_group_deltas"],delete_group_se=pair["se"],
                source=plot.rel(done),source_sha256=plot.digest(done),
                speedup_vs_control=arms[base]["median_seconds"]/rec["median_seconds"]))
    return dict(source=plot.rel(done),sha256=plot.digest(done),timing_only=timing_only,arms=arms,
                role_to_arm=roles,quality_sources=end["quality_sources"],reference=refs,manifest=end["manifest"],
                new_quality_images=0,new_timed_calls=end["new_timed_calls"],new_warmup_calls=end["new_warmup_calls"])


def notes(audit):
    if not audit:
        return []
    lines = ["## PixArt policies on the same 400 prompts", "",
             "| Configuration | FID400 | Median s/image | Ten-call range (s) | Speedup vs BF16 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm,rec in audit["arms"].items():
        labels = " = ".join(NAMES[a] for a in rec["aliases"])
        lines.append(f"| {labels} | {rec['scores']['fid']:.4f} | {rec['median_seconds']:.4f} | "
                     f"{rec['min_seconds']:.4f}–{rec['max_seconds']:.4f} | {rec['bf16_speedup']:.3f}× |")
    bf = audit["timing_only"]
    lines.extend([f"| BF16 (timing only) | — | {bf['seconds']:.4f} | {bf['min_seconds']:.4f}–{bf['max_seconds']:.4f} | 1.000× |", "",
                  f"Quality reuses ordinary images from four completed runs on the same prompts and references. "
                  f"The joint timing session used {audit['new_warmup_calls']} warmups and {audit['new_timed_calls']} "
                  "synchronized measured calls across all distinct deployments including BF16.", ""])
    return lines


def exported_checkpoint(plot):
    path = plot.RESULTS/"pixart/full_export_ordinary_check_v1/completion.json"
    if not path.is_file():
        return None
    import pixart_full_export_smoke as smoke
    plan,_,rows = smoke.cpu_inputs()
    inputs = path.parent/"inputs.json"
    saved = plot.read(path)
    plot.require(plan==plot.read(inputs) and saved==smoke.result(plan,rows,plot.digest(inputs)),
                 "Exported PixArt example or its separate two-arm benchmark changed")
    return dict(saved,source=plot.rel(path),sha256=plot.digest(path))


def export_notes(plot, output, audit):
    if not audit:
        return []
    timing = audit["median_seconds"]
    image = os.path.relpath(plot.ROOT/audit["ordinary_png"]["path"],output)
    return [f"In a separate two-configuration session, the disk-exported 20-step FID-gradient checkpoint took "
            f"{timing['exported_full']:.4f} s/image and BF16 took {timing['bf16']:.4f} s/image "
            f"({audit['bf16_over_native']:.3f}× speedup over ten interleaved measured calls per model). "
            "Its 56 loaded K/V projections and fixed-reduction RGB replay matched the selected checkpoint and archive. "
            f"[Ordinary inference image]({image})", ""]
