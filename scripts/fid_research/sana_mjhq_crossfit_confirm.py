"""Confirm the two-fold image-FID choice on the registered 400 ordinary SANA trajectories."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import ImageEvaluator
from pixart_bias_search import score_precision
from compare_flux_supervisors import read_feature
from pixart_kv_fid_search import row_images, timing_order
from pixart_poll_winner import store_result
import sana_mjhq_channel_crossfit as fit
import sana_mjhq_channel_holdout as parent
from sana_mjhq_channel_holdout_protocol import ROOT, cap, cfg, digest, freeze, head, read, require, study
from search_fid_features import cache_features
from verify_deployment_table import gaussian_fid


OUT, PARENT = fit.OUT, cap.OUT
FOLDER, SOURCE = OUT / "confirm", PARENT / "confirm"
STOCK, RAW, CROSS = "native_stock", "native_selected", "native_crossfit"
ARMS = (STOCK, RAW, CROSS)
PLAN = OUT / "confirm_protocol.json"
BIND = FOLDER / "execution.json"
QUALITY = FOLDER / "quality.json"
CLOCK = FOLDER / "clock.json"
RESULT, END = OUT / "confirm_result.json", OUT / "confirm_completion.json"


def source_file(rel):
    return str(Path(rel).resolve().relative_to(ROOT))


def decisions(full, selection, checked, proposals):
    scores = checked["fids"]
    require(set(scores) == set(fit.FAMILIES) and all(np.isfinite(list(scores.values()))),
            "Invalid two-fold FID table")
    winner = min(fit.FAMILIES, key=scores.__getitem__)
    fitted = proposals["roles"][winner]
    require(winner == selection["winner"] == checked["winner"] and fitted == selection["full_arm"]
            and proposals["arms"][fitted] == selection["deployed_gains"]
            and selection["original_gains"] == full["gains"] and selection["original_winner"] == full["selected"]
            and all(abs(scores[k] - selection["scores"][k]["fid120"]) < 1e-7 for k in fit.FAMILIES),
            "Refit does not follow the verified two-fold minimum")
    values = {STOCK: [0.]*32, RAW: full["gains"], CROSS: selection["deployed_gains"]}
    physical, aliases = {}, {}
    for arm, v in values.items():
        gains = parent.deploy._gains(v)
        word = parent.deploy._gain_sha(gains)
        aliases[arm] = physical.setdefault(word, arm)
    return dict(full_winner=full["selected"], crossfit_winner=winner, refit_arm=fitted,
                gains=values, aliases=aliases, clock_arms=list(physical.values()),
                new_quality_images=400 if aliases[CROSS] == CROSS else 0)


def design():
    spec = read(PARENT / "holdout_protocol.json")
    rows = read(ROOT / spec["manifest"])
    group = head.panels.group_receipt(rows)
    selection = read(OUT / "selection.json")
    checked = read(OUT / "verification.json")
    proposals = read(PARENT / "proposals.json")
    full = read(PARENT / "selection.json")
    require(checked["selection"] == digest(OUT / "selection.json")
            and selection["bank"] == digest(OUT / "features.npz")
            and selection["directions"] == digest(OUT / "directions.json")
            and selection["protocol"] == digest(OUT / "protocol.json")
            and read(OUT / "protocol.json")["source_sha256"][source_file(PARENT / "selection.json")] == digest(PARENT / "selection.json")
            and digest(ROOT / spec["manifest"]) == spec["confirm"]["manifest_sha256"]
            and cfg.objhash(rows) == spec["confirm"]["ordered_rows_sha256"]
            and group["groups_sha256"] == spec["confirm"]["groups_sha256"], "Changed fitted decision or ordinary panel")
    choice = decisions(full, selection, checked, proposals)
    sources = [OUT / p for p in ("protocol.json", "implementation.json", "selection.json", "verification.json")]
    sources += [PARENT / p for p in ("holdout_protocol.json", "holdout_implementation.json", "selection.json",
                                     "selection.verified.sha256", "proposals.json")]
    sources += [Path(__file__), Path(parent.__file__), Path(fit.__file__), ROOT / spec["manifest"]]
    arm_order = head.orders(rows, [CROSS], "masked-kv/confirm") if choice["new_quality_images"] else {}
    return rows, spec, dict(**choice, sources={source_file(p): digest(p) for p in sources},
                            parent_execution_sha256=digest(SOURCE / "execution.json"), groups_sha256=group["groups_sha256"],
                            quality_order_sha256=cfg.objhash(arm_order), clock_order_sha256=cfg.objhash(timing_order(rows,choice["clock_arms"])),
                            settings=spec["settings"], reference_hashes_sha256=spec["confirm"]["references_sha256"],
                            evaluation="Reuse the verified parent native stock, full-fit winner and matched reference banks. "
                                       "Compute full and ten paired category-balanced delete FIDs for the frozen cross-fit refit. "
                                       "Each deletion removes four prompts per category from every bank. Report t(9) intervals. "
                                       "The same 400 examples were used in earlier SANA studies.",
                            timing="Three warmups and ten synchronized cached-text-through-PIL calls per distinct native "
                                   "configuration in one new interleaved timing session. Quality observers disabled.",
                            source_sessions="Parent controls share their earlier per-row session. Cross-fit images and the "
                                            "new common clock have their own recorded process identities.")


def prepare():
    rows, spec = parent.register()
    parent.implementation(spec)
    parent.chosen(spec, verify=False)
    fit.verify()
    panel, _, plan = design()
    require(rows == panel, "Different ordinary panel")
    if not PLAN.exists():
        require(not BIND.exists() and not QUALITY.exists(), "Register before starting new images")
    freeze(PLAN, plan)


def binding(rows, spec, plan, *, physical):
    src = read(SOURCE / "execution.json")
    src_roles = {a: list(v) for a,v in parent.roles_for(read(PARENT / "selection.json")).items()}
    require(src["roles"] == src_roles and src["protocol_sha256"] == digest(PARENT / "holdout_protocol.json")
            and src["implementation_sha256"] == digest(PARENT / "holdout_implementation.json")
            and src["selection_sha256"] == digest(PARENT / "selection.json")
            and src["rows_sha256"] == cfg.objhash(rows) and src["scorer"] == spec["scorer"]
            and src["references_sha256"] == plan["reference_hashes_sha256"] and src["order_sha256"] == spec["order_sha256"],
            "Different original ordinary execution or matched references")
    if physical:
        parent.implementation(spec)
        require(head.panels.embeddings(rows, encode=False) == src["embeddings_sha256"], "Different held-out conditions")
    data = dict(protocol=digest(PLAN), parent_execution_sha256=plan["parent_execution_sha256"],
                embeddings_sha256=src["embeddings_sha256"], scorer=spec["scorer"], rows_sha256=src["rows_sha256"],
                references_sha256=src["references_sha256"], roles={a:["native", plan["gains"][a]] for a in ARMS},
                aliases=plan["aliases"], quality_order_sha256=plan["quality_order_sha256"])
    if physical:
        freeze(BIND,data)
    require(read(BIND) == data, "Changed cross-fit ordinary execution")
    return digest(BIND)


def check_observations(folder, rows, all_arms, roles, spec, run, *, read_pixels=False):
    """Verify ordered row, pixel/trace and PNG receipts without requiring the image files for replay."""
    traces = {a:parent.deploy.expected_trace(spec, r) for a,r in roles.items()}
    order = head.orders(rows, all_arms, "masked-kv/confirm")
    pngs = {a:[] for a in roles}
    hashes, observations, processes = [], [], set()
    for row in rows:
        path = folder / "rows" / (row["filename"] + ".json")
        rec = read(path)
        require(rec["run"] == run and rec["id"] == row["id"] and rec["seed"] == row["seed"]
                and rec["order"] == order[row["id"]] and set(rec["images"]) == set(all_arms),
                "Mismatched ordinary row/physical execution order")
        hashes.append(digest(path))
        row_process = set()
        for arm,trace in traces.items():
            obs = folder / "observed" / arm / path.name
            event = read(obs)
            require(event["run"] == run and event["id"] == row["id"] and event["seed"] == row["seed"]
                    and event["arm"] == arm and event["trace_sha256"] == cfg.objhash(trace)
                    and len(event["process"]) == 3 and len(event["rgb_sha256"]) == 64
                    and len(rec["images"][arm]) == 64, "Changed ordinary observed trace or output receipt")
            observations.append(digest(obs))
            pngs[arm].append(rec["images"][arm])
            row_process.add(tuple(event["process"]))
        require(len(row_process) == 1, "One prompt's matched arms span multiple ordinary processes")
        processes.update(row_process)
    signed = dict(n=len(observations), processes=sorted(map(list,processes)), traces=traces,
                  observations_sha256=cfg.objhash(observations))
    if read_pixels:
        require(parent.observed.observations(folder, rows, traces, run, []) == signed, "Physical pixels changed")
    return dict(ordered_receipts_sha256=cfg.objhash(hashes),order_sha256=cfg.objhash(order),
                observations=signed), pngs


def generate(rows,spec,plan,run):
    if plan["new_quality_images"] == 0:
        freeze(QUALITY, dict(run=run, alias=plan["aliases"][CROSS], new_images=0))
        return
    roles = {CROSS:("native",plan["gains"][CROSS])}
    if QUALITY.exists():
        proof, hashes = check_observations(FOLDER,rows,[CROSS],roles,spec,run,read_pixels=True)
        saved = read(QUALITY)
        require(saved == dict(run=run,new_images=len(rows),feature_sha256=saved["feature_sha256"],**proof),
                "Changed completed new image run")
        load_bank(FOLDER,CROSS,rows,spec,run,saved["feature_sha256"],proof,hashes[CROSS])
        return
    cap.midpoint.prepare_device()
    live = parent.deploy.Deployment(roles,spec)
    try:
        observer = parent.observed.ObservedImages(live,FOLDER,run)
        for i, row in enumerate(rows):
            row_images(FOLDER,row,[CROSS],run,observer)
            if (i+1) % 50 == 0:
                print("SANA cross-fit",i+1,"/",len(rows),flush=True)
    finally:
        live.restore()
    proof, pngs = check_observations(FOLDER,rows,[CROSS],roles,spec,run,read_pixels=True)
    paths = [FOLDER / "images" / CROSS / (r["filename"]+".png") for r in rows]
    require([digest(p) for p in paths] == pngs[CROSS], "Physical PNG hashes differ")
    archive = FOLDER / "features" / (CROSS+".npz")
    with score_precision():
        cache_features(archive,ImageEvaluator(device="cuda",batch_size=8),rows,paths,spec["scorer"],
                       dict(run=run,source=CROSS,ordered_receipts_sha256=proof["ordered_receipts_sha256"]))
    freeze(QUALITY,dict(run=run,new_images=len(rows),feature_sha256=digest(archive),**proof))


def measure_clock(rows,spec,plan,run):
    if CLOCK.exists():
        clock_results(rows,plan,run)
        return
    cap.midpoint.prepare_device()
    process = head.process_id()
    folder = FOLDER / "clocks" / cfg.objhash(process)
    meta = dict(run=run, process=process, arms=plan["clock_arms"], order_sha256=plan["clock_order_sha256"])
    freeze(folder / "execution.json", meta)
    clock_run = digest(folder / "execution.json")
    live = parent.deploy.Deployment({a:("native",plan["gains"][a]) for a in plan["clock_arms"]},spec)
    try:
        with live.timing():
            study.benchmark(folder,live,rows,plan["clock_arms"],clock_run)
    finally:
        live.restore()
    freeze(CLOCK,dict(**meta,clock_run=clock_run,latency_sha256=digest(folder / "latency.json")))


def clock_results(rows,plan,run):
    clock = read(CLOCK)
    folder = FOLDER / "clocks" / cfg.objhash(clock["process"])
    sub = folder / "execution.json"
    require(read(sub) == dict(run=run,process=clock["process"],arms=plan["clock_arms"],
                              order_sha256=plan["clock_order_sha256"]) and len(clock["process"]) == 3
            and clock == dict(**read(sub),clock_run=digest(sub),latency_sha256=digest(folder/"latency.json")),
            "Mismatched dedicated common clock")
    times = study.benchmark(folder,None,rows,plan["clock_arms"],clock["clock_run"])
    return clock, {a:times[plan["aliases"][a]] for a in ARMS}


def load_bank(folder, arm, rows, spec, run, sha, proof, image_hashes=None):
    required = dict(spec["scorer"],run=run,source=arm,ordered_receipts_sha256=proof["ordered_receipts_sha256"])
    bank, provenance = read_feature(folder / "features" / (arm+".npz"),rows,sha,required)
    hashes = provenance["image_hashes"]
    require(bank.dtype == np.float32 and bank.shape == (len(rows),2048) and np.isfinite(bank).all()
            and len(hashes) == len(rows) and (hashes == image_hashes if image_hashes is not None else
              cfg.objhash(hashes) == spec["confirm"]["references_sha256"]), "Different features or source images")
    return bank


def parent_banks(rows,spec,plan):
    done = PARENT / "holdout_completion.json"
    outcome = PARENT / "holdout_result.json"
    mark = PARENT / "holdout.verified.sha256"
    require(mark.read_text().split() == [digest(done),source_file(done)]
            and read(done)["result_sha256"] == digest(outcome), "Missing verified parent FID400")
    result = read(outcome)
    physical = {a:(r[0],r[1]) for a,r in read(SOURCE / "execution.json")["roles"].items()}
    run = plan["parent_execution_sha256"]
    require(result["status"] == "measured" and result["execution_sha256"] == run
            and result["selected"] == plan["full_winner"] and result["gains"] == plan["gains"][RAW]
            and result["groups_sha256"] == plan["groups_sha256"], "Changed ordinary parent selection or group plan")
    proof, hashes = check_observations(SOURCE,rows,list(parent.ARMS),{a:physical[a] for a in parent.ARMS},spec,run)
    data = result["ordinary"]
    require(data["run"] == run and data["n"] == len(rows) and proof["observations"] == result["observed_calls"]
            and proof["order_sha256"] == data["order_sha256"] == spec["order_sha256"]
            and data["ordered_receipts_sha256"] == proof["ordered_receipts_sha256"], "Source confirmation evidence differs")
    bank = {a:load_bank(SOURCE,a,rows,spec,run,data["feature_sha256"][a],proof,hashes.get(a))
            for a in ("reference",STOCK,RAW)}
    return result,bank


def statistics(banks, labels):
    table = cfg.sample_scores(banks,labels,ARMS)
    pairs = {"crossfit_minus_full_fit":(CROSS,RAW),"crossfit_minus_stock":(CROSS,STOCK),
             "full_fit_minus_stock":(RAW,STOCK)}
    return dict(fids=table[0], delete_fids=table[1:],
                contrasts={k:cfg.contrast(table,{a:1,b:-1}) for k,(a,b) in pairs.items()})


def evaluate(rows,spec,plan,run):
    prior, banks = parent_banks(rows,spec,plan)
    quality = read(QUALITY)
    require(quality["run"] == run and quality["new_images"] == plan["new_quality_images"], "Different new image count")
    if plan["new_quality_images"]:
        roles = {CROSS:("native",plan["gains"][CROSS])}
        proof, hashes = check_observations(FOLDER,rows,[CROSS],roles,spec,run)
        require(all(quality[k] == v for k,v in proof.items()) and proof["order_sha256"] == plan["quality_order_sha256"],
                "Different frozen cross-fit PNG/trajectory evidence")
        banks[CROSS] = load_bank(FOLDER,CROSS,rows,spec,run,quality["feature_sha256"],proof,hashes[CROSS])
        generated = proof["observations"]["processes"]
        require(set(map(tuple,generated)).isdisjoint(map(tuple,prior["observed_calls"]["processes"])),
                "Parent and new trajectories must come from distinct sessions")
    else:
        require(quality == dict(run=run,alias=plan["aliases"][CROSS],new_images=0), "Wrong physical identity alias")
        banks[CROSS] = banks[quality["alias"]]
        generated = []
    stats = statistics(banks,study.groups(rows))
    independent = {a:gaussian_fid(banks[a],banks["reference"]) for a in ARMS}
    head.verify_numbers(stats["fids"],independent)
    head.verify_numbers({a:stats["fids"][a] for a in (STOCK,RAW)},{a:prior["fids"][a] for a in (STOCK,RAW)})
    head.verify_numbers(stats["contrasts"]["full_fit_minus_stock"],prior["contrasts"]["native_selected_minus_stock"])
    clock, times = clock_results(rows,plan,run)
    return dict(**stats, independent_fid=independent, n=len(rows),new_images=quality["new_images"],
                median_seconds=times, crossfit_over_stock_seconds=times[CROSS]/times[STOCK],
                crossfit_over_full_fit_seconds=times[CROSS]/times[RAW], full_fit_over_stock_seconds=times[RAW]/times[STOCK],
                full_winner=plan["full_winner"],crossfit_winner=plan["crossfit_winner"],execution_sha256=run,
                parent_result_sha256=digest(PARENT/"holdout_result.json"),parent_verified_sha256=digest(PARENT/"holdout.verified.sha256"),
                quality_sha256=digest(QUALITY),clock_sha256=digest(CLOCK),groups_sha256=plan["groups_sha256"],
                generation_sessions=dict(parent=prior["observed_calls"]["processes"],crossfit=generated),
                common_timing_session=clock["process"],warmups=3*len(plan["clock_arms"]),timed_calls=10*len(plan["clock_arms"]))


def report(result):
    fids, times = result["fids"], result["median_seconds"]
    names = {STOCK:"原始更新", RAW:result["full_winner"], CROSS:result["crossfit_winner"]}
    lines = ["# SANA 两折图像 FID 选型的独立部署确认", "",
             f"训练阶段在 120 条提示上按两折留出图像 FID 选中 `{names[CROSS]}`，全样本拟合最低点为 `{names[RAW]}`。"
             f"确认阶段采用相同的 400 条 MJHQ 提示、种子和真实图像，共新增 {result['new_images']} 张图。", "",
             "| 原生 NVFP4 配置 | FID400 | 单图耗时中位数（秒） |", "| --- | ---: | ---: |"]
    for a in ARMS:
        lines.append(f"| {names[a]} | {fids[a]:.8f} | {times[a]:.6f} |")
    lines.extend(["", "| 配对比较 | ΔFID400 | 删除组 t 区间（95%） |", "| --- | ---: | --- |"])
    descriptions = {"crossfit_minus_full_fit":"两折选型减全样本选型","crossfit_minus_stock":"两折选型减原始更新",
                    "full_fit_minus_stock":"全样本选型减原始更新"}
    for k,title in descriptions.items():
        c = result["contrasts"][k]
        lines.append(f"| {title} | {c['value']:+.8f} | [{c['t95'][0]:+.8f}, {c['t95'][1]:+.8f}] |")
    lines.extend(["", "三种逻辑配置共用十个按类别平衡的删除组，每组从每一类删除四条提示，并同步删除对应真实图像。"
                  "父实验已测量原始与全样本选型的普通 20 步轨迹；本次复用经核验的图像、特征和参照系。"
                  "该 400 条面板也用于此前的 SANA 实验。", "",
                  f"每个不同配置预热三次并计时十次，从缓存文本输入到 PIL 图像交错计时。"
                  f"两折选型相对原始更新和全样本选型的中位耗时比分别为 {result['crossfit_over_stock_seconds']:.6f} 和 "
                  f"{result['crossfit_over_full_fit_seconds']:.6f}。", "",
                  "普通生成与共同计时的进程标识分别记录在同目录 confirm_result.json 的 generation_sessions 和 "
                  "common_timing_session 字段。"])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","generate","time","evaluate","verify"))
    stage = p.parse_args().stage
    with (OUT/".confirm.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if stage == "prepare":
            prepare()
            return
        rows,spec,plan = design()
        require(read(PLAN) == plan, "Changed confirmation registration")
        run = binding(rows,spec,plan,physical=stage in ("generate","time"))
        if stage == "generate":
            generate(rows,spec,plan,run)
        elif stage == "time":
            measure_clock(rows,spec,plan,run)
        else:
            if stage == "verify":
                require(RESULT.is_file() and END.is_file(), "Missing published result or completion receipt")
            result = evaluate(rows,spec,plan,run)
            store_result(RESULT,result)
            report_file = OUT / "confirm_report.md"
            text = report(read(RESULT))
            if report_file.exists() or stage == "verify":
                require(report_file.read_text() == text, "Published report differs from frozen statistics")
            else:
                atomic_write_text(report_file,text)
            freeze(END,dict(protocol=digest(PLAN),result=digest(RESULT),report=digest(report_file),quality=digest(QUALITY),clock=digest(CLOCK),
                            parent=digest(PARENT/"holdout_completion.json")))
            if stage == "verify":
                atomic_write_text(OUT/"confirm.verified.sha256",digest(END)+"  "+source_file(END)+"\n")


if __name__ == "__main__":
    main()
