"""Read measured ordinary FID for the frozen SANA and FLUX generated-category selectors."""
import json
from pathlib import Path

import flux_supervisor_holdout as hold
import plot_fid_latency as chart
import plot_sana_large_real as sana256
from compare_flux_supervisors import read_feature, row_hash
from flux_dev_final5000 import timing_value

ROOT=chart.ROOT
RESULTS=chart.RESULTS
FOLDERS={
    ("sana",256):"large_real_supervisor_confirm256_v1", ("sana",2000):"radius_supervisor_verification2000_v1",
    ("flux",256):"supervisor_comparison256", ("flux",2000):"extended_supervisor_holdout",
}
read,digest,require=chart.read,chart.digest,chart.require


def registered_arms(model):
    root=RESULTS/model/FOLDERS[model,2000]
    if model=="sana":
        plan=root/"protocol.json"
        design=read(plan)
        parents={root.parent/"radius_supervisor_v1/selection.json":design["selection_sha256"],
                 root.parent/"stable_search400/design.json":design["parent_design_sha256"]}
        source=design["source_configurations"]["svd"]
        parents[Path(source["source_config"])]=source["config_sha256"]
        fit_source=root.parent/"direct_fid_v1/source.json"
        fit_record=read(fit_source)
        require(all(fit_record[k]==source[k] for k in ("config_sha256","state_fingerprint")),
                "SANA verification checkpoint differs from the SVD training checkpoint")
        gains={r:design["configurations"][k]["gains"] for r,k in design["roles"].items()
               if design["configurations"][k]["source"]=="svd"}
    else:
        plan=root/"selection.json"
        selection=read(plan)
        parents={ROOT/k:v for k,v in selection["input_sha256"].items()}
        design=read(root/"design.json")
        extension=design["extension"]
        parents[hold.SHARED/"protocol.json"]=extension["source_protocol_sha256"]
        parents[hold.SEARCH/"design.json"]=extension["search_design_sha256"]
        require(set(extension["selectors"])==set(selection["roles"]),"Changed registered FLUX gain roles")
        gains=selection["roles"]
    require(all(digest(p)==s for p,s in parents.items()),"Changed source for registered 2000-image gain arm")
    proofs=[plan,*parents]
    if model=="sana":
        proofs.append(fit_source)
    return gains,proofs


def _images(path,rows,reference=False):
    ids,bank,meta=chart.feature_data(path)
    require(ids.tolist()==[r["id"] for r in rows],f"Wrong feature row order at {path}")
    paths=(Path(r["reference_image"]) if reference else path.parent/"images"/(r["filename"]+".png") for r in rows)
    require(meta["image_hashes"]==[digest(p) for p in paths],f"Image bytes differ from features at {path}")
    return digest(path),bank


def _flux2000(root,rows,metrics):
    # The existing expanded holdout reader checks the frozen role/score/timing table.
    design,sel,end=[read(root/(name+".json")) for name in ("design","selection","confirmation")]
    arms,(refpath,refhash),_,manifest_hash=chart.flux_extended(root,design,sel,end,end)
    prior=read(hold.SHARED/"design.json")
    protocol=read(hold.SHARED/"protocol.json")
    require({k:v for k,v in design.items() if k!="extension"}==prior
            and prior["source"]==read(hold.SEARCH/"design.json")["source"]
            and manifest_hash==protocol["verification_manifest_sha256"]
            and protocol["verification_rows_sha256"]==row_hash(rows)
            and design["steps"]==4 and design["resolution"]==1024 and "5090" in read(hold.SEARCH/"device.json")["gpu"],
            "Wrong common ordinary FLUX verification setup")
    ref=read_feature(refpath,rows,refhash,dict(design["feature_policy"],source="real MJHQ"))[0]
    search=read(ROOT/"artifacts/data/search.json")
    require(digest(ROOT/"artifacts/data/search.json")==protocol["search_manifest_sha256"],"Changed native timing prompts")
    shared_clock=hold.SHARED/"latency.json"
    common=read(shared_clock)
    require(common["design_sha256"]==digest(hold.SHARED/"design.json"),"Shared native timing design changed")
    original=common["measurements"]
    baseline=next(k for k in end["timing"] if k!="official")
    report_rows=[]
    for key,arm in arms.items():
        if key=="official":
            continue
        gain=arm.parameters["gains"]
        block=baseline if gain==list(hold.BASE) else key
        src=shared_clock if block in original else root/"timing"/(block+".json")
        t=original[block] if block in original else read(src)
        require(t==end["timing"][block] and t["baseline" if gain==list(hold.BASE) else "chosen"]==arm.timing,
                "Final native timing differs from measured block")
        timing_value(arm.timing,gain,search)
        folder=arm.path.parent
        origin=folder.parents[2]
        x=hold.verified(folder,rows,design,read(folder/"fid.json"),"custom",origin)
        require(abs(metrics.fid((arm.feature_hash,x),(refhash,ref))-arm.fid)<1e-7,"Could not reproduce FLUX verification FID")
        r=chart.development_row("flux","verification",arm,len(rows),[s["id"] for s in rows],manifest_hash,4,
                                root/"confirmation.json",src,root/"selection.json")
        report_rows.append((r,arm.path))
    return report_rows,refpath,refhash


def _panel(model,n,metrics,rows):
    root=RESULTS/model/FOLDERS[model,n]
    report=read(root/"confirmation.json")
    generated=[]
    if (model,n)==("flux",2000):
        return _flux2000(root,rows,metrics)
    items=[]
    if model=="sana" and n==256:
        sana256.collect(chart,metrics,items,[],[])
        refpath=root.parent/"direct_fid_v1/confirm/real.npz"
        refhash=report["real_features_sha256"]
    elif model=="sana":
        chart.sana_radius2000(metrics,items,[],[])
        refpath=ROOT/report["reference"]
        refhash=report["reference_sha256"]
    else:
        chart.flux_confirmation256(metrics,items,[],[])
        refpath=hold.SEARCH/"confirm/real.npz"
        refhash=report["reference_sha256"]
    for item in items:
        p=json.loads(item["parameters_json"])
        if model=="sana" and n==256:
            path=(ROOT/p["quality_source"]).parent/"features.npz"
        elif model=="sana":
            if p["source"]!="svd":
                continue
            key=chart.gain_tag(p["gains"],6)
            path=ROOT/report["evidence"][key]["features"]
        else:
            if p["checkpoint"]!="custom":
                continue
            path=ROOT/p["source_directory"]/"features.npz"
            snapshot=read(path.parent/"config.json")
            require((snapshot["control"],snapshot["model"],snapshot["execution_kind"],snapshot["denoising_steps"],
                     snapshot["resolution"],snapshot["gains"])==("custom","flux","native",4,1024,p["gains"]),
                    "Wrong native FLUX gain checkpoint")
            seconds=read(ROOT/item["timing_source"])
            unit=p["gains"]==list(hold.BASE)
            t=seconds["measurements"]["custom"]["baseline" if unit else "chosen"] if "measurements" in seconds else seconds["chosen"]
            require(timing_value(t,p["gains"],read(ROOT/"artifacts/data/search.json"))==item["seconds"],"Changed FLUX timing prompts")
        generated.append((item,path))
    return generated,refpath,refhash


def inspect(model,n,policies,coverage):
    if (model,n) not in FOLDERS or set(policies)!={"ordinary","balanced"}:
        raise ValueError("Expected two frozen policies and a 256- or 2000-image native panel")
    root=RESULTS/model/FOLDERS[model,n]
    if n==2000:
        frozen,_=registered_arms(model)
        require(frozen==coverage,"Requested gains differ from registered 2000-image coverage")
    elif model=="sana":
        frozen=read(root/"protocol.json")["design"]["roles"]
    else:
        frozen,_=registered_arms(model)
    choices={}
    for policy,gain in policies.items():
        aliases=[name for name,point in frozen.items() if point==gain]
        choices[policy]=dict(status="pending" if aliases else "absent",gains=gain,registered_roles=aliases)
    result=dict(model=model,n=n,status="pending" if any(v["registered_roles"] for v in choices.values()) else "absent",
                policies=choices,completion=chart.rel(root/"confirmation.json"))
    if result["status"]=="absent" or not (root/"confirmation.json").is_file():
        return result
    panel=ROOT/"artifacts/data/search_confirm256.json" if n==256 else RESULTS/"fid_protocol/verification2000.json"
    rows=read(panel)
    require(len(rows)==n and len({r["id"] for r in rows})==n,"Wrong ordinary evaluation cohort")
    metrics=chart.FeatureMetrics(RESULTS/"reports/category_weighted_gain_transfer")
    measured,refpath,refhash=_panel(model,n,metrics,rows)
    real=_images(refpath,rows,True)
    require(real[0]==refhash,"Reference bytes changed")
    banks={}
    for item,path in measured:
        params=json.loads(item["parameters_json"])
        gain=params["gains"]
        same=[v for v in choices.values() if v["gains"]==gain and v["registered_roles"]]
        if not same:
            continue
        require(tuple(gain) not in banks,"Ambiguous outcome for a single physical gain")
        bank=_images(path,rows)
        require(bank[0]==params["features_sha256"] and item["quality_manifest_sha256"]==digest(panel)
                and abs(metrics.fid(bank,real)-item["fid"])<1e-7,"Gain FID or cohort fingerprint mismatch")
        banks[tuple(gain)]=bank
        for entry in same:
            entry.update(status="measured",fid=item["fid"],median_seconds=item["seconds"],role=params["roles"][0],
                         roles=params["roles"],feature_source=chart.rel(path),feature_sha256=bank[0],
                         reference_source=chart.rel(refpath),reference_sha256=real[0],timing_source=item["timing_source"],
                         timing_sha256=item["timing_sha256"],score_source=item["score_source"],score_sha256=item["score_sha256"],
                         manifest_sha256=item["quality_manifest_sha256"])
    count=sum(v["status"]=="measured" for v in choices.values())
    require(all(v["status"]!="pending" for v in choices.values()),"Completed report lacks a registered ordinary measurement")
    result["status"]=["absent","partial","measured"][count]
    if count==2:
        left,right=(choices[a] for a in ("balanced","ordinary"))
        groups,seed=(8,20261206) if n==256 else (10,20261207)
        same=left["gains"]==right["gains"]
        pair=(dict(difference=0.,approximate_t95=[0.,0.],groups=groups,seed=seed) if same else
              metrics.contrast(banks[tuple(left["gains"])],banks[tuple(right["gains"])],real,groups,seed))
        require(abs(pair["difference"]-(left["fid"]-right["fid"]))<1e-7,"Paired difference does not recover both FIDs")
        result["paired"]=dict(pair,contrast="balanced_minus_ordinary",identical_configuration=same)
    return result
