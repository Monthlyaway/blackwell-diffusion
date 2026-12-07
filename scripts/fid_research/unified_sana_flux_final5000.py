"""Publish same-cohort native SANA and FLUX-schnell controls after the frozen final gates."""
import argparse
import fcntl
import gc
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import flux_final5000 as flux
import sana_final5000 as sana
from blackwell_quant.evaluation import DEFAULT_ASSETS
from compare_flux_supervisors import read, row_hash
from direct_fid_query_cost import timing as quality_seconds
from flux_dev_final5000 import timing_value
from run_experiments import state_fingerprint
from search_fid_features import digest, fid_terms
from search_flux_gains import BASE, save

ROOT = flux.ROOT
COMMON = flux.PANELS/"unified_native_final5000/protocol.json"
POLICY = "b179f1c6282c430397318ffa5f65333f42a19b3de7db7587bf1aed5d3a0ddcce"
MODELS = {"sana":sana, "flux":flux}
CONTROLS = {"sana":("svd","i3"), "flux":("custom_unit","official")}
LABELS = {"svd":"SVD32", "i3":"I3 output-MSE", "custom_unit":"Custom SVD32", "official":"Official Nunchaku NVFP4",
          "selected":"FID-selected native NVFP4", "bf16":"BF16"}
TIMED = {"sana":flux.PANELS/"search400.json", "flux":ROOT/"artifacts/data/search.json"}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def proof(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def array_hash(x):
    require(x.dtype==np.float32 and x.ndim==2 and x.shape[1]==2048 and np.isfinite(x).all(), "Invalid clean Inception feature matrix")
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def frozen(path,obj,*,immutable=False):
    require(path.is_file() and read(path)==obj, f"Changed frozen upstream receipt: {path}")


def out(model):
    return MODELS[model].OUT.parent/"unified_native_final5000_v1"


def check_empty(root,allowed):
    if root.exists():
        require(all(p.name in allowed for p in root.iterdir()),f"Unregistered or conflicting generation files at {root}")


def register(model):
    common=read(COMMON)
    require(digest(COMMON)==POLICY,"Common terminal protocol changed")
    for k in ("final_manifest","corpus",model):
        ref=common["files"][k]
        require(digest(ROOT/ref["path"])==ref["sha256"],"Changed common final input "+k)
    rows=flux.final_rows()
    prior=MODELS[model].OUT
    require(prior/"protocol.json"==ROOT/common["files"][model]["path"],"Wrong prior study")
    spec=read(prior/"protocol.json")
    if model=="sana":
        spec=spec["design"]
        parent=sana.PARENT/"design.json"
        require(spec["controls"]==["svd","i3","bf16"] and digest(TIMED[model])==spec["timing_manifest_sha256"]
                and digest(parent)==spec["search400_design_sha256"] and read(parent)["sources"]==spec["source_configurations"]
                and row_hash(rows)==spec["ordered_rows_sha256"],
                "Unexpected SANA controls or timing group")
        for role,source in sana.SOURCES.items():
            config=source/"config.json"
            expected=spec["source_configurations"][role]
            require(digest(config)==expected["config_sha256"] and
                    state_fingerprint(read(config)["state_dir"])==expected["state_fingerprint"],"Changed SANA checkpoint "+role)
    else:
        parent=flux.SEARCH/"design.json"
        study=read(parent)
        require(spec["controls"]==["custom_unit","official","bf16"] and digest(TIMED[model])==study["search"]["sha256"]
                and digest(parent)==spec["search_design_sha256"] and flux.source_metadata("schnell",flux.CUSTOM)==study["source"]
                and study["feature_policy"]==spec["feature_policy"] and row_hash([r["id"] for r in rows])==spec["ordered_ids_sha256"],
                "Unexpected schnell controls or timing group")
    evaluator=DEFAULT_ASSETS/"inception-2015-12-05.pt"
    require(digest(evaluator)==spec["feature_policy"]["extractor_sha256"] and spec["feature_policy"]["mode"]=="clean"
            and spec["feature_policy"]["batch_size"]==8 and not spec["feature_policy"]["tf32"],"Changed Inception feature policy")
    scripts=[Path(__file__).resolve(),Path(MODELS[model].__file__),Path(__file__).with_name("search_flux_gains.py"),
             Path(__file__).with_name("search_gains.py"),Path(__file__).with_name("fit_stable_search.py"),
             Path(__file__).with_name("direct_fid_query_cost.py"),Path(__file__).with_name("flux_dev_final5000.py"),
             Path(__file__).with_name("promote_pixart.py"),Path(__file__).with_name("sana_radius_supervisor.py"),
             Path(__file__).with_name("sana_radius_holdout.py"),Path(__file__).with_name("compare_flux_supervisors.py"),
             ROOT/"scripts/paired_fid_sensitivity.py",ROOT/"scripts/single_image_io.py",ROOT/"scripts/search_fid_features.py"]
    if model=="sana":
        scripts.append(Path(flux.__file__))
        upstream_sources={p.name:digest(p) for p in scripts}
        require(all(upstream_sources[name]==v for name,v in spec["implementation"].items()),"Changed SANA final driver")
    else:
        holdout=Path(__file__).with_name("flux_supervisor_holdout.py")
        require(digest(holdout)==spec["holdout_driver_sha256"],"Changed schnell holdout driver")
        scripts.append(holdout)
    bind=dict(protocol=POLICY,model=model,controls=list(CONTROLS[model]),quality_manifest=proof(flux.MANIFEST),
              ordered_ids_sha256=row_hash([r["id"] for r in rows]),timing_manifest=proof(TIMED[model]),
              prior_protocol=proof(prior/"protocol.json"),parent_design=proof(parent),extractor=proof(evaluator),
              real_images=proof(ROOT/"artifacts/data/image_assets.json"),sources={str(p.relative_to(ROOT)):digest(p) for p in scripts})
    bind["layer_maps"]=([proof(sana.PARENT.parent/"direct_fid_v1/source.json")] if model=="sana" else
                        [proof(flux.SEARCH/k/"group_map.json") for k in ("custom","official")])
    require(len(rows)==spec["n"]==5000 and digest(flux.MANIFEST)==spec["panel_sha256"] and spec["resolution"]==1024
            and spec["steps"]==({"sana":20,"flux":4}[model]), "Invalid final panel or schedule")
    marker=out(model)/"implementation.json"
    if marker.is_file():
        frozen(marker,bind)
    else:
        check_empty(out(model),{".lock"})
        save(marker,bind,immutable=True)
    return rows,spec


def gate(model,spec,clock_rows):
    prior=MODELS[model].OUT
    marker=prior/"completion.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Awaiting completed final gate: {marker}")
    with patch.object(MODELS[model],"save",frozen):
        decision=(sana.freeze(spec,clock_rows) if model=="sana" else flux.freeze(spec))
    end=read(marker)
    require(end["selection_sha256"]==digest(prior/"selection.json") and decision["protocol_sha256"]==digest(prior/"protocol.json")
            and end["selected_role"]==decision["selected_role"], "Unmatched gate")
    if model=="sana":
        require(end["protocol_sha256"]==decision["protocol_sha256"],"SANA gate protocol changed")
    if decision["selected_role"] is None:
        require(end["status"]=="not_advanced" and end["n"]==0 and end.get("new_images",0)==0 and decision["gains"] is None,
                "Closed gate conflicts with final measurements")
        check_empty(prior,{".lock","protocol.json","selection.json","completion.json"})
        if model=="flux":
            require(end["holdout_sha256"]==decision["holdout_sha256"],"Unmatched closed schnell gate")
        return decision,{}
    report=read(prior/"confirmation.json")
    clock=read(prior/"latency.json")
    require(end["status"]=="measured" and end["n"]==report["n"]==spec["n"]
            and end["confirmation_sha256"]==digest(prior/"confirmation.json") and end["latency_sha256"]==digest(prior/"latency.json")
            and report["selection_sha256"]==clock["selection_sha256"]==end["selection_sha256"]
            and clock["design_sha256"]==report["design_sha256"]==digest(prior/"design.json")
            and report["selected_role"]==decision["selected_role"] and report["gains"]==decision["gains"]
            and set(report["scores"])==set(clock["measurements"]) and "selected" in report["scores"]
            and set(report["scores"])<=set((*CONTROLS[model],"selected","bf16"))
            and all(s["count"]==spec["n"] for s in report["scores"].values()), "Incomplete or incompatible measured prior")
    require(tuple(decision["gains"])!=BASE,"Promoted physical control cannot duplicate unit gains")
    if model=="flux":
        require(report["arm_directories"]=={
            role:str(arm_folder(model,prior,*role_info(model,role,decision)).relative_to(prior))
            for role in report["scores"]}, "Changed native final directories")
    else:
        configured=read(prior/"design.json")["configurations"]
        require(set(report["scores"])<=set(configured),"SANA role absent from final configuration")
    for role in set(CONTROLS[model])-set(report["scores"]):
        folder=arm_folder(model,prior,*role_info(model,role,decision))
        require(not folder.exists() or not any(p.is_file() for p in folder.rglob("*")),
                f"Upstream has unreported {role} generation files at {folder}")
    return decision,report["scores"]


def routed_controls(model,prior_roles):
    """A genuinely reported but corrupt source fails later verification; never regenerate it as a new arm."""
    prior=MODELS[model].OUT
    origins={r:(prior if r in prior_roles else out(model)) for r in CONTROLS[model]}
    origins.update({r:prior for r in ("selected","bf16") if r in prior_roles})
    return origins


def role_info(model,role,decision):
    gains=list(decision["gains"] if role=="selected" else BASE)
    if model=="sana":
        return ("svd" if role=="selected" else role),gains
    return ("custom" if role in ("selected","custom_unit") else role),gains


def arm_folder(model,root,kind,gains):
    if model=="sana":
        return root/kind/"final5000"/sana.tag(gains)
    if kind=="bf16":
        return root/"bf16/final5000"
    return root/kind/"final5000"/flux.label(gains)


def ref_path(model,root):
    return root/("svd/reference/final5000/real.npz" if model=="sana" else "final5000/real.npz")


def embedding_hash(model,rows):
    folder=ROOT/"artifacts/embeddings"/model
    return row_hash([digest(folder/(sana.encoder_cache_key(r)+".pt")) for r in rows])


def missing_design(model,spec,rows,timed,missing):
    prior=MODELS[model].OUT
    binding=dict(protocol_sha256=POLICY,implementation_sha256=digest(out(model)/"implementation.json"),
                 gate_sha256=digest(prior/"completion.json"),selection_sha256=digest(prior/"selection.json"),
                 final_manifest_sha256=spec["panel_sha256"],configurations={r:list(BASE) for r in missing},
                 feature_policy=spec["feature_policy"],steps=spec["steps"],resolution=1024,guidance=spec["guidance"],
                 generation_batch_size=1,hardware="NVIDIA GeForce RTX 5090 (SM120)",
                 embedding_sha256=embedding_hash(model,rows+timed[:13]),reference_archive_sha256=read(ROOT/"artifacts/data/image_assets.json")["files"][0]["sha256"])
    if model=="flux":
        binding.update(source=read(flux.SEARCH/"design.json")["source"],text_length=256)
    return binding


def check_runtime(model):
    flux.exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and "5090" in torch.cuda.get_device_name(),"Requires RTX 5090 SM120")
    if model=="sana":
        parent=read(sana.PARENT/"design.json")
        require(sana.make_plan(parent["data"])==parent,"SANA source, Triton, base or generation numerics changed")
    else:
        d=read(flux.SEARCH/"design.json")
        require(flux.source_metadata("schnell",flux.CUSTOM)==d["source"]
                and all(version(k)==v for k,v in d["package_versions"].items())
                and all(digest(ROOT/k)==v for k,v in d["source_sha256"].items())
                and all(digest(ROOT/"artifacts/models/flux"/k)==v for k,v in d["base_component_hashes"].items())
                and {k:os.environ.get(k) for k in d["feature_policy"]["blas_thread_environment"]}==d["feature_policy"]["blas_thread_environment"]
                and d["generator_tf32"]==dict(cudnn=torch.backends.cudnn.allow_tf32,matmul=torch.backends.cuda.matmul.allow_tf32),
                "FLUX checkpoint, scorer or generation numerics changed")
    torch.set_num_threads(4)


def generate(model,spec,rows,timed,missing):
    root=out(model)
    if not (root/"design.json").is_file():
        check_empty(root,{".lock","implementation.json"})
    check_runtime(model)
    image_archive=sana.complete_references(rows)
    sana.encode_manifest(model,rows+timed[:13])
    design=missing_design(model,spec,rows,timed,missing)
    require(image_archive==design["reference_archive_sha256"],"Original MJHQ archive changed")
    save(root/"design.json",design,immutable=True)
    dsha=digest(root/"design.json")
    for role in missing:
        kind,gains=role_info(model,role,{})
        folder=arm_folder(model,root,kind,gains)
        tp=root/"timings"/(kind+".json")
        if (folder/"fid.json").is_file() and tp.is_file():
            continue
        if model=="sana":
            exp=sana.Experiment("sana",root/kind,sana.SOURCES[kind])
            require(exp.feature_policy==spec["feature_policy"] and len(exp.layers)==200,"SANA runtime differs")
            if not (folder/"fid.json").is_file():
                with sana.ieee_scoring(exp):
                    # Study uses one canonical real archive even when I3 is the only missing arm.
                    real=flux.cache_features(ref_path(model,root),exp.evaluator,rows,[Path(r["reference_image"]) for r in rows],
                                             spec["feature_policy"],{"source":"real MJHQ"})
                    identity=dict(source=kind,design_sha256=dsha,down_backend="native",selection_sha256=design["selection_sha256"])
                    sana.evaluate(exp,"final5000",rows,gains,real,identity)
            if not tp.is_file():
                save(tp,dict(design_sha256=dsha,warmup=3,repeats=10,measurements=sana.measure(exp,[gains],timed)),immutable=True)
        else:
            exp=flux.Campaign(SimpleNamespace(output=root,model="schnell"),design,design["source"],kind)
            if not (folder/"fid.json").is_file():
                exp.score("final5000",rows,gains)
            if not tp.is_file():
                save(tp,dict(design_sha256=dsha,raw=exp.benchmark(timed,gains)),immutable=True)
        del exp
        gc.collect()
        torch.cuda.empty_cache()


def read_arm(model,root,role,gains,kind,rows,timed,spec,design,real,ref_sha,selection_sha,previous):
    folder=arm_folder(model,root,kind,gains)
    cfg_file=folder/("deployment.json" if model=="sana" else "config.json")
    dh=digest(root/"design.json")
    cfg,score=read(cfg_file),read(folder/"fid.json")
    require(read(folder/"manifest.json")==rows and score["count"]==len(rows) and
            (previous is None or previous==score) and cfg["design_sha256"]==dh,"Final arm manifest/score/config mismatch")
    physically={}
    if model=="sana":
        require(cfg==dict(source=kind,count=len(rows),gains=gains,design_sha256=dh,down_backend="bf16" if role=="bf16" else "native",
                          selection_sha256=selection_sha) and read(folder/"gains.json")==score["gains"]==gains,"Wrong SANA deployment")
        origin=root/kind/"source.json"
        src=read(origin)
        if role!="bf16":
            expected=spec["source_configurations"][kind]
            source_cfg=read(sana.SOURCES[kind]/"config.json")
            require(src["config_sha256"]==expected["config_sha256"]==digest(sana.SOURCES[kind]/"config.json")
                    and src["state_fingerprint"]==expected["state_fingerprint"]==source_cfg["state_fingerprint"]
                    and src["model"]=="sana" and src["source"]==str(sana.SOURCES[kind].resolve()) and
                    (src["resolution"],src["steps"],src["feature_policy"])==(1024,20,spec["feature_policy"])
                    and len(src["layers"])==200 and src["layers"]==read(sana.PARENT.parent/"direct_fid_v1/source.json")["layers"]
                    and src["generator_sha256"]==digest(Path(sana.__file__).with_name("search_gains.py")),
                    "SANA source checkpoint does not match registered arm")
            physically=dict(state_fingerprint=src["state_fingerprint"],checkpoint_config=proof(sana.SOURCES[kind]/"config.json"),
                            layers_sha256=row_hash(src["layers"]))
        else:
            require(src["model"]=="sana" and src["execution_kind"]=="bf16" and src["source_config_sha256"]==spec["bf16_source_sha256"]
                    and src["generator_sha256"]==digest(Path(sana.__file__)) and src["feature_policy"]==spec["feature_policy"],
                    "Wrong BF16 reference")
            physically=dict(bf16_source_sha256=spec["bf16_source_sha256"])
        meta=dict(source=digest(origin),gains=gains)
        clockfile=root/"timings"/(kind+".json")
        bench=read(clockfile); key=sana.tag(gains)
        require(bench["design_sha256"]==dh and bench["warmup"]==3 and bench["repeats"]==10,"Wrong SANA timing configuration")
        clock=sana.validate_time(bench["measurements"][key],timed)
    else:
        require(score["ref_features_sha256"]==ref_sha and score["control"]==kind,"Wrong FLUX reference or control")
        meta=dict(config_sha256=digest(cfg_file))
        if role=="bf16":
            require(cfg==dict(design_sha256=dh,source_sha256=spec["bf16_source_sha256"],model="flux",execution_kind="bf16",generation_batch_size=1,
                              denoising_steps=4,resolution=1024,text_length=256,guidance=0.,sample_count=len(rows)),"Wrong BF16 config")
            physically=dict(bf16_source_sha256=spec["bf16_source_sha256"])
            clockfile=folder/"latency.json"; clock=read(clockfile); key="bf16"
            require(clock["design_sha256"]==dh,"Unmatched BF16 timing")
            timing_value(dict(clock,gains=gains),gains,timed)
        else:
            src=design["source"]
            require(score["gains"]==gains and cfg==dict(model="flux",execution_kind="native",execution_system="nunchaku_fused_flux_v2",
                    denoising_steps=4,encoder_provenance=src["official"]["encoder_provenance"],generation_batch_size=1,resolution=1024,
                    guidance=0.,max_sequence_length=256,gains=gains,control=kind,design_sha256=dh,sample_count=len(rows)),
                    "Wrong ordinary native FLUX deployment")
            gm=root/kind/"group_map.json"
            require(read(gm)==read(flux.SEARCH/kind/"group_map.json") and len(read(gm))==304,"Changed native FLUX groups")
            physically=dict(native_base=src["official"]["native_checkpoint_sha256"],groups_sha256=digest(gm))
            if kind=="custom":
                physically["state_fingerprint"]=src["custom"]["state_fingerprint"]
            clockfile=root/"timings"/(kind+".json"); bench=read(clockfile)
            key="chosen" if role=="selected" else "baseline"
            require(bench["design_sha256"]==dh,"Wrong FLUX timing configuration")
            clock=bench["raw"][key]; timing_value(clock,gains,timed)
    bank=sana.picture_features(folder/"features.npz",rows,score["features_sha256"],dict(spec["feature_policy"],**meta),
                              [folder/"images"/(r["filename"]+".png") for r in rows])
    terms=fid_terms(bank,real)
    require(all(np.isfinite(score[k]) and abs(v-score[k])<1e-7 for k,v in terms.items()),"Failed to replay FID components")
    qp=folder/"samples.jsonl"
    quality_seconds(qp,rows)
    physically["precision"]="bf16" if role=="bf16" else "nvfp4"
    return dict(label=LABELS[role],gains=gains if role!="bf16" else None,fid=score["fid"],
                feature_path=str((folder/"features.npz").relative_to(ROOT)),feature_sha256=score["features_sha256"],
                feature_array_sha256=array_hash(bank),config=proof(cfg_file),source=proof(folder/"fid.json"),quality_receipts=proof(qp),
                physical=physically,median_seconds=clock["median_seconds"],samples=clock["samples"],warmup=3,repeats=10,
                timing_source=str(clockfile.relative_to(ROOT)),timing_sha256=digest(clockfile),timing_arm=key,source_study=str(root.relative_to(ROOT)))


def check_design(model,root,rows,timed,spec,decision,missing):
    if root==out(model):
        frozen(root/"design.json",missing_design(model,spec,rows,timed,missing))
        return
    design=read(root/"design.json")
    require(design["selection_sha256"]==digest(root/"selection.json") and "5090" in design["device"],
            "Original design not bound to final choice and 5090 hardware")
    if model=="sana":
        require(design["protocol_sha256"]==digest(root/"protocol.json") and design["manifest_sha256"]==digest(flux.MANIFEST)
                and design["features"]==spec["feature_policy"] and design["embedding_content_sha256"]==embedding_hash(model,rows+timed[:13])
                and all(design["configurations"][r]==dict(source=role_info(model,r,decision)[0],gains=role_info(model,r,decision)[1])
                        for r in design["configurations"]), "SANA final deployment identity changed")
    else:
        require(design["final_manifest_sha256"]==digest(flux.MANIFEST) and design["protocol_sha256"]==digest(root/"protocol.json")
                and design["embedding_sha256"]==embedding_hash(model,rows) and design["source"]==read(flux.SEARCH/"design.json")["source"]
                and design["feature_policy"]==spec["feature_policy"] and design["driver_sha256"]==digest(Path(flux.__file__))
                and all(design[k]==spec[k] for k in ("steps","resolution","text_length","guidance"))
                and design["reference_archive_sha256"]==read(ROOT/"artifacts/data/image_assets.json")["files"][0]["sha256"],
                "FLUX final deployment identity changed")


def run(model,evaluate):
    dest=out(model); prior=MODELS[model].OUT
    marker=dest/"completion.json"
    if not evaluate and not marker.is_file():
        raise FileNotFoundError(f"Awaiting common final receipt: {marker}")
    if not (dest/"implementation.json").is_file():
        raise FileNotFoundError(f"Register {model} before measurement")
    rows,spec=register(model)
    timed=flux.load_manifest(TIMED[model])
    decision,past=gate(model,spec,timed)
    origins=routed_controls(model,past)
    missing=[r for r in CONTROLS[model] if origins[r]==dest]
    if not missing:
        check_empty(dest,{".lock","implementation.json","completion.json"})
    roles={}
    refs={}
    real_paths=[Path(r["reference_image"]) for r in rows]
    img_hash=None
    original_latency=read(prior/"latency.json")["measurements"] if past else {}
    for root in (prior,dest):
        if root not in origins.values():
            continue
        if root==dest and not marker.is_file():
            generate(model,spec,rows,timed,missing)
        if img_hash is None:
            img_hash=row_hash([digest(p) for p in real_paths])
        check_design(model,root,rows,timed,spec,decision,missing)
        design=read(root/"design.json")
        ref=ref_path(model,root); refsha=digest(ref)
        bank=sana.picture_features(ref,rows,refsha,dict(spec["feature_policy"],source="real MJHQ"),real_paths)
        if root==prior:
            require(read(prior/"confirmation.json")["reference_sha256"]==refsha and
                    (model!="sana" or design["reference_hashes_sha256"]==img_hash),"Changed upstream final reference bank")
        refs[root]=dict(path=str(ref.relative_to(ROOT)),sha256=refsha,array_sha256=array_hash(bank))
        for role,location in origins.items():
            if location!=root:
                continue
            kind,gains=role_info(model,role,decision)
            arm=read_arm(model,root,role,gains,kind,rows,timed,spec,design,bank,refsha,digest(prior/"selection.json"),past.get(role))
            if root==prior:
                clock=original_latency[role]
                require(clock["samples"]==arm["samples"] and clock["median_seconds"]==arm["median_seconds"],
                        "Published upstream latency and raw samples differ")
            arm["reference"]=refs[root]
            roles[role]=arm
    ref=next(iter(refs.values()))
    # Two writers may store different NPZ metadata, but a merged final cohort requires identical reference features.
    require(all(r["array_sha256"]==ref["array_sha256"] for r in refs.values()),"Incompatible reference features across sources")
    common=dict(model=model,status="measured" if missing else "inherited",n=len(rows),steps=spec["steps"],resolution=1024,selected_role=decision["selected_role"],
                new_images=len(missing)*len(rows),generated_roles=missing,source_study=str((dest if missing else prior).relative_to(ROOT)),
                protocol_sha256=POLICY,implementation_sha256=digest(dest/"implementation.json"),design=proof((dest if missing else prior)/"design.json"),
                gate_sources={k:proof(prior/(k+".json")) for k in ("protocol","selection","completion")},
                common_manifest_sha256=digest(flux.MANIFEST),ordered_ids_sha256=row_hash([r["id"] for r in rows]),
                reference_feature_path=ref["path"],reference_archive_sha256=ref["sha256"],reference_array_sha256=ref["array_sha256"],
                reference_images_sha256=img_hash,roles=roles)
    if marker.is_file():
        frozen(marker,common)
    else:
        save(marker,common,immutable=True)
    return read(marker)


def verify(model):
    return run(model,evaluate=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=tuple(MODELS))
    p.add_argument("stage",choices=("register","evaluate","verify"))
    args=p.parse_args()
    directory=out(args.model)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/".lock").open("a+b") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=="register":
            register(args.model)
            print("Registered",args.model)
        else:
            report=run(args.model,args.stage=="evaluate")
            print(report["status"],report["n"],{k:v["fid"] for k,v in report["roles"].items()})
