"""Matched SANA FID400 for BF16, BF16 text K/V, native SVD32 and frozen FID-selected native controls."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from blackwell_quant.research.scope_control import install_scope, protected_text_kv
from blackwell_quant.runtime import target_layers
import sana_centered_key_final5000 as upstream
from compare_flux_supervisors import read_feature

masked, centered, study = upstream.masked, upstream.centered, upstream.study
read, digest, record, require = upstream.read, upstream.digest, upstream.record, upstream.require
ROOT = study.ROOT
PARENT = centered.PARENT
OUT = PARENT.parent/"matched_scope_confirm400_v1"
BF16, MIXED, BASE, MASKED, CENTERED = "bf16","bf16_text_kv","baseline","masked","centered"
ROLES = (BF16,MIXED,BASE,MASKED,CENTERED)
NEW = (BF16,MIXED)
NATIVE = {BF16:0,MIXED:160,BASE:200,MASKED:200,CENTERED:200}


def register():
    _,rows,design=masked.load_panels()
    impl=read(PARENT/"fid_implementation.json")
    contract=read(centered.OUT/"fid_protocol.json")
    bf=study.CONFIG.parent.parent/"bf16/config.json"
    bf_cfg=read(bf)
    cfg=read(study.CONFIG)
    meta=read(study.CONFIG.with_name("layer_metadata.json"))
    require(len(meta)==200 and sum(protected_text_kv(n) for n in meta)==40
            and all(v["execution_kind"]=="native_nvfp4" and v["rank"]==32 for v in meta.values()),"Wrong archived SVD32 coverage")
    require(bf_cfg["model"]=="sana" and bf_cfg["execution_kind"]=="bf16" and bf_cfg["state_dir"] is None
            and (bf_cfg["batch_size"],bf_cfg["resolution"],bf_cfg["denoising_steps"])==(1,1024,20)
            and bf_cfg["runtime_sha256"]==cfg["runtime_sha256"] and bf_cfg["encoder_provenance"]==cfg["encoder_provenance"]
            and digest(study.CONFIG)==impl["source_config_sha256"]==design["source_config_sha256"]
            and digest(PARENT/"fid_implementation.json")==contract["parent_implementation_sha256"]
            and impl["scorer"]==study.policy() and Counter(r["category"] for r in rows).most_common()[0][1]==40 and len(rows)==400,
            "Unmatched BF16, native or scorer sources")
    spec=dict(n=400,model="SANA-1.6B",manifest_sha256=digest(PARENT/"confirm400.json"),ordered_rows_sha256=study.objhash(rows),
              real_sha256=impl["reference_hashes"]["confirm"],scorer=impl["scorer"],settings=design["deployment"],gen_tf32=dict(cudnn=True,matmul=False),
              parent_design_sha256=digest(PARENT/"design.json"),parent_implementation_sha256=digest(PARENT/"fid_implementation.json"),
              centered_protocol_sha256=digest(centered.OUT/"fid_protocol.json"),bf16_config_sha256=digest(bf),svd32_config_sha256=digest(study.CONFIG),
              protected_layers=sorted(n for n in meta if protected_text_kv(n)),native_projections=NATIVE,role_order=list(ROLES),
              generation="Generate full BF16 and original BF16 text K/V with SVD32 on the other 160 projections using the registered 400 ordinary matched prompts/seeds. Reuse baseline and physical FID128 winners from their verified ordinary FID400 runs.",
              comparison="Report all distinct pairs, later minus earlier in role order. FID component sums and ten paired category-balanced omitted-group FIDs yield t(9) prompt-sensitivity intervals. The two additional controls do not change either optimizer's selection.",
              timing="One fresh randomized interleaved session on the first 13 rows; 3 warmups and 10 synchronized batch-one calls per distinct deployment. Cached embeddings through PIL, excluding model loading, weight selection and PNG saving.")
    path=OUT/"protocol.json"
    if not path.exists():
        require(not any(p.exists() for p in [PARENT/"confirm400/execution.json",centered.OUT/"confirm400/execution.json",OUT/"execution.json"]),
                "Register before the first applicable FID400 generation")
    record(path,spec,immutable=True)
    return rows,spec


def bind():
    files=[Path(__file__).resolve(),Path(upstream.__file__),Path(masked.__file__),Path(centered.__file__),Path(study.__file__),
           Path(upstream.ordinary.__file__),ROOT/"src/blackwell_quant/research/scope_control.py",ROOT/"src/blackwell_quant/runtime.py",
           ROOT/"scripts/search_fid_features.py"]
    record(OUT/"implementation.json",dict(protocol_sha256=digest(OUT/"protocol.json"),
           sources={str(p.relative_to(ROOT)):digest(p) for p in files}),immutable=True)


def select_rows(locked, impl, spec):
    weights={BF16:study.objhash(dict(scope=BF16,model_files=impl["model_files_sha256"])),
             MIXED:study.objhash(dict(scope=MIXED,native_state=impl["state_fingerprint"],model_files=impl["model_files_sha256"],
                                      bf16=spec["protected_layers"])),
             BASE:locked["roles"]["baseline"], MASKED:locked["roles"]["parent"], CENTERED:locked["roles"][locked["selected"]]}
    unique=centered.new_arms(ROLES,weights,set())
    actual={weights[a]:a for a in unique}
    return dict(roles={r:actual[weights[r]] for r in ROLES},arms=unique,physical={a:weights[a] for a in unique},
                original_centered_role=locked["selected"],gains={BASE:[0.,0.],MASKED:locked["parent_gains"],CENTERED:locked["gains"]},
                owner={BASE:"parent",MASKED:"parent",CENTERED:"parent" if locked["selected"]=="parent" else "centered"},
                masked_selection_sha256=locked["parent_fid128_sha256"],centered_selection_sha256=locked["centered_fid128_sha256"],
                parent_confirmation_sha256=locked["parent_fid400_sha256"],centered_confirmation_sha256=locked["centered_confirmation_sha256"],
                implementation_sha256=digest(OUT/"implementation.json"))


def cover(name, layers):
    kinds={n:("bf16" if name==BF16 else "bf16_protected" if name==MIXED and protected_text_kv(n) else "native_nvfp4") for n in layers}
    return dict(native=sum(v=="native_nvfp4" for v in kinds.values()),bf16=sum(v.startswith("bf16") for v in kinds.values()),
                total=len(kinds),layer_status_sha256=study.objhash(kinds))


class Deployment:
    def __init__(self,selection,orig,new,impl):
        state=ROOT/read(study.CONFIG)["state_dir"]
        meta=read(study.CONFIG.with_name("layer_metadata.json"))
        points={a:(selection["owner"][a],selection["gains"][a]) for a in selection["arms"] if a not in NEW}
        self.quant=centered.SwitchWeights(orig,new,impl,points,selection["physical"])
        self.controls={}
        self.coverage={a:cover(a,meta) for a in selection["arms"]}
        for name in NEW:
            pipe=study.load_pipeline("sana")
            original=target_layers(pipe.transformer)
            require(set(original)==set(meta) and all(v.weight.dtype==torch.bfloat16 for v in original.values())
                    and pipe.vae.dtype==torch.bfloat16 and pipe.transformer.dtype==torch.bfloat16,"Unexpected source BF16 coverage")
            protected={n:v for n,v in original.items() if protected_text_kv(n)}
            del original
            if name==MIXED:
                installed=install_scope(pipe.transformer,state,"sana","text_kv_bf16")
                require(set(installed)==set(meta) and all(installed[n]==meta[n] for n in meta if n not in protected)
                        and all(installed[n]["original_module_restored"] and installed[n]["execution_kind"]=="bf16_protected"
                                and pipe.transformer.get_submodule(n) is layer for n,layer in protected.items()),
                        "SANA mixed scope does not match the registered original BF16 K/V and native SVD32 remainder")
            pipe.transformer.eval().requires_grad_(False)
            pipe.vae.eval().requires_grad_(False)
            self.controls[name]=pipe
        self.current=None

    def activate(self, arm):
        if arm not in NEW:
            self.quant.activate(arm)
        self.current=arm

    def image(self, arm, row):
        require(self.current==arm,"Incorrect active SANA deployment")
        if arm in NEW:
            return study.generate_one(self.controls[arm],"sana",row,1024,20)
        return self.quant.image(arm,row)


def statistics(banks,real,labels):
    counts=Counter(labels.tolist())
    require(set(counts)==set(range(10)) and len(set(counts.values()))==1 and len(labels)==len(real)
            and len(real)>2 and all(x.shape==real.shape for x in banks.values()),"Unmatched FID400 features or paired groups")
    full={}; drops={}
    for a,x in banks.items():
        full[a]=study.fid_terms(x,real)
        drops[a]=[study.fid_terms(x[labels!=g],real[labels!=g])["fid"] for g in range(10)]
    contrasts={}
    for i,a in enumerate(banks):
        for b in list(banks)[:i]:
            diff=full[a]["fid"]-full[b]["fid"]
            d=np.asarray(drops[a])-np.asarray(drops[b])
            se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
            width=float(t.ppf(.975,9)*se)
            contrasts[a+"_minus_"+b]=dict(candidate=a,control=b,delta=diff,delete_group_deltas=d.tolist(),
                                           se=se,approximate_t95=[diff-width,diff+width])
    return dict(scores=full,deleted_fids=drops,contrasts=contrasts)


def run(stage):
    rows,spec=register()
    bind()
    if stage=="prepare":
        return
    search,confirm,orig,new,impl,contract=centered.prepare()
    require(confirm==rows,"Changed SANA FID400 cohort")
    locked=upstream.freeze(search,rows,impl,contract)
    sel=select_rows(locked,impl,spec)
    record(OUT/"selection.json",sel,immutable=True)
    arms=sel["arms"]
    old=read(centered.OUT/"confirmation.json")
    baseline=read(PARENT/"confirm400/execution.json")
    evidence={k:baseline[k] for k in ("gpu","embeddings_sha256","references_sha256")}
    require(evidence["embeddings_sha256"]==masked.embedding_hash(rows) and evidence["references_sha256"]==spec["real_sha256"],
            "Mismatched SANA conditioning or references")
    replay=stage=="verify" or (OUT/"confirmation.json").exists()
    live=None
    if not replay:
        centered.device_binding("confirm",rows,evidence)
        live=Deployment(sel,orig,new,impl)
    meta=read(study.CONFIG.with_name("layer_metadata.json"))
    coverage={a:cover(a,meta) for a in arms}
    require(all(coverage[a]["native"]==NATIVE[a] for a in arms) and (live is None or coverage==live.coverage),"Incomplete scope coverage")
    ex=dict(**evidence,protocol_sha256=digest(OUT/"protocol.json"),selection_sha256=digest(OUT/"selection.json"),
            arms=arms,new_arms=list(NEW),coverage=coverage,physical=sel["physical"],ordered_rows_sha256=study.objhash(rows))
    record(OUT/"execution.json",ex,immutable=True)
    run_sha=digest(OUT/"execution.json")
    folder=OUT/"ordinary"
    fresh,observed=study.measure(folder,rows,list(NEW),run_sha,spec["scorer"],live)
    real=fresh.pop("reference")
    banks,proofs=dict(fresh),{a:dict(feature=str((folder/"features"/(a+".npz")).relative_to(ROOT)),
                             sha256=observed["feature_sha256"][a],run=run_sha) for a in NEW}
    donor_ref=PARENT/"confirm400/features/reference.npz"
    p=read(PARENT/"confirmation.json")
    archived,_=read_feature(donor_ref,rows,p["feature_sha256"]["reference"],dict(spec["scorer"],source="reference",run=p["run"]))
    require(np.array_equal(real,archived),"Different reference feature realization in SANA control panels")
    for a,role in ((BASE,"baseline"),(MASKED,"parent"),(CENTERED,locked["selected"])):
        if a not in arms:
            continue
        proof=old["features"][role]
        x,_=read_feature(ROOT/proof["feature"],rows,proof["sha256"],dict(spec["scorer"],run=proof["run"]))
        require(old["roles"][role]==sel["physical"][a] and x.dtype==np.float32,"Wrong reused physical SANA FID400 bank")
        banks[a],proofs[a]=x,proof
    require(list(banks)==arms,"Unmatched unique SANA arms")
    summary=statistics(banks,real,study.groups(rows))
    for role,old_role in ((BASE,"baseline"),(MASKED,"parent"),(CENTERED,locked["selected"])):
        require(abs(summary["scores"][sel["roles"][role]]["fid"]-old["scores"][old_role]["fid"])<1e-7,"Reused SANA FID400 differs")
    if replay:
        require((OUT/"latency.json").is_file(),"Missing control-panel timing")
    times=study.benchmark(OUT,live,rows,arms,run_sha)
    report=dict(n=400,run=run_sha,coverage=coverage,roles=sel["roles"],physical=sel["physical"],sources=proofs,
                selection_sha256=ex["selection_sha256"],reference_sha256=observed["feature_sha256"]["reference"],
                donor_reference_sha256=p["feature_sha256"]["reference"],new_images=800,new_generation=observed,
                group_assignments_sha256=study.objhash(study.groups(rows).tolist()),median_seconds=times,
                latency_sha256=digest(OUT/"latency.json"),speedup_vs_bf16={a:times[BF16]/times[a] for a in arms},**summary)
    if replay:
        previous=read(OUT/"confirmation.json")
        require(all(previous[k]==v for k,v in report.items() if k not in (*summary,"new_generation"))
                and masked.same_report(previous["new_generation"],observed) and masked.close_scores(previous["scores"],summary["scores"])
                and set(previous["contrasts"])==set(summary["contrasts"]),"Scope FID400 or timing receipts disagree")
        upstream.check_contrast(summary["deleted_fids"],previous["deleted_fids"])
        for k,d in summary["contrasts"].items():
            q=previous["contrasts"][k]
            require(all(q[a]==d[a] for a in ("candidate","control")),"Changed scope contrast orientation")
            upstream.check_contrast({a:v for a,v in d.items() if a not in ("candidate","control")},
                                    {a:v for a,v in q.items() if a not in ("candidate","control")})
    else:
        record(OUT/"confirmation.json",report,immutable=True)
    record(OUT/"completion.json",dict(status="measured",n=400,new_images=800,run=run_sha,selection_sha256=ex["selection_sha256"],
           confirmation_sha256=digest(OUT/"confirmation.json"),latency_sha256=report["latency_sha256"]),immutable=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","run","verify"))
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
