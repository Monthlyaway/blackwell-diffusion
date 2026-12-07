"""Audit R8/16/32 PixArt states and choose a single R16-based K/V rank map on calibration only."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open
from atomic_metadata import atomic_write_text
from blackwell_quant.artifacts import expand_state
from blackwell_quant.native import build_native
from blackwell_quant.quantizer import nvfp4
from flux_dev_packed_weight_audit import PACK, check_tile, packed_rows, packed_vector
from pixart_archive_physical_identity import checkpoint
from pixart_archive_rank_features import OUT
from pixart_archive_screen import OUT as SCREEN, ROOT, digest, read, require
from pixart_terminal_scale import E2M1
from pixart_text_kv_mask import load, text_views
from sana_masked_attention_replay import sdpa

D, HEADS = 1152, 16
RANKS = (8, 16, 32)
CAL = ROOT / "artifacts/calibration/pixart"
MODEL = ROOT / "artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
SPLITS = ("activations", "heldout_activations")
ARMS = {"r8": (8,8), "r16": (16,16), "r32": (32,32), "K32": (32,16), "V32": (16,32)}


def save(name, obj):
    atomic_write_text(OUT/name, json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n")


def rms(x):
    return x.double().square().mean().sqrt().item()


def bank(archives):
    calibration, costs = {}, {}
    names = sorted(archives[16][1])
    require(len(names)==280 and all(set(d[1])==set(names) for d in archives.values()),"Expected 280 shared projections")
    hist, geometry = defaultdict(lambda: defaultdict(list)), {}
    smooth_disagreement = defaultdict(int)
    for filename in names:
        layer=filename.removesuffix(".pt")
        family=layer.split(".",2)[2]
        hyperparameters, selected_smoothing = {}, {}
        for rank,(directory,fingerprints) in archives.items():
            path=directory/filename
            require(digest(path)==fingerprints[filename], str(path))
            state=load(path)
            require(state["layer"]==layer and state["method"]==f"svd_iter_r{rank}" and
                    state["config"]["effective_rank"]==state["down"].shape[0]==state["up"].shape[1]==rank,layer)
            hyperparameters[rank]={k:v for k,v in state["requested_config"].items() if k not in ("method","rank")}
            selected_smoothing[rank]=(state["config"]["smoothing_alpha"],state["config"]["smoothing_beta"])
            n,k=state["weight_shape"]
            if family not in geometry:
                sh=load(CAL/SPLITS[0]/filename)["token_info"]["shapes"]
                require(len(sh)==1 and sh[0][0]==2 and sh[0][-1]==k,"Unexpected CFG input geometry")
                geometry[family]=sh[0]
            m=math.ceil(math.prod(geometry[family][:-1])/256)*256
            n_pad,k_pad=math.ceil(n/128)*128,math.ceil(k/128)*128
            physical=max(16,math.ceil(rank/16)*16)
            costs.setdefault(layer,{})[rank]=dict(bytes=2*physical*(n_pad+k_pad),
                                                   rank_mac_per_20_steps=20*m*physical*(n_pad+k_pad),
                                                   logical_rank=rank,physical_rank=physical)
            calibration.setdefault(layer,{})[rank]={split:state["metrics"][split]["relative_mse"] for split in ("calibration","heldout")}
            hist[family][rank].append(calibration[layer][rank]["heldout"])
        require(hyperparameters[8]==hyperparameters[16]==hyperparameters[32],"Ranks differ in requested calibration settings")
        smooth_disagreement[family] += int(selected_smoothing[16] != selected_smoothing[32])
    families={}
    for fam,h in hist.items():
        a,b=torch.tensor(h[16],dtype=torch.float64),torch.tensor(h[32],dtype=torch.float64)
        families[fam]=dict(layers=len(a),r32_better=int((b<a).sum()),r8_mean=sum(h[8])/len(a),
                           r16_r32_different_smoothing=smooth_disagreement[fam],
                           r16_mean=a.mean().item(),r32_mean=b.mean().item(),
                           input_shape_with_cfg=geometry[fam])
    return names,calibration,costs,families


def matrices(state,bias,W):
    cfg=state["config"]
    require(state["permutation"] is None and not cfg["spatial_rounding"] and cfg["activation_outer"]=="unit"
            and not cfg["activation_round_scale_first"],"Rank model activation policy changed")
    m=build_native(**{k:state[k] for k in ("residual","down","up","smooth","permutation","scales","global_scale")},
                   bias=bias,outer="unit")
    packed=m.native
    q,s=packed.qweight,packed.wscales
    check_tile(q,s,3)
    codes,micros=packed_rows(q,s,torch.arange(D))
    require(torch.equal(PACK.pack_weight(codes.clone()),q) and
            torch.equal(PACK.pack_scale(micros.bfloat16(),16).view(torch.uint8),s.view(torch.uint8)), "FP4 pack roundtrip")
    levels=torch.tensor(E2M1)[codes.long()].view(D,-1,16)
    residual=(levels*micros.float()[...,None]).reshape(D,D)
    sm=packed_vector(packed.smooth_factor).float()
    def lr(name,down):
        t=getattr(packed,name)
        logical=PACK.unpack_lowrank_weight(t,down=down)
        require(torch.equal(PACK.pack_lowrank_weight(logical,down=down),t),"Rank pack roundtrip")
        return logical.float()
    u,l=lr("proj_up",False),lr("proj_down",True)
    r=state["down"].shape[0]
    require(u.shape==(D,m.physical_rank) and l.shape==(m.physical_rank,D) and
            not u[:,r:].count_nonzero() and not l[r:].count_nonzero(),"Physical rank tail")
    require(torch.equal(sm,state["smooth"].bfloat16().float()) and torch.equal(u[:,:r],state["up"].bfloat16().float())
            and torch.equal(l[:r],(state["down"].bfloat16().double()/sm.double()).bfloat16().float()),"Physical factors differ")
    alpha=m.weight_global_scale.item()
    main=residual.double()*alpha/sm.double()[None,:]
    low=u.double()@l.double()
    teacher=W.double()
    diff=main-teacher
    full=main+low-teacher
    power=teacher.square().sum()
    metric={"main_only_relative_l2":float(diff.norm()/teacher.norm()),"lowrank_over_teacher_norm":float(low.norm()/teacher.norm()),
            "signed_cross_term_over_teacher_energy":float(2*(diff*low).sum()/power),
            "total_weight_relative_l2":float(full.norm()/teacher.norm()),
            "relative_l2_if_only_rank_branch":float((low-teacher).norm()/teacher.norm()),
            "physical_rank":m.physical_rank,"residual_code_fraction_zero":float((levels==0).float().mean())}
    require(abs(metric["main_only_relative_l2"]**2+metric["lowrank_over_teacher_norm"]**2+
                metric["signed_cross_term_over_teacher_energy"]-metric["total_weight_relative_l2"]**2)<2e-12,"Weight identity")
    return (residual,sm,l,u,alpha), (main,low), metric


def predict(x,W,b,params):
    residual,sm,down,up,alpha=params
    raw=x.float()
    smoothed=raw/sm
    enc=nvfp4(smoothed.bfloat16().float(),outer="unit",round_scale_first=False)
    low=F.linear(raw,down)
    full_low=F.linear(low,up)
    main=F.linear(smoothed,residual)*alpha
    quant_main=F.linear(enc,residual)*alpha
    real=F.linear(x,W,b).float()
    continuous=F.linear(raw,W.float(),b.float())
    predicted=((quant_main.bfloat16()+b).float()+F.linear(low.bfloat16().float(),up)).bfloat16().float()
    weight_err=main+full_low+b.float()-continuous
    activation_err=quant_main-main
    err=predicted-real
    rounding_err=err-weight_err-activation_err
    return predicted.bfloat16(),real.bfloat16(), (weight_err,activation_err,rounding_err,err)


def summarize_errors(parts, bounds, ref):
    """Prompt and CFG balanced; never let text length or twenty time duplicates reweight tokens."""
    totals=[]
    for ix in bounds:
        by_branch=[]
        for ids in ix:
            er=[p[ids].double() for p in parts]
            target=ref[ids].double()
            m=torch.stack([target.square().mean(),*(e.square().mean() for e in er),
                           *((e*er[-1]).mean() for e in er[:3])])
            by_branch.append(m)
        totals.append(torch.stack(by_branch))
    a=torch.stack(totals).mean(0)
    require(torch.allclose(a[:,5:].sum(1),a[:,4],atol=1e-8,rtol=1e-5),"Activation error identity")
    return dict(zip(("teacher_power","weight_mse","activation_mse","rounding_mse","total_mse",
                     "weight_dot_total","activation_dot_total","rounding_dot_total"),a.T.tolist(),strict=True))


def full_audit():
    extract=read(SCREEN/"extraction.json")
    image=read(OUT/"image32.json")
    require(image["extraction_sha256"]==digest(SCREEN/"extraction.json"),"Different screen")
    archives={r:checkpoint(extract["arms"][f"svd_iter_r{r}"]) for r in RANKS}
    files,calibration,cost,families=bank(archives)
    hashes={};stats={}; attn={}; teachercheck=[]
    for path in (MODEL,ROOT/"scripts/fid_research/pixart_text_kv_mask.py",ROOT/"scripts/fid_research/sana_masked_attention_replay.py",
                 ROOT/"scripts/fid_research/flux_dev_packed_weight_audit.py",ROOT/"src/blackwell_quant/native.py",
                 ROOT/"src/blackwell_quant/quantizer.py",ROOT/"src/blackwell_quant/artifacts.py",
                 ROOT/"vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py"):
        hashes[str(path.relative_to(ROOT))]=digest(path)
    branches=[torch.where(torch.linspace(0,8191,13).long()//4096==i)[0] for i in (0,1)]
    with safe_open(MODEL,framework="pt",device="cpu") as f:
        cp=[f.get_tensor("caption_projection."+k).bfloat16() for k in ("linear_1.weight","linear_1.bias","linear_2.weight","linear_2.bias")]
        views=[text_views(CAL/split,cp,hashes) for split in SPLITS]
        require(not(set(views[0]["ids"])&set(views[1]["ids"])),"Calibration overlap")
        bounds=[]; rows=[]; at=0
        for view in views:
            for x in view["text"]:
                rows.append(x)
                bounds.append([slice(at,at+1),slice(at+1,at+len(x))])
                at+=len(x)
        text=torch.cat(rows)
        def capture(layer,split):
            p=CAL/split/(layer+".pt"); hashes[str(p.relative_to(ROOT))]=digest(p)
            z=load(p)
            require(z["metadata"]["execution_kind"]=="bf16" and z["token_info"]["steps"]==20
                    and [r["id"] for r in z["metadata"]["prompts"]]==views[SPLITS.index(split)]["ids"],layer)
            return z
        for block in range(28):
            prefix=f"transformer_blocks.{block}.attn2.to_"
            y={}
            for axis in ("k","v"):
                name=prefix+axis
                W,b=(f.get_tensor(name+"."+s).bfloat16() for s in ("weight","bias"))
                for split,view in zip(SPLITS,views,strict=True):
                    cap=capture(name,split)
                    require(torch.equal(cap["weight"],W) and torch.equal(cap["bias"],b) and torch.equal(cap["x"],view["capture"]),
                            "K/V capture mismatched at "+name)
                weights={}
                stats[name]={}
                for r in RANKS:
                    p=archives[r][0]/(name+".pt");st=expand_state(load(p))
                    for pin,split in zip(st["source_signature"],SPLITS,strict=True):
                        src=CAL/split/p.name
                        require(pin=={"path":str(src),"bytes":src.stat().st_size,"mtime_ns":src.stat().st_mtime_ns},"Capture binding mismatch")
                    params,weights[r],m=matrices(st,b,W)
                    pred,reference,parts=predict(text,W,b,params)
                    y[r,axis], y["ref",axis]=pred,reference
                    stats[name][str(r)]={"weight":m,"fit":summarize_errors(parts,bounds[:8],reference),
                                    "heldout":summarize_errors(parts,bounds[8:],reference)}
                dm=weights[32][0]-weights[16][0]; dl=weights[32][1]-weights[16][1]
                stats[name]["r32_minus_r16"]={"main_relative_l2":float(dm.norm()/W.double().norm()),
                                              "rank_relative_l2":float(dl.norm()/W.double().norm()),
                                              "main_rank_cosine":float((dm*dl).sum()/(dm.norm()*dl.norm())),
                                              "total_relative_l2":float((dm+dl).norm()/W.double().norm())}
            qname,oname=prefix+"q",prefix+"out.0"
            Wq,bq=(f.get_tensor(qname+"."+s).bfloat16() for s in ("weight","bias"))
            Wo,bo=(f.get_tensor(oname+"."+s).bfloat16() for s in ("weight","bias"))
            qrows=[];orows=[]
            for split in SPLITS:
                qc,oc=capture(qname,split),capture(oname,split)
                require(qc["token_info"]["shapes"]==oc["token_info"]["shapes"]==[(2,4096,D)] and
                        qc["x"].shape==oc["x"].shape==(2080,D),"Wrong archived image-token sequence")
                qrows.append(F.linear(qc["x"],Wq,bq).view(8,20,13,D));orows.append(oc["x"].view(8,20,13,D))
            query,archive=torch.cat(qrows),torch.cat(orows)
            err={k:[] for k in ARMS}
            match,energy=0.,0.
            for i,row in enumerate(bounds):
                per_arm=defaultdict(list)
                for j,(ix,bix) in enumerate(zip(row,branches,strict=True)):
                    q=query[i,:,bix]
                    def attend(kr,vr):
                        return sdpa(q,y[kr,"k"][ix],y[vr,"v"][ix],HEADS).bfloat16()
                    yr=attend("ref","ref");arch=archive[i,:,bix]
                    match+=rms(yr.float()-arch.float())**2;energy+=rms(arch)**2
                    target=F.linear(yr,Wo,bo).float()
                    for arm,(kr,vr) in ARMS.items():
                        out=F.linear(attend(kr,vr),Wo,bo)
                        per_arm[arm].append(rms(out.float()-target)**2)
                for arm in ARMS: err[arm].append(per_arm[arm])
            teachercheck.append({"sum_mse":match,"sum_power":energy,"relative_l2":math.sqrt(match/energy)})
            attn[str(block)]=err
            print("block",block,flush=True)
    mixed={}
    for i,row in attn.items():
        fit=lambda arm: torch.tensor(row[arm][:8],dtype=torch.float64).mean().item()
        # Fixed precedence makes an exact tie keep the cheaper baseline.
        mixed[int(i)]=min(("r16","K32","V32"),key=fit)
    A={}
    for arm in (*ARMS,"mix"):
        A[arm]=torch.tensor([attn[str(i)][mixed[i] if arm=="mix" else arm] for i in range(28)],dtype=torch.float64)
    summaries={}
    for split,sl in (("fit",slice(0,8)),("heldout",slice(8,16))):
        base=A["r16"][:,sl]
        summaries[split]={k:{"mse":v[:,sl].mean().item(),"rms":v[:,sl].mean().sqrt().item(),
                               "branch_rms":v[:,sl].mean((0,1)).sqrt().tolist(),
                               "per_prompt_mse":v[:,sl].mean((0,2)).tolist(),
                               "gain_prompts_vs_r16":int((v[:,sl].mean((0,2))<base.mean((0,2))).sum())} for k,v in A.items()}
    mapping={}
    for filename in files:
        layer=filename.removesuffix(".pt"); block=int(layer.split(".")[1])
        donor=32 if (layer.endswith("attn2.to_k") and mixed[block]=="K32" or layer.endswith("attn2.to_v") and mixed[block]=="V32") else 16
        mapping[filename]={"donor":f"svd_iter_r{donor}","layer_sha256":archives[donor][1][filename]}
    def cost_sum(method):
        values=[]
        for filename,item in mapping.items():
            rank= int(item["donor"].split("_r")[-1]) if method=="mix" else int(method[1:])
            values.append(cost[filename[:-3]][rank])
        return {k:sum(v[k] for v in values) for k in ("bytes","rank_mac_per_20_steps")}
    identity=hashlib.sha256(json.dumps({k:v["layer_sha256"] for k,v in mapping.items()},sort_keys=True).encode()).hexdigest()
    candidate={"design_sha256":digest(OUT/"design.json"),"donors":{f"svd_iter_r{r}":extract["arms"][f"svd_iter_r{r}"]["state_fingerprint"] for r in (16,32)},
               "state_sha256":identity,"layers":mapping,"block_decisions_fit_only":mixed,
               "independent_holdout_mse_lower":summaries["heldout"]["mix"]["mse"] < summaries["heldout"]["r16"]["mse"]}
    save("rank_map.json",candidate)
    res={"implementation_sha256":digest(Path(__file__)),"design_sha256":digest(OUT/"design.json"),"image32_sha256":digest(OUT/"image32.json"),
         "model_and_capture_sources":hashes,"archive_rank_state_fingerprints":{r:extract["arms"][f"svd_iter_r{r}"]["state_fingerprint"] for r in RANKS},
         "reconstruction_by_family":families,"archived_relative_mse":calibration,"weight_and_valid_text_errors":stats,
         "masked_attention_block_prompt_branch_mse":attn,"masked_attention_summary":summaries,
         "bf16_attention_replay_vs_gpu":teachercheck,"rank_map_sha256":digest(OUT/"rank_map.json"),
         "lowrank_physical_cost":{a:cost_sum(a) for a in ("r8","r16","r32","mix")},
         "prompt_ids":{split:view["ids"] for split,view in zip(SPLITS,views,strict=True)},
         "valid_text_counts":{split:[r["total_valid"] for r in view["rows"]] for split,view in zip(SPLITS,views,strict=True)},
         "branch_order":["negative","positive"],"cost_geometry_by_layer":cost}
    save("mechanism.json",res)
    print(summaries, mixed, flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode(): full_audit()
