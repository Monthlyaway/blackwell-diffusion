"""Reconstruct masked PixArt text inputs and measure teacher-forced K/V errors on CPU."""
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from blackwell_quant.artifacts import expand_state
from blackwell_quant.quantizer import nvfp4
from blackwell_quant.runtime import ROOT, encoder_cache_key
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_terminal_gradient import digest, record
from run_experiments import state_fingerprint


OUT = ROOT/"results/pixart/text_kv_mask_diagnostic_v1/diagnostic.json"
SPLITS = ("activations", "heldout_activations")
METHODS = ("base","up_gain_minus","up_gain_plus","uniform_ridge","active_ridge")
RIDGE = .1
D, H, HEAD = 1152,16,72


def load(path):
    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def rounded(x):
    return x.bfloat16().float()


def text_views(folder, weights, hashes):
    ref=load(folder/"transformer_blocks.0.attn2.to_k.pt")
    seq=ref["metadata"]["prompts"]
    source=ROOT/ref["metadata"]["manifest"]
    offset=ref["metadata"]["offset"]
    if (read(source)[offset:offset+8] != seq or digest(source) != ref["metadata"]["manifest_sha256"]
            or ref["metadata"]["encoder_provenance"]!=read(ROOT/"artifacts/embeddings/pixart/provenance.json")):
        raise ValueError("Archived prompt, encoder or manifest differs")
    sampled = torch.linspace(0,599,13).long()
    positions, inputs, rows, each = [], [], [], []
    for i,row in enumerate(seq):
        path=ROOT/"artifacts/embeddings/pixart"/(encoder_cache_key(row)+".pt")
        entry=load(path)
        if (entry["prompt"]!=row["prompt"] or entry["model"]!="pixart"
                or entry["encoder_provenance_sha256"]!=ref["metadata"]["encoder_provenance"]["sha256"]):
            raise ValueError("Embedding identity mismatch")
        hashes[str(path.relative_to(ROOT))]=digest(path)
        cached=entry["kwargs"]
        x=torch.cat((cached["negative_prompt_embeds"],cached["prompt_embeds"])).reshape(600,-1)
        mask=torch.cat((cached["negative_prompt_attention_mask"],cached["prompt_attention_mask"])).flatten().bool()
        valid=mask.nonzero().flatten()
        if not torch.equal(valid[valid<300],torch.tensor([0])) or mask.shape!=(600,) or x.shape!=(600,4096):
            raise ValueError("Unexpected null-prompt or text length")
        ix=torch.unique(torch.cat((valid,sampled)),sorted=True)
        projection=F.linear(F.gelu(F.linear(x[ix],*weights[:2]),approximate="tanh"),*weights[2:])
        truth=ref["x"].view(8,20,13,D)[i,0]
        reconstructed=projection[torch.searchsorted(ix,sampled)].float()
        relative=float((reconstructed-truth.float()).norm()/truth.float().norm())
        if relative>.003:
            raise ValueError("Reconstructed caption projection disagrees with captured rows")
        chosen_positive=valid[valid>=300]
        keep = torch.cat((torch.tensor([0]),torch.linspace(1,len(chosen_positive),12).long()))
        inputs.append(projection[torch.searchsorted(ix,valid)])
        positions.append(keep)
        rows.append(truth)
        each.append(dict(prompt_id=row["id"],total_valid=mask.reshape(2,300).sum(1).tolist(),
            archived_valid_by_branch=[int(mask[sampled[sampled<300]].sum()),int(mask[sampled[sampled>=300]].sum())],
            input_overlap_relative_l2=relative))
    return dict(text=inputs,keep=positions,uniform=torch.cat(rows),capture=ref["x"],rows=each,
                ids=[r["id"] for r in seq])


def projected(x, cap, s):
    raw=x.float()
    smooth=s["smooth"].bfloat16()
    down=(s["down"].bfloat16().double()/smooth.double()).bfloat16().float()
    hidden=rounded(raw @ down.T)
    activation=nvfp4(rounded(raw/smooth.float()),outer="unit",round_scale_first=False)
    residual=rounded(rounded(activation @ s["residual"].T) + cap["bias"].float())
    target=F.linear(x,cap["weight"],cap["bias"]).float()
    return residual,hidden,target


def evaluate_up(parts,up):
    res,hidden,_=parts
    return rounded(res+hidden @ up.T)


def fit_up(parts,up):
    _,h,target=parts
    error=target-evaluate_up(parts,up)
    h=h.double()
    gram=h.T@h
    ridge=RIDGE*gram.trace()/len(gram)
    du=torch.linalg.solve(gram+ridge*torch.eye(len(gram),dtype=gram.dtype),h.T@error.double())
    return rounded(up+du.T.float())


def validate_state(name,state,views,hashes):
    if (state["config"]["effective_rank"]!=32 or state["config"]["outer"]!="unit"
            or state["permutation"] is not None or state["config"]["spatial"] or state["layer"]!=name):
        raise ValueError("Unsupported baseline weight")
    out=[]
    for split,pin,view in zip(SPLITS,state["source_signature"],views,strict=True):
        path=STATE.parent/split/(name+".pt")
        st=path.stat()
        if pin!={"path":str(path),"bytes":st.st_size,"mtime_ns":st.st_mtime_ns}:
            raise ValueError("Capture source changed")
        rec=load(path)
        if (rec["token_info"]["shapes"]!=[(2,300,D)] or rec["token_info"]["calls"]!=160 or rec["token_info"]["steps"]!=20
                or rec["token_info"]["sampling"]!="uniform rows per full denoising call"
                or not torch.equal(rec["x"],view["capture"])
                or not torch.equal(rec["x"].reshape(8,20,13,D),rec["x"].reshape(8,20,13,D)[:,:1].expand(-1,20,-1,-1))):
            raise ValueError("Archived K and V inputs differ across blocks, calls or roles")
        # K/V calibration archives are small and directly determine the diagnostic.
        hashes[str(path.relative_to(ROOT))]=digest(path)
        out.append(rec)
    if not all(torch.equal(out[0][k],out[1][k]) for k in ("weight","bias")):
        raise ValueError("Different teacher across views")
    return out[0]


def summarize_layer(name,views,hashes):
    path=STATE/(name+".pt")
    hashes[str(path.relative_to(ROOT))]=digest(path)
    state=expand_state(load(path))
    cap=validate_state(name,state,views,hashes)
    up=rounded(state["up"])
    size=[[len(x) for x in v["text"]] for v in views]
    parts=[projected(torch.cat(v["text"]),cap,state) for v in views]
    uniform=projected(views[0]["uniform"],cap,state)
    selected=torch.cat([s+sum(size[0][:i]) for i,s in enumerate(views[0]["keep"])])
    if len(selected)!=len(views[0]["uniform"]) or selected.unique().numel()!=104:
        raise ValueError("Equal-budget active training selectors must have 104 distinct row positions")
    active=tuple(m[selected] for m in parts[0])
    candidates=dict(base=up,up_gain_minus=rounded(up*(1-1/16)),up_gain_plus=rounded(up*(1+1/16)),
        uniform_ridge=fit_up(uniform,up),active_ridge=fit_up(active,up))
    outputs=[]
    for n,part in zip(size,parts,strict=True):
        outputs.append({"teacher":part[2].split(n),**{m:evaluate_up(part,w).split(n) for m,w in candidates.items()}})
    weight_stats=dict(up_hash={m:sha_tensor(w.bfloat16()) for m,w in candidates.items()},
        physical_down_rank=up.shape[1],residual_decoded_frobenius=float(state["residual"].norm()),
        teacher_frobenius=float(cap["weight"].float().norm()),up_frobenius=float(up.norm()),
        train_active_norm_ratio_hidden_to_base=float((active[1]@up.T).norm()/evaluate_up(active,up).norm()),
        heldout_active_norm_ratio_hidden_to_base=float((parts[1][1]@up.T).norm()/evaluate_up(parts[1],up).norm()))
    return outputs,weight_stats


def squared_error(a,b):
    return float((a-b).square().mean())


def attention_stats(layer, split, view, keys, values, hashes):
    path=STATE.parent/split/(layer+".attn2.to_q.pt")
    qcap=load(path)
    if (qcap["token_info"]["shapes"] != [(2,4096,D)] or qcap["x"].shape != (2080,D)
            or [r["id"] for r in qcap["metadata"]["prompts"]] != view["ids"]):
        raise ValueError("Sampled teacher queries do not align")
    # Hash only arrays used; the archive also contains large unused spatial frames.
    hashes[str(path.relative_to(ROOT))]={k:sha_tensor(qcap[k]) for k in ("x","weight","bias")}
    q=F.linear(qcap["x"],qcap["weight"],qcap["bias"]).float().reshape(8,20,13,H,HEAD)
    branch=torch.linspace(0,8191,13).long()//4096
    summary={}
    for bi,tag in enumerate(("negative","positive")):
        for i in range(8):
            query=q[i,:,branch==bi].reshape(-1,H,HEAD).transpose(0,1)
            sl=slice(None,1) if bi==0 else slice(1,None)
            def per_head(a):
                return a[sl].reshape(-1,H,HEAD).transpose(0,1)
            kt=per_head(keys["teacher"][i])
            vt=per_head(values["teacher"][i])
            logits=query@kt.transpose(1,2)/np.sqrt(HEAD)
            probs=logits.softmax(-1)
            ctx=probs@vt
            for method in METHODS:
                km,vm=per_head(keys[method][i]),per_head(values[method][i])
                score=query@km.transpose(1,2)/np.sqrt(HEAD)
                pred=score.softmax(-1)
                gap=score-logits
                metrics=dict(k=squared_error(km,kt),v=squared_error(vm,vt),
                    centered_logits=float((gap-gap.mean(-1,keepdim=True)).square().mean()),
                    k_only_context=squared_error(pred@vt,ctx),v_only_context=squared_error(probs@vm,ctx),
                    kv_context=squared_error(pred@vm,ctx))
                dest=summary.setdefault(tag,{}).setdefault(method,{})
                for k,v in metrics.items():
                    dest[k]=dest.get(k,0)+v/8
    return summary


def aggregate(blocks):
    out={}
    for split in SPLITS:
        out[split]={}
        for branch in ("negative","positive"):
            table={m:{k:float(np.mean([b[split][branch][m][k] for b in blocks]))
                      for k in blocks[0][split][branch][m]} for m in METHODS}
            win={m:{k:sum(b[split][branch][m][k]<b[split][branch]["base"][k] for b in blocks)
                    for k in table[m]} for m in METHODS}
            out[split][branch]=dict(mean_block_mse=table,blocks_better_than_base=win)
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    native=read(CONFIG)
    scope=ROOT/"results/pixart/fid_kid_scope_baselines400_v1"
    if native["state_fingerprint"]!=state_fingerprint(STATE) or native["execution_kind"]!="native":
        raise ValueError("Native source differs")
    model=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    expected=read(scope/"implementation.json")["model_files"]["transformer/diffusion_pytorch_model.safetensors"]
    if digest(model)!=expected:
        raise ValueError("Transformer differs")
    with safe_open(model,framework="pt") as f:
        weights=[f.get_tensor("caption_projection."+k).bfloat16() for k in
            ("linear_1.weight","linear_1.bias","linear_2.weight","linear_2.bias")]
    hashes={}
    views=[text_views(STATE.parent/s,weights,hashes) for s in SPLITS]
    if set(views[0]["ids"]) & set(views[1]["ids"]):
        raise ValueError("Calibration and heldout prompts overlap")
    blocks=[]
    for depth in range(28):
        layer=f"transformer_blocks.{depth}"
        ks,kspec=summarize_layer(layer+".attn2.to_k",views,hashes)
        vs,vspec=summarize_layer(layer+".attn2.to_v",views,hashes)
        item=dict(layer=layer,k_weights=kspec,v_weights=vspec)
        for j,split in enumerate(SPLITS):
            item[split]=attention_stats(layer,split,views[j],ks[j],vs[j],hashes)
        blocks.append(item)
        print("K/V diagnostic",depth+1,"/ 28",flush=True)
    result=dict(implementation_sha256=digest(Path(__file__)),scope_result_sha256=digest(scope/"comparison.json"),
        native_fingerprint=native["state_fingerprint"],model_sha256=expected,ridge=RIDGE,
        rows={s:v["rows"] for s,v in zip(SPLITS,views,strict=True)},hashes=hashes,summary=aggregate(blocks),blocks=blocks,
        scope="CPU decoded NVFP4 arithmetic approximation. The quantizer uses per-block unrounded max/6 for E2M1 "
              "codes and stored E4M3 scales. Rank32 down, up, hidden, residual, biased residual and final outputs "
              "use BF16 rounding, with FP32 matrix products. CUDA reduction/reciprocal and GEMM details may differ. "
              "Inputs are CPU BF16 caption projections of cached T5 embeddings checked at the archived positions. "
              "Each fit uses the original eight prompts, exactly 13 input rows per prompt, and the same ridge. "
              "Uniform uses captured rows once per prompt; active uses the null token and 12 uniformly spaced "
              "valid conditional tokens. Scoring uses all valid caption tokens and archived BF16 teacher query "
              "inputs over 20 steps, with FP32 softmax. Each block and each prompt receive equal weight, and "
              "CFG branches are reported separately. These are teacher-forced local diagnostics on QDiff/COCO; "
              "no generated image or FID was evaluated.")
    record(OUT,result,immutable=True)
    print(OUT,flush=True)


if __name__=="__main__":
    main()
