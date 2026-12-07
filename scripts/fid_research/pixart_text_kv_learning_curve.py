"""CPU decoded-NVFP4 learning curve on frozen, category-balanced PixArt text panels."""
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from pixart_last_step_paired2000 import objhash
from pixart_text_kv_calibrate import LAYERS, OUT as FIT, RIDGE, cache_path, embedding, solve_update, token_weights
from pixart_text_kv_mask import (D, OUT as MASK, ROOT, STATE, digest, evaluate_up, expand_state, load,
                                 projected, read, record, rounded, sha_tensor)


OUT = MASK.parent/"learning_curve250.json"
SIZES = (10,40,100,250)
CHUNK = 384


def captions(rows,model,spec):
    projected_rows, weights, ids, counts = [], [], [], []
    with safe_open(model, framework="pt") as f:
        caption_weights=[f.get_tensor("caption_projection."+k).bfloat16() for k in
                         ("linear_1.weight","linear_1.bias","linear_2.weight","linear_2.bias")]
    for i,r in enumerate(rows):
        if digest(cache_path(r))!=spec["embedding_hashes"][r["id"]]:
            raise ValueError("Changed registered token embedding")
        x,mask=embedding(r,spec["encoder_sha256"])
        keep=mask.bool()
        n,p=keep.sum(1).tolist()
        y=F.linear(F.gelu(F.linear(x[keep],*caption_weights[:2]),approximate="tanh"),*caption_weights[2:])
        if n!=1 or y.shape!=(n+p,D) or not y.isfinite().all():
            raise ValueError("Unsupported null prompt or caption projection")
        w=token_weights(mask)[keep]
        # Each nonzero column has branch weight 1/2 inside a single prompt.
        w2=torch.zeros(len(w),2,dtype=torch.float64)
        w2[:n,0],w2[n:,1]=w[:n],w[n:]
        projected_rows.append(y)
        weights.append(w2)
        ids.append(torch.full((len(w),),i,dtype=torch.long))
        counts.append((n,p))
    return torch.cat(projected_rows),torch.cat(weights),torch.cat(ids),counts


def increments(offsets,end):
    for start in range(offsets,end,CHUNK):
        yield slice(start,min(start+CHUNK,end))


def fit_curve(train,cap,state,original):
    x,w,ids,counts=train
    offsets=np.cumsum([0]+[n+p for n,p in counts]).tolist()
    gram=torch.zeros((32,32),dtype=torch.float64)
    cross=torch.zeros((D,32),dtype=torch.float64)
    candidates={}
    ridge={}
    n0=0
    for n in SIZES:
        for sl in increments(offsets[n0],offsets[n]):
            part=projected(x[sl],cap,state)
            target=part[-1]
            error=target.double()-evaluate_up(part,original).double()
            h=part[1].double()
            hw=h*w[sl].sum(-1,keepdim=True)
            gram.addmm_(h.T,hw)
            cross.addmm_(error.T,hw)
        new,lambda1=solve_update(gram/n,cross/n,original)
        candidates[str(n)]=new.float()
        ridge[str(n)]=lambda1
        n0=n
    return candidates,ridge


def test_curve(test,cap,state,weights):
    x,w,ids,counts=test
    sums={k:torch.zeros((len(counts),2),dtype=torch.float64) for k in weights}
    for sl in increments(0,len(x)):
        part=projected(x[sl],cap,state)
        target=part[-1].double()
        for k,up in weights.items():
            error=(target-evaluate_up(part,up).double()).square().mean(-1,keepdim=True)
            sums[k].index_add_(0,ids[sl],2*w[sl]*error)
    return {k:v.numpy() for k,v in sums.items()}


def data():
    spec=read(FIT/"protocol.json")
    model=ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    mask_receipt=read(MASK)
    if (digest(model)!=spec["teacher_sha256"] or spec["teacher_sha256"]!=mask_receipt["model_sha256"] or RIDGE!=spec["ridge_fraction"]
            or set(LAYERS)!=set(spec["layer_names"]) or len(LAYERS)!=56):
        raise ValueError("Changed ridge, teacher or projection scope")
    rows,packed={},{}
    for split,n in (("fit",250),("diagnostic",60)):
        source=FIT/(split+"_manifest.json")
        if digest(source)!=spec[split+"_manifest_sha256"]:
            raise ValueError("Changed registered prompts")
        rows[split]=read(source)
        if len(rows[split])!=n or sorted(Counter(r["category"] for r in rows[split]).values())!=[n//10]*10:
            raise ValueError("Panel balance changed")
        packed[split]=captions(rows[split],model,spec)
        population=spec["mask_population"][split]
        if objhash([list(c) for c in packed[split][-1]])!=population["ordered_branch_counts_sha256"]:
            raise ValueError("Token population mismatch")
    for n in SIZES:
        if sorted(Counter(r["category"] for r in rows["fit"][:n]).values()) != [n//10]*10:
            raise ValueError("Nested prefix lacks category balance")
    if {r["id"] for r in rows["fit"]} & {r["id"] for r in rows["diagnostic"]}:
        raise ValueError("Train/test overlap")
    return spec,model,rows,packed,mask_receipt


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    spec,model,rows,packed,mask_receipt=data()
    numbers,records={},{}
    for name in LAYERS:
        path=STATE/(name+".pt")
        if spec["state_layer_hashes"][name]!=digest(path):
            raise ValueError("Changed native layer weights")
        state=expand_state(load(path))
        original=rounded(state["up"])
        with safe_open(model,framework="pt") as f:
            cap={k:f.get_tensor(name+"."+k).bfloat16() for k in ("weight","bias")}
        old=STATE.parent/"activations"/(name+".pt")
        if (digest(old)!=mask_receipt["hashes"][str(old.relative_to(ROOT))]
                or any(not torch.equal(load(old)[k],v) for k,v in cap.items())):
            raise ValueError("Archived BF16 teacher mismatch")
        updates,ridges=fit_curve(packed["fit"],cap,state,original)
        weights={"svd32":original,**updates}
        numbers[name]=test_curve(packed["diagnostic"],cap,state,weights)
        records[name]=dict(
            up_sha256={k:sha_tensor(up.bfloat16()) for k,up in weights.items()},
            ridge=ridges, mse_negative_positive={k:v.mean(0).tolist() for k,v in numbers[name].items()})
        print("K/V learning curve",name,flush=True)
    summary={}
    for role in ("k","v"):
        layers=[v for name,v in numbers.items() if name.endswith(".to_"+role)]
        baseline=np.array([v["svd32"] for v in layers])
        summary[role]={}
        for size in ("svd32",*map(str,SIZES)):
            measures=np.array([v[size] for v in layers])
            summary[role][size]=dict(mse_negative_positive=measures.mean((0,1)).tolist(),
                relative_change_negative_positive=(measures.mean((0,1))/baseline.mean((0,1))-1).tolist(),
                improved_layers_negative_positive=(measures.mean(1)<baseline.mean(1)).sum(0).tolist(),
                improved_prompts_negative_positive=(measures.mean(0)<baseline.mean(0)).sum(0).tolist())
    record(OUT,dict(source_sha256=digest(Path(__file__)),decoded_proxy_source_sha256=digest(Path(__file__).with_name("pixart_text_kv_mask.py")),
        formal_source_sha256=digest(Path(__file__).with_name("pixart_text_kv_calibrate.py")),
        frozen_protocol_sha256=digest(FIT/"protocol.json"),teacher_sha256=spec["teacher_sha256"],native_state=spec["state"],
        fit_ids={str(n):[r["id"] for r in rows["fit"][:n]] for n in SIZES},
        test_ids=[r["id"] for r in rows["diagnostic"]],token_population=spec["mask_population"],
        positive_tokens_per_fit={str(n):sum(p for _,p in packed["fit"][-1][:n]) for n in SIZES},
        layer_count=len(records),ridge_fraction=RIDGE,weighting="half per branch per prompt, equal probability for active tokens within branch",
        chunk_rows=CHUNK,summary=summary,layers=records,
        scope="Only CPU decoded-NVFP4 matrix projections, no GPU execution or images. Caption projection uses "
              "cached T5 active rows and BF16 linear/approximate-tanh-GELU/linear. The native-factor proxy and "
              "BF16 rounding match the earlier decoded diagnostic. FP32 products and CPU reciprocal differ from SM120. "
              "For each nested prefix, solve the same regularized FP64 normal equations as the frozen GPU protocol, "
              "round proposed rank32 up to BF16, then recompute actual decoded matrix outputs. The 60 diagnostic "
              "prompts are identical at all sizes. Negative prompts reuse the same null token. Counts across prompts "
              "for that branch describe repeated inputs. One category-balanced prefix sequence, without resampling."),immutable=True)
    print(summary,flush=True)


if __name__=="__main__":
    main()
