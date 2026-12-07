"""Fit a static PixArt V bias using teacher attention on active caption tokens."""
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from blackwell_quant.artifacts import expand_state
from blackwell_quant.quantizer import nvfp4
from pixart_text_kv_mask import (D, H, HEAD, OUT as MASK, ROOT, SPLITS, STATE, digest,
                                 load, read, record, rounded, sha_tensor, text_views, validate_state)

OUT=MASK.with_name("value_bias.json")
MODES=("base","null_only","conditional_only","balanced","balanced_half")


def value_parts(x,cap,state):
    smooth=state["smooth"].bfloat16()
    down=(state["down"].bfloat16().double()/smooth.double()).bfloat16().float()
    qx=nvfp4(rounded(x.float()/smooth.float()),outer="unit",round_scale_first=False)
    raw_res=rounded(qx@state["residual"].T)
    rank=rounded(x.float()@down.T)@rounded(state["up"]).T
    target=F.linear(x,cap["weight"],cap["bias"]).float()
    return raw_res,rank,target


def output(parts,bias):
    raw,rank,_=parts
    return rounded(rounded(raw+bias)+rank)


def teacher_probabilities(layer,split,view,kcap):
    qcap=load(STATE.parent/split/(layer+".attn2.to_q.pt"))
    q=F.linear(qcap["x"],qcap["weight"],qcap["bias"]).float().reshape(8,20,13,H,HEAD)
    valid_q=torch.linspace(0,8191,13).long()>=4096
    probs=[]
    for i,text in enumerate(view["text"]):
        query=q[i,:,valid_q].reshape(-1,H,HEAD).transpose(0,1)
        key=F.linear(text[1:],kcap["weight"],kcap["bias"]).float().reshape(-1,H,HEAD).transpose(0,1)
        probs.append((query@key.transpose(1,2)/np.sqrt(HEAD)).softmax(-1))
    return probs


def context_errors(parts,bias,probs):
    err=output(parts,bias)-parts[-1]
    positive=err[1:].reshape(-1,H,HEAD).transpose(0,1)
    return err[:1],(probs@positive).transpose(0,1).reshape(-1,D)


def evaluate(parts,probs,bias):
    examples=[]
    for tensors,p in zip(parts,probs,strict=True):
        null,cond=context_errors(tensors,bias,p)
        examples.append((float(null.square().mean()),float(cond.square().mean())))
    return np.mean(examples,axis=0).tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    proof=read(MASK)
    with safe_open(ROOT/"artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors", framework="pt") as f:
        weights=[f.get_tensor("caption_projection."+k).bfloat16() for k in
                 ("linear_1.weight","linear_1.bias","linear_2.weight","linear_2.bias")]
    hashes={}
    views=[text_views(STATE.parent/s,weights,hashes) for s in SPLITS]
    results=[]
    for depth in range(28):
        layer=f"transformer_blocks.{depth}"
        kn,vn=(layer+".attn2.to_"+letter for letter in ("k","v"))
        state=expand_state(load(STATE/(vn+".pt")))
        if digest(STATE/(vn+".pt"))!=proof["hashes"][str((STATE/(vn+".pt")).relative_to(ROOT))]:
            raise ValueError("V model identity differs")
        vcap=validate_state(vn,state,views,hashes)
        kcap=load(STATE.parent/SPLITS[0]/(kn+".pt"))
        if digest(STATE.parent/SPLITS[0]/(kn+".pt"))!=proof["hashes"][str((STATE.parent/SPLITS[0]/(kn+".pt")).relative_to(ROOT))]:
            raise ValueError("Teacher K changed")
        parts=[[value_parts(x,vcap,state) for x in view["text"]] for view in views]
        probs=[teacher_probabilities(layer,s,v,kcap) for s,v in zip(SPLITS,views,strict=True)]
        base=vcap["bias"].float()
        train_means=torch.stack([torch.stack([e.mean(0) for e in context_errors(p,base,a)])
                                 for p,a in zip(parts[0],probs[0],strict=True)]).mean(0)
        neg,cond=-train_means
        balanced=(neg+cond)/2
        biases=dict(base=base,null_only=rounded(base+neg),conditional_only=rounded(base+cond),
                    balanced=rounded(base+balanced),balanced_half=rounded(base+.5*balanced))
        rec=dict(layer=layer,correction_cos=float(F.cosine_similarity(neg,cond,dim=0)),
                 weights={k:sha_tensor(b.bfloat16()) for k,b in biases.items()})
        for j,s in enumerate(SPLITS):
            sc={k:evaluate(parts[j],probs[j],b) for k,b in biases.items()}
            expected=proof["blocks"][depth][s]
            if not np.allclose(sc["base"],[expected[v]["base"]["v_only_context"] for v in ("negative","positive")],rtol=.0001,atol=1e-12):
                raise ValueError("Baseline V-only context mismatch")
            rec[s]=sc
        results.append(rec)
    if any(proof["hashes"].get(k)!=v for k,v in hashes.items()):
        raise ValueError("Embedding or activation capture identity changed")
    summary={}
    for s in SPLITS:
        base=np.array([r[s]["base"] for r in results])
        summary[s]={}
        for m in MODES:
            arr=np.array([r[s][m] for r in results])
            summary[s][m]=dict(mean_mse_null_positive=arr.mean(0).tolist(),relative_to_base=(arr.mean(0)/base.mean(0)-1).tolist(),
                               blocks_better_than_base=(arr<base).sum(0).tolist())
    record(OUT,dict(source=digest(Path(__file__)),mask_diagnostic=digest(MASK),summary=summary,blocks=results,
           scope="Exploratory CPU decoded NVFP4 V projection and frozen BF16 teacher attention probabilities. "
                 "The text mask and query sources match the parent diagnostic. Eight training captions fix a "
                 "constant V-bias vector per block using null-only, conditional-only or equal-branch mean teacher "
                 "context errors. The same frozen BF16 parameters are measured on eight disjoint captions. The "
                 "updated BF16 bias is inserted at the existing biased residual before adding the rank32 output. "
                 "Metrics use teacher queries and keys; quantized keys and on-policy trajectory effects are unmeasured. "
                 "No image FID or latency is measured. The null-prompt token is identical across both cohorts."),immutable=True)
    print(summary,flush=True)


if __name__=="__main__":
    main()
