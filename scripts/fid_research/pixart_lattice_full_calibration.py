"""Calibrate and bind every native PixArt rank axis using the registered BF16 training archive."""
import math
from pathlib import Path

import numpy as np
import torch

import pixart_lattice_gauge as gauge
import pixart_rank32_atomic_lattice as p


def packed_pair(dp, up):
    pack = p.NunchakuWeightPacker(4)
    return {k:pack.pack_lowrank_weight(torch.from_numpy(a).bfloat16(), down=down).contiguous()
            for k, a, down in (("down",dp,True), ("up",up,False))}


def probe(x, dp, up, part, e, df, uf):
    # Recompute all heldout tile fragments with folded D, checking the basis change against native inputs.
    actual = p.partials(x,df)
    p.require(np.array_equal(actual.view(np.uint32),np.ldexp(part,e).view(np.uint32)), "FP32 fold not exact on heldout")
    snapped, exact, hits = p.lattice(actual)
    ordered = np.arange(len(part))
    folded = p.combine(snapped,ordered)
    p.require(np.array_equal(folded.view(np.uint32),exact.view(np.uint32)), "Ordinary FP32 sum of lattice differs from integer sum")
    native = p.combine(part,ordered)
    hidden = np.ldexp(folded,-e)
    hbf = np.ldexp(p.bf16(folded),-e)
    regular = p.bf16(native)
    p.require(np.array_equal(hbf.view(np.uint32),p.bf16(hidden).view(np.uint32)), "Different BF16 rounded hidden after folding")
    u = up.astype(np.float64).T
    ref = regular.astype(np.float64) @ u
    out = p.bf16(folded).astype(np.float64) @ uf.astype(np.float64).T
    p.require(np.array_equal(out,hbf.astype(np.float64) @ u), "Different physical UP after undoing fold")
    diff = np.square(out-ref).reshape(8,-1).sum(axis=1)
    power = np.square(ref).reshape(8,-1).sum(axis=1)
    largest = int(np.argmax(diff/power))
    cap = (1<<24)//len(part)
    return dict(tokens=len(x),tile_elements=int(hits.size),clipped=int(hits.sum()),peak_cap_fraction=float(np.abs(actual).max())*2**(-p.GRID_EXP)/cap,
                hidden_elements=int(hbf.size),changed_bf16=int(np.sum(hbf.view(np.uint32)!=regular.view(np.uint32))),
                output_elements=int(out.size),post_error_ss=float(diff.sum()),post_ref_ss=float(power.sum()),
                post_relative_rms=float(math.sqrt(diff.sum()/power.sum())),post_max_absolute=float(np.abs(out-ref).max()),
                down_max_prompt_relative_rms=float(p.grouped_errors(hidden,native)[0].max()),
                worst_prompt_index=largest,worst_prompt_relative_rms=float(math.sqrt(diff[largest]/power[largest])))


def calibrate():
    design = p.read(gauge.OUT/"design.json")
    p.require(p.sha(gauge.OUT/"design.json") == gauge.DESIGN and
              p.sha(p.OUT/"design.json") == design["parent_scope_sha256"] == p.DESIGN and
              all(p.sha(p.ROOT/k) == v for k,v in design["source_sha256"].items()), "Full study source changed")
    audit = p.read(p.AUDIT)["layers"]
    pilot = p.read(p.OUT/"results.json")
    p.require(set(design["layers"]) == set(audit) and len(audit) == 280 and
              pilot["design_sha256"] == p.DESIGN and pilot["inputs_sha256"] == p.sha(p.OUT/"inputs.json"),"Changed model or pilot")
    packed_info, results = {}, {}
    for name in design["layers"]:
        dp, up, src = p.params(name, audit[name])
        xt, train = p.captured(name,dp.shape[1],design,"train")
        train_p = p.partials(xt, dp)
        e = p.fit(train_p)
        tiles = len(train_p)
        del xt, train_p
        df,uf = p.fold(dp,e[:,None]), p.fold(up,-e[None,:])
        entry = dict(inputs=dp.shape[1],outputs=up.shape[0],tiles=tiles,cap=(1<<24)//tiles,exponents=e.tolist(),
                     original=dict(down=src["down_packed_sha256"],up=src["up_packed_sha256"]))
        origin = packed_pair(dp,up)
        direct = packed_pair(df,uf)
        folded = {k:gauge.folded_words(v,entry,k=="down") for k,v in origin.items()}
        for k in origin:
            p.require(p.words(origin[k]) == entry["original"][k] and torch.equal(folded[k],direct[k]),"Changed packed gauge")
        entry["folded"] = {k:p.words(v) for k,v in folded.items()}
        xh, hold = p.captured(name,dp.shape[1],design,"heldout")
        r = probe(xh,dp,up,p.partials(xh,dp),e,df,uf)
        r["worst_prompt"] = design["ids"]["heldout"][r.pop("worst_prompt_index")]
        r.update(state_sha256=src["state_sha256"],train_selected_sha256=train["selected_words_sha256"],
                 heldout_selected_sha256=hold["selected_words_sha256"])
        if name in pilot["layers"]:
            prev = pilot["layers"][name]
            old = prev["heldout"]
            p.require(prev["exponents"] == entry["exponents"] and r["changed_bf16"] == sum(v["lattice_vs_ascending_bf16_changed"] for v in old.values())
                      and r["clipped"] == sum(v["clipped"] for v in old.values()) and
                      np.isclose(r["worst_prompt_relative_rms"],max(v["error"]["lattice_vs_ascending_post"]["relative_rms"] for v in old.values()),rtol=1e-12,atol=0),
                      "Pilot subset differs from registered study")
        packed_info[name], results[name] = entry,r
    manifest = dict(design_sha256=gauge.DESIGN,driver_sha256=p.sha(Path(__file__)),helper_sha256=p.sha(Path(gauge.__file__)),
                    shared_exponent=p.GRID_EXP,tile_width=p.TILE,rank=32,layers=packed_info)
    p.freeze(gauge.OUT/"gauges.json",manifest)
    counts = {k:sum(v[k] for v in results.values()) for k in ("tile_elements","clipped","hidden_elements","changed_bf16","output_elements","post_error_ss","post_ref_ss")}
    counts["post_relative_rms"] = math.sqrt(counts["post_error_ss"]/counts["post_ref_ss"])
    maxima = {}
    for k in ("peak_cap_fraction","post_max_absolute","post_relative_rms","worst_prompt_relative_rms","down_max_prompt_relative_rms"):
        n = max(results,key=lambda n:results[n][k])
        maxima[k] = dict(layer=n,value=results[n][k])
        if k == "worst_prompt_relative_rms":
            maxima[k]["prompt"] = results[n]["worst_prompt"]
    p.freeze(gauge.OUT/"results.json",dict(design_sha256=gauge.DESIGN,gauges_sha256=p.sha(gauge.OUT/"gauges.json"),
             pilot_sha256=p.sha(p.OUT/"results.json"),count=len(results),pilot_checked=len(pilot["layers"]),
             totals=counts,maxima=maxima,layers=results))
    gauge.load_gauges()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    calibrate()
