"""Freeze the independent 400-row PixArt FID-versus-KID intervention before training winners exist."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random

from audit_next_round_data import lexical
from blackwell_quant.runtime import ROOT
from confirm_pixart_terminal import policy
from pixart_last_step_fit import CONFIG, read
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record


PIX = ROOT / "results/pixart"
PANELS = ROOT / "results/fid_protocol"
OUT = PIX / "large_real_fid_kid_confirm400_v1"
PARENT = PIX / "fullpanel_up_fid400_v1"
FITS = {k:PIX/f"large_real_shrunk_{k}400_v1" for k in ("fid","kid")}
PREVIOUS = PIX / "shrunk_up_confirm800_v1"
SEED = "pixart-fid-kid-fresh400-v1/"


def orders(rows, arms, namespace):
    """Randomized cyclic Latin blocks within categories balance each arm's ordinal position."""
    order = {}
    for cat in sorted({r["category"] for r in rows}):
        rgen = random.Random(SEED + namespace + "/" + cat)
        cat_rows = sorted((r["id"] for r in rows if r["category"] == cat))
        rgen.shuffle(cat_rows)
        n = len(arms)
        for start in range(0,len(cat_rows),n):
            perm, shifts = list(arms), list(range(n))
            rgen.shuffle(perm)
            rgen.shuffle(shifts)
            for row_id, shift in zip(cat_rows[start:start+n],shifts):
                order[row_id] = perm[shift:] + perm[:shift]
    return order


def register():
    registry = read(PANELS / "protocol.json")
    exclusions = {ROOT/"artifacts/data"/(k+".json"):v for k,v in registry["excluded_manifest_sha256"].items()}
    exclusions.update({PANELS/(k+".json"):v["sha256"] for k,v in registry["panels"].items() if k!="verification2000"})
    pp = read(PARENT/"design.json")["design"]
    exclusions.update({PARENT/(k+"_manifest.json"):pp[k+"_manifest_sha256"] for k in ("fit","rerank")})
    previous = read(PREVIOUS/"preregistration.json")["design"]
    exclusions[PREVIOUS/"manifest.json"] = previous["manifest_sha256"]
    real = PANELS/"real_fit2500"
    exclusions[real/"manifest.json"] = read(real/"protocol.json")["manifest_sha256"]
    blocked_ids, blocked_texts = set(), set()
    for path, signature in exclusions.items():
        if digest(path) != signature:
            raise ValueError(f"Changed exclusion manifest {path}")
        other = read(path)
        blocked_ids.update(r["id"] for r in other)
        blocked_texts.update(lexical(r["prompt"]) for r in other)
    pool = PANELS/"verification2000.json"
    all_rows = read(pool)
    if (registry["panels"]["verification2000"] != dict(n=2000,sha256=digest(pool)) or len(all_rows)!=2000
            or previous["rows"]!=800 or len(read(PREVIOUS/"manifest.json"))!=800):
        raise ValueError("Changed 2000-row pool or previous 800")
    available=[r for r in all_rows if r["id"] not in blocked_ids and lexical(r["prompt"]) not in blocked_texts]
    if len(available)!=1200:
        raise ValueError("Expected exactly 1200 rows outside frozen exclusions")
    parts=[]
    for cat in sorted({r["category"] for r in available}):
        cat_rows=sorted((r for r in available if r["category"]==cat), key=lambda r:hashlib.sha256(
                        (SEED+"panel/"+r["id"]).encode()).digest())
        if len(cat_rows)!=120:
            raise ValueError("Unexpected remaining category count")
        parts.append(cat_rows[:40])
    rows = [r for batch in zip(*parts,strict=True) for r in batch]
    if (len(rows)!=400 or len({r["id"] for r in rows})!=400 or len({lexical(r["prompt"]) for r in rows})!=400
            or any(r["split"]!="verification2000" or r["id"]!="mjhq:"+r["filename"] for r in rows)):
        raise ValueError("Invalid independent cohort")
    labels = groups(rows)
    for label in range(10):
        if sorted(Counter(r["category"] for r,l in zip(rows,labels,strict=True) if l==label).values())!=[4]*10:
            raise ValueError("Unbalanced deletion group")
    path = OUT/"protocol.json"
    if not path.exists() and any((p/n).exists() for p in FITS.values() for n in ("fit_selection.json","frozen_up.safetensors","selection.json")):
        raise ValueError("Register comparison before either winner is known")
    record(OUT/"manifest.json",rows,immutable=True)
    spec=dict(n=400, model="PixArt-Sigma",steps=20,size=1024,cfg=4.5,batch=1,layer="transformer_blocks.27.ff.net.2",
        affected_step=20,seed=SEED,manifest_sha256=digest(OUT/"manifest.json"),pool_sha256=digest(pool),
        ordered_ids_sha256=objhash([r["id"] for r in rows]),delete_labels_sha256=objhash(labels.tolist()),
        excluded={str(p.relative_to(ROOT)):h for p,h in exclusions.items()},native_config_sha256=digest(CONFIG),
        train_parent_sha256=digest(PARENT/"design.json"),training_400_sha256=pp["fit_manifest_sha256"],
        development_160_sha256=pp["rerank_manifest_sha256"],original_up_sha256=pp["original_up_sha256"],
        fit_folders={k:v.name for k,v in FITS.items()},fractions=[0.,-.2,.2,.8,2.],real_protocol_sha256=digest(real/"protocol.json"),
        real_feature_sha256=read(real/"real_fit2500.json")["sha256"],settings=pp["settings"],scoring=policy(),
        selection="Use each fit's first minimum actual training loss among the same five fractions, including zero. "
                  "The training VJP panel has 400 rows and the fixed real bank has 2500. Ignore every FID160 gate.",
        deploy="For each unique frozen BF16 up matrix, run one uninstrumented 20-step native trajectory per prompt. "
               "Non-unit matrices switch only at call 20. Time ordinary arms separately on 3 warmups and 10 paired prompts.",
        paired="Capture one additional original full trajectory per prompt for all frozen weight replays. Require "
               "its original-weight suffix to reproduce ordinary RGB. Raw native paired and ordinary images are separately scored.",
        primary="KID-fit minus FID-fit clean FID400 from the same realized prefix, negative favors KID. Report the "
                "same contrast for ordinary deployment and both fits minus SVD32 in both modes. Equal physical arms "
                "share outputs within a mode and yield exact zero contrasts.",
        uncertainty="Ten paired category-balanced delete groups with four prompts per category per group. Delete "
                    "candidate, control and reference rows together and use t(9) intervals conditional on fixed seeds.",
        schedule="Hash-selected 40 per category. For each category independently shuffle prompts and, in blocks, "
                 "cycle randomized physical arm orders over a random permutation of ordinal shifts, including the "
                 "separate captured trajectory. Registered algorithm applies after deduplicating identical weights.",
        independence="The reserved verification pool is shared with other registered studies. This panel excludes "
                     "the prior 800-row confirmation and every fitting, development, final and historical row above.",
        registry_source_sha256=digest(Path(__file__)))
    if path.exists():
        if read(path)["design"]!=spec:
            raise ValueError("Fresh PixArt FID/KID comparison registration changed")
    else:
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,labels,spec


if __name__=="__main__":
    register()
    print("Registered", OUT/"protocol.json")
