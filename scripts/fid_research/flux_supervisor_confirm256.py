"""Score the already locked four FLUX selectors on the same independent 256-prompt confirmation."""
from pathlib import Path
from types import SimpleNamespace
import os

import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.runtime import encode_manifest
from compare_flux_supervisors import CUSTOM, label, read, read_feature
from flux_supervisor_holdout import OUT as LOCK, SEARCH, ROOT, freeze
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import digest, fid_terms
from search_flux_gains import Campaign, save, source_metadata, split_rows

OUT = ROOT / "results/flux/supervisor_comparison256"
SPLIT = "confirm"


def main():
    roles = freeze()
    design = read(SEARCH / "design.json")
    search, rows = split_rows(Path(design["search"]["path"]), 128, Path(design["confirm"]["path"]), 256)
    if design["source"] != source_metadata("schnell", CUSTOM):
        raise ValueError("FLUX native state changed")
    base = read(SEARCH/"confirmation.json")
    if base["selection_sha256"]!=digest(SEARCH/"selection.json"):
        raise ValueError("Search checkpoint changed")
    save(OUT/"design.json", {**design, "extension":dict(
        selection_sha256=digest(LOCK/"selection.json"), source_sha256=digest(Path(__file__)),
        purpose="Secondary FID256 comparison of previously frozen choices. No re-ranking; the registered FID2000 comparison remains primary.")},immutable=True)
    if design["feature_policy"]["blas_thread_environment"]!={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}:
        raise ValueError("Use the native campaign BLAS and OMP environment")
    torch.set_num_threads(4)
    exclusive()
    if (torch.cuda.get_device_capability()!=(12,0) or "5090" not in torch.cuda.get_device_name()
            or design["generator_tf32"]!={"cudnn":torch.backends.cudnn.allow_tf32,"matmul":torch.backends.cuda.matmul.allow_tf32}):
        raise ValueError("Generation device or precision changed")
    encode_manifest("flux",rows)
    cache = {(s["control"],tuple(s["gains"])):(SEARCH,s) for s in [*base["controls"].values(),base["chosen"]]}
    ref_dir=SEARCH/SPLIT
    canonical_ref,meta=read_feature(ref_dir/"real.npz",rows,base["chosen"]["ref_features_sha256"],design["feature_policy"])
    if meta["image_hashes"]!=[digest(Path(r["reference_image"])) for r in rows]:
        raise ValueError("Held-out references changed")
    timings=read(SEARCH/"latency.json")["measurements"]
    lat={("official",(1.,1.)):timings["official"]["baseline"]["median_seconds"]}
    for item in timings["custom"].values():
        lat["custom",tuple(item["gains"])]=item["median_seconds"]
    roles_to_config={k:("custom",tuple(v)) for k,v in roles.items()}
    roles_to_config.update(custom_unit=("custom",(1.,1.)), official=("official",(1.,1.)))
    missing=set(roles_to_config.values())-set(cache)
    if missing:
        session=Campaign(SimpleNamespace(model="schnell",output=OUT),design,design["source"],"custom")
        for ctrl,p in sorted(missing):
            if ctrl!="custom":
                raise ValueError("Missing official comparator")
            score=session.score(SPLIT,rows,p)
            cache[ctrl,p]=OUT,score
            marker=OUT/"timings"/(label(p)+".json")
            if not marker.exists():
                save(marker,session.benchmark(search,p),immutable=True)
            lat[ctrl,p]=read(marker)["chosen"]["median_seconds"]
    feat={}
    for key,(origin,s) in cache.items():
        ctrl,p=key
        folder=origin/ctrl/SPLIT/label(p)
        cfg=read(folder/"config.json")
        if (read(folder/"manifest.json")!=rows or cfg["control"]!=ctrl or tuple(cfg["gains"])!=p
                or cfg["design_sha256"]!=digest(origin/"design.json") or s!=read(folder/"fid.json")):
            raise ValueError("Mismatched physical configuration")
        feat[key], meta = read_feature(folder/"features.npz",rows,s["features_sha256"],
                           {**design["feature_policy"],"config_sha256":digest(folder/"config.json")})
        if meta["image_hashes"]!=[digest(folder/"images"/(r["filename"]+".png")) for r in rows]:
            raise ValueError("Image changed")
    measured={role: dict(gains=list(p),control=ctrl,**fid_terms(feat[ctrl,p],canonical_ref),
                         median_seconds=lat[ctrl,p],feature_sha256=cache[ctrl,p][1]["features_sha256"])
              for role,(ctrl,p) in roles_to_config.items()}
    comparisons={}
    for k in roles:
        for c in ("custom_unit","official","query_FID_round1"):
            left,right=roles_to_config[k],roles_to_config[c]
            if left==right:
                comparisons[k+" minus "+c]={"delta":0., "identical":True}
                continue
            d=paired_sensitivity(feat[left],feat[right],canonical_ref,8,20261206)
            comparisons[k+" minus "+c]={"delta":d["full"]["difference"],"t95":d["approximate_t95"],
                                        "groups":d["groups"],"seed":d["seed"]}
    save(OUT/"confirmation.json",dict(n=len(rows),roles=measured,paired=comparisons,reference_sha256=digest(ref_dir/"real.npz"),
         selection_sha256=digest(LOCK/"selection.json"),design_sha256=digest(OUT/"design.json")),immutable=True)


if __name__=="__main__":
    main()
