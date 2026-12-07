"""Compare native same-weight reruns and measured gain effects on the exact FLUX search128 prompts."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT
from compare_flux_supervisors import label, read
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import digest, cache_features, fid_terms
from search_gains import record

SEARCH=ROOT/"results/flux/direct_fid_gains_v1"
PRIOR=ROOT/"results/flux/search1024/custom_svd_iter_r32"
CACHE=ROOT/"artifacts/fid_features/search128"
OUT=ROOT/"results/flux/radius_supervisor_v1"


def archive(path,rows,images,config=None):
    with np.load(path,allow_pickle=False) as z:
        import json
        meta=json.loads(str(z["provenance"]))
        if (z["ids"].tolist()!=[r["id"] for r in rows] or z["features"].shape!=(len(rows),2048)
                or meta["image_hashes"]!=[digest(p) for p in images] or meta.get("config_sha256")!=config
                or meta["device"]!="cpu" or meta["threads"]!=4):
            raise ValueError("CPU features do not match source")
        return z["features"],meta


def main():
    torch.set_num_threads(4)
    evaluator=ImageEvaluator(device="cpu",batch_size=8)
    old=read(PRIOR/"config.json")
    design=read(SEARCH/"design.json")
    rows=load_manifest(PRIOR/"manifest.json")
    fit=read(SEARCH/"rounds/0.json")
    if (len(rows)!=128 or old["resolution"]!=1024 or old["denoising_steps"]!=4 or old["batch_size"]!=1
            or digest(PRIOR/"config.json")!=design["source"]["custom"]["source_sha256"]
            or old["state_fingerprint"]!=design["source"]["custom"]["state_fingerprint"]):
        raise ValueError("Old native state does not match the new custom parent")
    def images(path):
        return [path/"images"/(r["filename"]+".png") for r in rows]
    historic,meta=archive(CACHE/"flux/custom_svd_iter_r32.npz",rows,images(PRIOR),digest(PRIOR/"config.json"))
    real,_=archive(CACHE/"real.npz",rows,[Path(r["reference_image"]) for r in rows])
    policy={k:v for k,v in meta.items() if k not in ("image_hashes","config_sha256","source")}
    records={}
    for s in fit["realized_search_scores"]:
        key=label(s["gains"])
        folder=SEARCH/"custom/search"/key
        cfg=read(folder/"config.json")
        if load_manifest(folder/"manifest.json")!=rows or cfg["gains"]!=s["gains"] or cfg["design_sha256"]!=digest(SEARCH/"design.json"):
            raise ValueError("Candidate run is incompatible with the original panel")
        path=ROOT/"artifacts/fid_features/flux_repeat_scale"/(key+".npz")
        feats=cache_features(path,evaluator,rows,images(folder),policy,dict(config_sha256=digest(folder/"config.json")))
        if s["gains"]==[1.,1.]:
            native=feats
            exact=0
            for p,q in zip(images(PRIOR), images(folder),strict=True):
                with Image.open(p) as im, Image.open(q) as jm:
                    exact+=int(np.array_equal(np.asarray(im.convert("RGB")),np.asarray(jm.convert("RGB"))))
        diff=paired_sensitivity(feats,historic if s["gains"]==[1.,1.] else native,real,8,20261207)
        diff.pop("omitted_indices")
        records[key]=dict(gains=s["gains"],cache_sha256=digest(path),fid=fid_terms(feats,real)["fid"],
             relative_to="earlier same-weight generation" if s["gains"]==[1.,1.] else "current unit-gain generation",
             paired_delta=diff["full"]["difference"],approximate_t95=diff["approximate_t95"],
             median_feature_L2=float(np.median(np.linalg.norm(feats.astype(np.float64)-(historic if s["gains"]==[1.,1.] else native),axis=1))))
    record(OUT/"repeat128.json",dict(n=len(rows),same_weight_exact_RGB_count=exact,historical_fid=fid_terms(historic,real)["fid"],
           source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),PRIOR/"config.json",
           SEARCH/"design.json",SEARCH/"rounds/0.json",CACHE/"real.npz",CACHE/"flux/custom_svd_iter_r32.npz")},
           measurements=records,scope="CPU batch-8 clean Inception for every row. One repeated generation per prompt at unit gains. "
                 "Paired intervals measure sensitivity to prompt composition and share the reference rows."))


if __name__=="__main__":
    main()
