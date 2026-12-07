"""CPU checks for independent selection, randomized orders, same-prefix contrasts and resumable scoring."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

import pixart_fid_kid_confirm400 as run


class Features:
    def fid_features(self, paths):
        x = np.zeros((len(paths),2048),dtype=np.float32)
        for i,path in enumerate(paths):
            with Image.open(path) as img:
                x[i,0] = img.getpixel((0,0))[0]
        return x


def write_fit(root, role, selected, original, fractions):
    root.mkdir(parents=True)
    step = fractions.index(.2) if not torch.equal(original,selected) else 0
    rows = [dict(fraction=f,weight=run.sha_tensor(original),**{role:float(i+1)}) for i,f in enumerate(fractions)]
    rows[step][role] = -1.
    rows[step]["weight"] = run.sha_tensor(selected)
    ckpt = root/"frozen_up.safetensors"
    save_file(dict(original_up=original.clone(),logical_up=selected.clone()),str(ckpt))
    run.record(root/"fit_selection.json", dict(design_sha256=role, checkpoint_sha256=run.digest(ckpt),training=rows,
               reference_features_sha256="real",fit_winner_index=step,fraction=fractions[step]))


def main():
    panel, labels, design = run.register()
    for n in (2,3,4):
        arms = [str(i) for i in range(n)]
        order = run.orders(panel,arms,"generation")
        assert order==run.orders(panel,arms,"generation")
        for cat in {r["category"] for r in panel}:
            for arm in arms:
                counts=Counter(order[r["id"]].index(arm) for r in panel if r["category"]==cat)
                assert len(counts)==n and max(counts.values())-min(counts.values())<=1
    assert len(panel)==400 and sorted(Counter(labels).values())==[40]*10
    with TemporaryDirectory() as temp:
        root=Path(temp)
        out=root/"out"
        fits={k:root/k for k in ("fid","kid")}
        base=torch.zeros((1152,32),dtype=torch.bfloat16)
        moved=base+1
        fractions=design["fractions"]
        run.record(out/"protocol.json",{})
        run.record(out/"implementation.json",{})
        for k in fits:
            write_fit(fits[k],k,moved,base,fractions)
        with patch.multiple(run, OUT=out,FITS=fits):
            roles,weights=run.freeze(dict(fractions=fractions,real_feature_sha256="real",original_up_sha256=run.sha_tensor(base)),
                                     dict(fid="fid",kid="kid"))
            assert roles==dict(svd32="svd32",fid="fid",kid="fid") and len(weights)==2
            rows=[]
            for i in range(20):
                p=root/(str(i)+".png")
                Image.new("RGB",(4,4),(i,0,0)).save(p)
                rows.append(dict(id=str(i),filename=str(i),category=str(i%10),seed=i,reference_image=str(p)))
            def image(v):
                return Image.new("RGB",(4,4),(v,0,0))
            def capture(pipe,row,steps,size):
                return row["seed"],image(row["seed"]+1)
            def replay(pipe,cap,w,ev):
                return image(cap+1+int(w[0,0])),None
            def ordinary(pipe,ctrl,k,row):
                return image(row["seed"]+1+(k!="svd32")*2)
            schedule=run.orders(rows,list(weights)+["capture"],"generation")
            ev=Features()
            with patch.multiple(run,capture_packed=capture,replay_up=replay,ordinary=ordinary,exclusive=lambda:None), patch.object(torch.cuda,"synchronize",lambda:None):
                run.render(None,{},weights,rows,schedule,"run",ev)
                p=run.img_path("paired","fid",rows[0])
                p.write_bytes(b"partial fixture")
                assert not run.published(rows[0],weights,schedule[rows[0]["id"]],"run")
                run.render(None,{},weights,rows,schedule,"run",ev)
                run.score(rows,np.arange(20)%10,roles,weights,schedule,"run",ev,dict(fixture=True))
                run.benchmark(None,{},list(weights),rows,"run")
                first=run.digest(out/"fid.json"),run.digest(out/"latency.json")
                run.render(None,{},weights,rows,schedule,"run",ev)
                run.score(rows,np.arange(20)%10,roles,weights,schedule,"run",ev,dict(fixture=True))
                run.benchmark(None,{},list(weights),rows,"run")
                assert (run.digest(out/"fid.json"),run.digest(out/"latency.json"))==first
            report=run.read(out/"fid.json")
            assert set(report["physical_fid"])=={"paired/fid","paired/svd32","ordinary/fid","ordinary/svd32"}
            for mode in ("paired","ordinary"):
                assert report["contrasts"][mode+"/kid_minus_fid"]["approximate_t95"]==[0.,0.]
            assert abs(report["contrasts"]["paired/fid_minus_svd32"]["delta"]-3)<1e-9
            assert abs(report["contrasts"]["ordinary/fid_minus_svd32"]["delta"]-8)<1e-9
    print("Verified 400-row exclusions and orders, physical alias, six paired/deployed comparisons, recovery and timing.")


if __name__=="__main__":
    main()
