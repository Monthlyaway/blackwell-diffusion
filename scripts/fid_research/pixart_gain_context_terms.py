"""Resolve how much of each physical FID secant comes from the mean and covariance terms."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

import pixart_gain_fid_context as study
from search_fid_features import digest, fid_terms


def register():
    path = study.OUT/"term_design.json"
    spec = dict(parent=study.DESIGN_SHA, parent_implementation=digest(study.OUT/"implementation.json"),
                script=digest(Path(__file__)), components=["mean_squared_distance","covariance_distance"],
                question="Context changes both the generated mean and the covariance. Compute each component's physical secant "
                         "with the same four archives, normalized and unnormalized for changing active fraction. "
                         "For each M compare its change vs M=0 after normalizing by the active fraction. The two component "
                         "changes reconstruct the change in the physical FID slope. Holding prompts fixed mixes changes in "
                         "support rank, sample size, feature values and reduction mode; this decomposition tests which FID term matters.")
    if path.exists():
        if study.read(path)["plan"]!=spec:
            raise ValueError("Frozen FID term decomposition changed")
    else:
        if (study.PHYSICAL/"fit/completion.json").is_file() or list((study.PHYSICAL/"fit/features").glob("*.npz")):
            raise ValueError("Register before physical endpoint feature scores")
        study.record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=spec),immutable=True)


def analyze():
    register()
    spec,rows,context = study.register()
    center,probes,_ = study.physical_banks(spec,rows)
    real = study.training_reference(rows+study.read(study.GRID/"search200.json"))
    primary = study.read(study.OUT/"result.json")
    output = []
    for m,observed in zip(spec["M"],primary["contexts"],strict=True):
        if observed["M"]!=m or observed["active_rows"]!=len(center):
            raise ValueError("Context order changed")
        scores = [fid_terms(np.concatenate((context[:m],probes[p])),real) for p in study.PROBES]
        if not np.allclose([s["fid"] for s in scores], [observed["endpoint_fid"][p] for p in study.PROBES],
                           atol=1e-7,rtol=0):
            raise ValueError("Decomposition and primary experiment have different endpoint FIDs")
        terms={}
        for name in ("mean_squared_distance","covariance_distance"):
            v=np.array([(s[name]-t[name])/(2*spec["h"]) for t,s in zip(scores[::2],scores[1::2],strict=True)])
            res=v*observed["dilution_factor"]
            change=res-np.array(output[0]["terms"][name]["rescaled"]) if output else np.zeros_like(res)
            terms[name]=dict(slope=v.tolist(),rescaled=res.tolist(),rescaled_change_vs_zero=change.tolist())
        if not np.allclose(np.sum([t["rescaled"] for t in terms.values()],axis=0),observed["rescaled_physical"],rtol=0,atol=1e-7):
            raise ArithmeticError("Mean and covariance do not reconstruct total physical slope")
        output.append(dict(M=m,terms=terms))
    study.record(study.OUT/"term_result.json",dict(primary=digest(study.OUT/"result.json"),plan=digest(study.OUT/"term_design.json"),
                                                contexts=output),immutable=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","analyze"))
    register() if parser.parse_args().stage=="register" else analyze()
