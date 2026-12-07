"""Install four five-block K gains and one shared V gain on the ordinary rank32 SANA NVFP4 deployment."""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch

from blackwell_quant.research.deterministic_down import DeterministicDown
import sana_masked_kv_deploy as packed
import sana_masked_kv_fid as parent
from sana_masked_kv_panel import OUT as PARENT
from sana_masked_kv_proposal import NAMES, SHAPE, load_proposals


def coordinates(point):
    try:
        values=tuple(float(x) for x in point)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Expected four K gains and one V gain") from error
    if len(values)!=5 or not all(math.isfinite(x) and -.5<=x<=1.5 for x in values):
        raise ValueError("All five SANA gains must be finite and within [-0.5, 1.5]")
    return values


def packed_bank(proposals, point):
    gains=coordinates(point)
    if set(proposals)!=set(NAMES):
        raise ValueError("Missing or extra SANA K/V projection")
    result={}
    for name in NAMES:
        block=int(name.split(".")[1])
        g=gains[4 if name.endswith("to_v") else block//5]
        a,b=proposals[name]
        if any(x.dtype!=torch.bfloat16 or x.shape!=SHAPE or x.device.type!="cpu" or not torch.isfinite(x).all()
               for x in (a,b)):
            raise ValueError("Invalid CPU BF16 fitted pair at "+name)
        if g==0.:
            up=a
        elif g==1.:
            up=b
        else:
            up=(a.double()+g*(b.double()-a.double())).bfloat16()
        result[name]=packed.pack_up(up)
    return result


def physical_hash(proposals, point):
    """Use the parent's byte encoding and layer order so tied coordinates share physical identities."""
    return packed._hash_bank(packed_bank(proposals,point))


class DepthDeployment:
    """Load one ordinary transformer. Switch only packed up factors outside timed generator calls."""
    def __init__(self, proposals, points, stable=False):
        proposals=load_proposals() if proposals is None else proposals
        self.points={label:coordinates(point) for label,point in points.items()}
        if not self.points:
            raise ValueError("At least one labeled point is required")
        cfg=parent.read(parent.CONFIG)
        impl=parent.read(PARENT/"fid_implementation.json")
        if (impl["source_config_sha256"]!=parent.digest(parent.CONFIG) or
                impl["layer_metadata_sha256"]!=parent.digest(parent.CONFIG.with_name("layer_metadata.json")) or
                impl["state_fingerprint"]!=cfg["state_fingerprint"] or
                parent.state_fingerprint(parent.ROOT/cfg["state_dir"])!=impl["state_fingerprint"] or
                any(parent.digest(parent.ROOT/"src/blackwell_quant"/k)!=v for k,v in cfg["runtime_sha256"].items())):
            raise ValueError("Changed ordinary parent SANA state or runtime")
        if physical_hash(proposals,(1.,)*5)!=impl["physical_sha256"][parent.label(parent.FULL)]:
            raise ValueError("Wrong fitted uncentered SANA K/V proposal endpoints")
        native=parent.NativeSANA(proposals,impl["physical_sha256"])
        self.pipe=native.pipe
        self.targets=native.bound.targets
        self.current_physical=native.bound.current
        if self.current_physical!=impl["physical_sha256"][parent.label(parent.BASE)]:
            raise ValueError("Packed live baseline differs from registered physical SVD32")
        self.current=None
        self.physical={}
        self.banks={}
        for label,point in self.points.items():
            bank=packed_bank(proposals,point)
            sha=packed._hash_bank(bank)
            tied=(point[0],point[4])
            if len(set(point[:4]))==1 and tied in parent.GRID and sha!=impl["physical_sha256"][parent.label(tied)]:
                raise ValueError("Depth anchor or tied physical point differs from its parent checkpoint")
            if sha not in self.banks:
                self.banks[sha]={name:t.to(self.targets[name].device) for name,t in bank.items()}
            self.physical[label]=sha
        self.stable=bool(stable)
        self.controller=DeterministicDown(self.pipe.transformer) if self.stable else None
        if self.stable:
            v=self.controller.validation
            pilot=parent.read(PARENT.parent/"deterministic_down_pilot16/layout_validation.json")
            if (v["layout_sha256"]!=pilot["layout_sha256"] or v["layers"]!=200 or not v["repeated_triton_bit_exact"] or not v["analytic_offsets_equal_empirical"]
                    or v["layout_elements"]!=8192):
                raise ValueError("Fixed-order rank32 projection failed native SANA validation")

    def enabled(self):
        return self.controller.enabled() if self.stable else nullcontext()

    @torch.no_grad()
    def activate(self,label):
        sha=self.physical[label]
        if sha!=self.current_physical:
            self.current=None
            self.current_physical=None
            for name,t in self.targets.items():
                t.copy_(self.banks[sha][name])
            self.current_physical=sha
        self.current=label
        return sha

    def image(self,label,row):
        if label!=self.current or self.physical[label]!=self.current_physical:
            raise ValueError("Image requested before installing its depth checkpoint")
        if self.stable and not self.controller.active:
            raise RuntimeError("The registered stable search must run inside deployment.enabled()")
        return parent.generate_one(self.pipe,"sana",row,1024,20)
