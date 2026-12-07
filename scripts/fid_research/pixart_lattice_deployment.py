"""Switch physical PixArt SVD32 rank-down implementations outside image generation."""
from pathlib import Path

import torch

from blackwell_quant.research import deterministic_down as fixed
from blackwell_quant.research import lattice_down as fused
from blackwell_quant.research.scope_control import install_scope, protected_text_kv
from blackwell_quant.runtime import generate_one, load_pipeline
import pixart_lattice_gauge as gauge
import pixart_rank32_atomic_lattice as pilot

DEFAULT_LIBRARY = fused.DEFAULT_LIBRARY
STATE = pilot.CAL / "svd_iter_r32"
META = pilot.ROOT / "results/pixart/search1024/svd_iter_r32/layer_metadata.json"
MISSING = object()
MODES = ("release", "plain", "hybrid")


def checked_sites(cores, gauges):
    names = set(cores)
    fixed_sites = {f"transformer_blocks.{i}.attn2.to_out.0" for i in range(28)}
    pilot.require(len(names) == 280 and names == set(gauges["layers"]) and fixed_sites <= names and
                  len({id(c) for c in cores.values()}) == len(cores), "Incomplete or aliased PixArt core collection")
    buffers = []
    for n,c in cores.items():
        item = gauges["layers"][n]
        pilot.require(c.precision == "nvfp4" and c.rank == 32 and c.torch_dtype == torch.bfloat16 and
                      (c.in_features,c.out_features) == (item["inputs"],item["outputs"]), "Wrong live native core at " + n)
        for role, width in (("down",c.in_features), ("up",c.out_features)):
            v = getattr(c, "proj_" + role)
            pilot.require(v.dtype == torch.bfloat16 and v.is_contiguous() and v.shape == (width,32), "Bad packed " + role)
            buffers.append((str(v.device),v.data_ptr(),v.data_ptr()+v.numel()*v.element_size()))
    sorted_buffers = sorted(buffers)
    pilot.require(len({b[0] for b in buffers}) == 1 and
                  all(a[2] <= b[1] for a,b in zip(sorted_buffers,sorted_buffers[1:])), "Packed D/U storage aliases another layer or device")
    return fixed_sites


def fixed_callable(original, dense, lut):
    def quantize(x,pad_size=256):
        if pad_size != 256:
            raise ValueError("Require 256-row Nunchaku packing")
        codes, scales, hidden = original(x,pad_size=pad_size)
        return codes, scales, fixed.packed_projection(x,dense,lut,hidden)
    return quantize


class Deployment:
    @torch.inference_mode()
    def __init__(self, candidate_up=None, library=DEFAULT_LIBRARY):
        self.native = load_pipeline("pixart")
        meta = install_scope(self.native.transformer,STATE,"pixart","all")
        pilot.require(meta == pilot.read(META), "Unexpected deployed PixArt native layout")
        gauges = gauge.load_gauges()
        cores = {n:self.native.transformer.get_submodule(n).native for n in meta}
        self.native.transformer.eval().requires_grad_(False)
        self.native.vae.eval().requires_grad_(False)
        self._prepare(cores,gauges,candidate_up,library)
        self.activate("release")

    def _prepare(self, cores, gauges, candidates, library):
        self.cores = cores
        self.current = None
        self.library = Path(library)
        self.fixed_sites = checked_sites(cores,gauges)
        candidates = {} if candidates is None else candidates
        pilot.require(all(n in cores and protected_text_kv(n) for n in candidates), "Only original-basis text K/V UP candidates are supported")
        device = next(iter(cores.values())).proj_down.device
        self.lut, proof = fixed.validate_layout(device)
        pilot.require(proof["analytic_offsets_equal_empirical"] and
                      torch.equal(self.lut.cpu(),fixed.analytic_offsets()), "Rank buffer layout mismatch")
        fused._load_kernel(self.library)
        self.methods = {n:(c.quantize, vars(c).get("quantize",MISSING)) for n,c in cores.items()}
        self.original, self.release, self.folded, self.fixed_calls, self.candidate_sha256 = {}, {}, {}, {}, {}
        packer = pilot.NunchakuWeightPacker(4)
        for n,c in cores.items():
            item = gauges["layers"][n]
            source = {"down":c.proj_down.detach().cpu().contiguous(), "up":c.proj_up.detach().cpu().contiguous()}
            pilot.require({k:pilot.words(v) for k,v in source.items()} == item["original"], "Original packed words differ at " + n)
            self.original[n] = {k:v.to(device,copy=True) for k,v in source.items()}
            proposed = candidates[n].detach().cpu().contiguous() if n in candidates else source["up"]
            pilot.require(proposed.shape == source["up"].shape and proposed.dtype == torch.bfloat16
                          and torch.isfinite(proposed).all(), "Different candidate UP layout or nonfinite words at " + n)
            self.release[n] = dict(down=self.original[n]["down"], up=self.original[n]["up"])
            if n in candidates:
                self.release[n]["up"] = proposed.to(device,copy=True)
                self.candidate_sha256[n] = pilot.words(proposed)
            if n in self.fixed_sites:
                dense = packer.unpack_lowrank_weight(c.proj_down.detach(),down=True).T.contiguous()
                self.fixed_calls[n] = fixed_callable(self.methods[n][0],dense,self.lut)
                continue
            folded = {k:gauge.folded_words(v,item,k=="down") for k,v in source.items()}
            pilot.require({k:pilot.words(v) for k,v in folded.items()} == item["folded"], "Folded packed words differ at " + n)
            if n in candidates:
                folded["up"] = gauge.project_up(n,proposed,gauges)
            self.folded[n] = {k:v.to(device,copy=True) for k,v in folded.items()}
        self.validation = dict(layout=proof, gauge_design_sha256=gauges["design_sha256"], gauge_manifest_sha256=pilot.sha(gauge.OUT/"gauges.json"),
                               total=len(cores),snapped=len(self.folded),fixed=len(self.fixed_sites),candidate_up_sha256=self.candidate_sha256)
        self._dirty = False

    def _unpatch(self, name):
        c = self.cores[name]
        previous = self.methods[name][1]
        if previous is not MISSING:
            setattr(c,"quantize",previous)
        elif "quantize" in vars(c):
            delattr(c,"quantize")

    @torch.inference_mode()
    def activate(self, mode):
        pilot.require(mode in MODES, "Unknown rank-down mode")
        if self.current == mode:
            return
        # Even a partially failed first activation can leave physical words or method overrides installed.
        self._dirty = True
        try:
            for n,c in self.cores.items():
                self._unpatch(n)
                bank = self.release[n] if mode == "release" or n in self.fixed_sites else self.folded[n]
                c.proj_down.copy_(bank["down"])
                c.proj_up.copy_(bank["up"])
                if mode == "release":
                    continue
                if n in self.fixed_sites:
                    if mode == "hybrid":
                        c.quantize = self.fixed_calls[n]
                else:
                    confirm = dict(matched_down=c.proj_down,matched_up=c.proj_up) if mode == "hybrid" else {}
                    c.quantize = fused.make_quantize(c,lattice=mode=="hybrid",library=self.library,**confirm)
            self.current = mode
        except BaseException:
            self.restore()
            raise

    @torch.inference_mode()
    def restore(self):
        if not self._dirty:
            return
        for n,c in self.cores.items():
            self._unpatch(n)
            c.proj_down.copy_(self.original[n]["down"])
            c.proj_up.copy_(self.original[n]["up"])
        self.current = None
        self._dirty = False

    def image(self, mode, row):
        pilot.require(self.current == mode and mode in MODES, "Activate the requested mode before generating")
        return generate_one(self.native,"pixart",row,1024,20)
