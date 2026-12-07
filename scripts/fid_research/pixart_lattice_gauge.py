"""Bind and restore packed rank-32 BF16 factors for the full PixArt atomic lattice."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import pixart_rank32_atomic_lattice as pilot

DESIGN = "62925f5244afb2ec59889146249c05be8af9daddfcc534214d3963cb022ecaf4"
OUT = pilot.OUT.with_name("rank32_atomic_lattice_full_v1")


def load_gauges(path=OUT/"gauges.json"):
    """Load all the exponents and authenticate them against the full calibration receipt."""
    path = Path(path)
    gauge = pilot.read(path)
    proof = pilot.read(path.with_name("results.json"))
    design = pilot.read(OUT/"design.json")
    pilot.require(pilot.sha(OUT/"design.json") == gauge["design_sha256"] == proof["design_sha256"] == DESIGN and
                  gauge["helper_sha256"] == pilot.sha(Path(__file__)) and
                  proof["gauges_sha256"] == pilot.sha(path) and (gauge["tile_width"],gauge["rank"],gauge["shared_exponent"]) == (128,32,-12)
                  and len(gauge["layers"]) == len(design["layers"]) == 280 and set(gauge["layers"]) == set(design["layers"]),
                  "Different full-model calibration receipt")
    for name, item in gauge["layers"].items():
        exponent_array(item)
        pilot.require(item["inputs"] % 128 == 0 and item["tiles"] == item["inputs"]//128
                      and item["cap"] == (1<<24)//item["tiles"], "Different input tile layout at " + name)
    return gauge


def exponent_array(item):
    exp = item["exponents"]
    pilot.require(isinstance(exp, list) and len(exp) == 32 and all(type(e) is int and -126 <= e <= 126 for e in exp),
                  "Expected 32 integer binary exponents")
    return np.array(exp,dtype=np.int32)


def folded_words(packed, item, down):
    """Return contiguous host BF16 storage in Nunchaku's physical packing."""
    packer = pilot.NunchakuWeightPacker(4)
    pilot.require(packed.dtype == torch.bfloat16 and packed.shape == ((item["inputs"] if down else item["outputs"]), 32),
                  "Packed matrix has wrong BF16 layout")
    logical = packer.unpack_lowrank_weight(packed.detach().cpu().contiguous(),down=down)
    exp = exponent_array(item)
    folded = pilot.fold(logical.float().numpy(), exp[:,None] if down else -exp[None,:])
    return packer.pack_lowrank_weight(torch.from_numpy(folded).bfloat16(), down=down).contiguous()


def project_up(name, original_basis_packed_up, gauges):
    """Map a fully built original-basis UP candidate into the already-installed gauge."""
    item = gauges["layers"][name]
    packed = original_basis_packed_up.detach().cpu().contiguous()
    # Original-basis ownership is a caller contract. Reject the detectable double transform of the baseline.
    checksum = pilot.words(packed)
    pilot.require(item["original"]["up"] == item["folded"]["up"] or checksum != item["folded"]["up"],
                  "Expected original-basis UP, received the folded baseline")
    return folded_words(packed,item,False).to(original_basis_packed_up.device)


@contextmanager
def installed(cores, gauges):
    """Temporarily replace all packed D/U words, including recovery on partial installation failure."""
    pilot.require(set(cores) == set(gauges["layers"]), "Incomplete native core list")
    saved, replacements = {}, {}
    for name, core in cores.items():
        item = gauges["layers"][name]
        saved[name], replacements[name] = {}, {}
        for role,down in (("down",True),("up",False)):
            original = getattr(core,"proj_" + role).detach().to("cpu",copy=True).contiguous()
            pilot.require(pilot.words(original) == item["original"][role], "Unexpected original " + name + "/" + role)
            folded = folded_words(original,item,down)
            pilot.require(pilot.words(folded) == item["folded"][role], "Folded fingerprint mismatch at " + name + "/" + role)
            saved[name][role], replacements[name][role] = original,folded
    installed_names = []
    try:
        with torch.no_grad():
            for name,core in cores.items():
                installed_names.append(name)
                core.proj_down.copy_(replacements[name]["down"])
                core.proj_up.copy_(replacements[name]["up"])
        yield
    finally:
        with torch.no_grad():
            for name in reversed(installed_names):
                for role in ("down","up"):
                    getattr(cores[name],"proj_" + role).copy_(saved[name][role])
