"""Export the frozen gain vector as conventional native layer state files."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker

from blackwell_quant.runtime import ROOT
from run_experiments import sha256_file, state_fingerprint
from search_gains import record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    source = json.loads((a.run / "source.json").read_text())
    config_path = Path(source["source"]) / "config.json"
    config = json.loads(config_path.read_text())
    inputs = ROOT / config["state_dir"]
    if sha256_file(config_path) != source["config_sha256"] or state_fingerprint(inputs) != source["state_fingerprint"]:
        raise ValueError("Quantized parent changed")
    selection_sha = sha256_file(a.run / "selection.json")
    gains = json.loads((a.run / "selection.json").read_text())["chosen"]
    if a.output.exists():
        proof = json.loads((a.output / "export.json").read_text())
        if proof["selection_sha256"] != selection_sha or proof["state_fingerprint"] != state_fingerprint(a.output):
            raise ValueError("Destination differs from requested export")
        print(json.dumps(proof))
        return
    a.output.parent.mkdir(parents=True, exist_ok=True)
    packer = NunchakuWeightPacker(bits=4)
    mapped = {name.removesuffix(".core"): group for name, group in source["layers"].items()}
    files = sorted(inputs.glob("*.pt"))
    if set(mapped) != {f.stem for f in files}:
        raise ValueError("Layer coverage mismatch")
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "state"
        stage.mkdir()
        changed = 0
        for f in files:
            gain = gains[mapped[f.stem]]
            dest = stage / f.name
            if gain == 1:
                os.link(f, dest)
                continue
            state = torch.load(f, weights_only=True, mmap=True, map_location="cpu")
            original = state["up"].bfloat16()
            def pack(matrix):
                return packer.pack_lowrank_weight(packer.pad_lowrank_weight(matrix, down=False), down=False)
            updated = (original.float() * gain).bfloat16()
            if not torch.equal(pack(updated), (pack(original).float() * gain).bfloat16()):
                raise ValueError(f"Packed factor differs from searched gain at {f.stem}")
            state["up"] = updated.to(state["up"].dtype)
            state["terminal_fid_gain"] = {"gain": gain, "source_metrics_refer_to_parent": True,
                                         "selection_sha256": selection_sha}
            torch.save(state, dest)
            changed += 1
        record(stage / "export.json", {"selection_sha256": selection_sha, "gains": gains,
               "parent": str(inputs), "parent_fingerprint": source["state_fingerprint"], "layers": len(files),
               "changed_and_packed_equivalence_checked": changed, "unchanged_hardlinks": len(files) - changed,
               "state_fingerprint": state_fingerprint(stage)})
        stage.rename(a.output)
    print((a.output / "export.json").read_text())

if __name__ == "__main__":
    main()
