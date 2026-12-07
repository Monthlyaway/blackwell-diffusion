"""Export the learned static packed biases over an existing native PixArt SVD32 backbone."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from confirm_pixart_terminal import BANK, DEFAULT_PILOT, STATE, frozen_biases
from run_experiments import state_fingerprint


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def install_bias_file(transformer, file, parent_state_dir):
    """Apply to a fresh transformer already packed from parent_state_dir, once before inference."""
    with safe_open(file, framework="pt", device="cpu") as patch:
        metadata = patch.metadata()
        if metadata.get("format") != "pixart-nunchaku-packed-bias-v1":
            raise ValueError("Unrecognized native bias file")
        if state_fingerprint(parent_state_dir) != metadata["parent_state_fingerprint"]:
            raise ValueError("Bias file belongs to another SVD32 calibration")
        original = json.loads(metadata["original_bias_sha256"])
        if set(patch.keys()) != set(original):
            raise ValueError("Incomplete packed bias file")
        changes = []
        for key in patch.keys():
            module = transformer.get_submodule(key)
            target = module.native.bias
            value = patch.get_tensor(key)
            if (module.rank != 32 or module.outer != "unit" or target.shape != value.shape
                    or target.dtype != torch.bfloat16 or value.dtype != target.dtype
                    or tensor_sha256(target) != original[key]):
                raise ValueError(f"Incompatible native module at {key}")
            changes.append((target, value.to(target.device)))
    with torch.no_grad():
        for target, value in changes:
            target.copy_(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["scalar", "terminal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sides, sources = frozen_biases(DEFAULT_PILOT, BANK, True)
    parent = sides["original"]
    weights = {key:value.contiguous() for key,value in sides[args.arm].items() if not torch.equal(value, parent[key])}
    original = {key:tensor_sha256(parent[key]) for key in weights}
    metadata = {"format":"pixart-nunchaku-packed-bias-v1", "role":args.arm,
                "parent_state_fingerprint":state_fingerprint(STATE),
                "original_bias_sha256":json.dumps(original,sort_keys=True),
                "selection_sha256":sources[args.arm+"_selection_sha256"]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(weights, tmp, metadata=metadata)
        with safe_open(tmp,framework="pt",device="cpu") as packed:
            if packed.metadata()!=metadata or set(packed.keys())!=set(weights):
                raise ValueError("Invalid export")
            for key in weights:
                if not torch.equal(packed.get_tensor(key),weights[key]):
                    raise ValueError(f"Exported bytes differ at {key}")
        if args.output.exists():
            with safe_open(args.output,framework="pt",device="cpu") as old:
                if (old.metadata()!=metadata or set(old.keys())!=set(weights) or
                        any(not torch.equal(old.get_tensor(k),v) for k,v in weights.items())):
                    raise ValueError(f"A different checkpoint already exists at {args.output}")
        else:
            tmp.replace(args.output)
        print(args.arm,len(weights),"packed biases",args.output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
