"""Rebuild a native calibration state, or extract its verified BF16 up factors, on CPU."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_dict(values):
    # Match the filename -> file SHA-256 fingerprint used by run_experiments.py.
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def native_layer_hash(state):
    # All inputs consumed by the ordinary native loader, including the compact
    # residual decoder and runtime configuration. Calibration wall time and
    # filesystem paths can legitimately differ across installations.
    fields = {key: state[key] for key in ("layer", "model", "method", "config", "residual_storage")}
    for key in ("up", "down", "smooth", "permutation", "scales", "global_scale", "residual_nibbles"):
        value = state[key]
        if value is None:
            fields[key] = None
        else:
            raw = value.contiguous().reshape(-1).view(torch.uint8).numpy()
            fields[key] = [str(value.dtype), list(value.shape), hashlib.sha256(raw).hexdigest()]
    return hash_dict(fields)


def layers(directory):
    files = sorted(directory.glob("*.pt"))
    if not files:
        raise ValueError(f"No native calibration layers under {directory}")
    return files


def verify_state(directory, expected, count):
    files = layers(directory)
    if len(files) != count:
        raise ValueError(f"Wrong layer count under {directory}: {len(files)} != {count}")
    archive = hash_dict({file.name: sha_file(file) for file in files})
    if archive != expected["state_fingerprint"]:
        weights = hash_dict({p.name: native_layer_hash(load_layer(p)) for p in files})
        if weights != expected["native_weights_sha256"]:
            raise ValueError(f"Native weights or configuration differ under {directory}")
    return archive


def load_layer(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def read_spec(bundle):
    spec = json.loads((bundle / "manifest.json").read_text())
    if spec["format"] != "blackwell-diffusion/native-up-v1":
        raise ValueError("Unsupported native up adapter format")
    return spec


def write_blob(folder, layer_names, output):
    tensors = {name: load_layer(folder / (name + ".pt"))["up"].contiguous().clone() for name in layer_names}
    if any(value.dtype != torch.bfloat16 for value in tensors.values()):
        raise ValueError("Expected BF16 logical up factors in the deployed state")
    save_file(tensors, str(output))


def export(bundle, state, output):
    spec = read_spec(bundle)
    verify_state(state, spec["result"], spec["layer_count"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "up.safetensors"
        write_blob(state, spec["changed_layers"], candidate)
        if sha_file(candidate) != spec["adapter_sha256"]:
            raise ValueError("Extracted adapter differs from the published payload")
        try:
            os.link(candidate, output)
        except FileExistsError:
            if sha_file(output) != spec["adapter_sha256"]:
                raise FileExistsError(f"Different adapter at {output}")
    return spec["adapter_sha256"]


def install(bundle, baseline, output):
    spec = read_spec(bundle)
    payload = bundle / "up.safetensors"
    if sha_file(payload) != spec["adapter_sha256"]:
        raise ValueError("Incorrect adapter SHA-256")
    verify_state(baseline, spec["baseline"], spec["layer_count"])
    if output.exists():
        return verify_state(output, spec["result"], spec["layer_count"])
    weights = load_file(str(payload), device="cpu")
    if set(weights) != set(spec["changed_layers"]):
        raise ValueError("Incorrect adapter layer names")
    if output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError("Choose a state directory outside the baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "state"
        stage.mkdir()
        for path in layers(baseline):
            dest = stage / path.name
            if path.stem not in weights:
                shutil.copyfile(path, dest)
                continue
            state = load_layer(path)
            up = weights[path.stem]
            if up.dtype != torch.bfloat16 or up.shape != state["up"].shape:
                raise ValueError(f"Wrong up tensor for {path.stem}")
            # The verified SANA .pt archive holds a 2240-row logical view on
            # 2304-row zero-padded storage. Only the logical rows are shipped.
            storage = up.new_zeros((spec["up_storage_rows"], up.shape[1]))
            state["up"] = storage[:up.shape[0]].copy_(up)
            torch.save(state, dest)
        archive = verify_state(stage, spec["result"], spec["layer_count"])
        try:
            stage.rename(output)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return verify_state(output, spec["result"], spec["layer_count"])
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, source in (("install", "baseline"), ("export", "state")):
        command = commands.add_parser(name)
        command.add_argument("bundle", type=Path)
        command.add_argument(source, type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "install":
        print(install(args.bundle, args.baseline, args.output))
    else:
        print(export(args.bundle, args.state, args.output))
