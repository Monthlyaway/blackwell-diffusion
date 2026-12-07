"""CPU regression for final promotion, scoring, paired timing and resumable reporting."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import flux_dev_final5000 as final
from search_flux_gains import BASE, Campaign, save
import search_flux_gains


class FixtureCampaign(Campaign):
    """Use the production orchestration with small image outputs and CPU features."""

    def __init__(self, args, design, info, control):
        self.args, self.design, self.control = args, design, control
        self.evaluator = self

    def fid_features(self, paths):
        features = np.zeros((len(paths), 2048), dtype=np.float32)
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                features[i, 0] = image.getpixel((0, 0))[0] / 255
        return features

    def apply(self, chosen):
        self.unit = tuple(chosen) == BASE

    def image(self, row):
        return Image.new("RGB", (8, 8), (row["seed"] + int(self.unit) * 20, 0, 0))


def main():
    chosen = [1.0625, 1.]
    for gains, quality, ratio, accepted in ((chosen, 1.9, 1.05, True), (chosen, 2., 1., False),
            (chosen, 2.1, 1., False), (BASE, 1.9, 1., False), (chosen, 1.9, 1.051, False)):
        assert final.verdict(gains, quality, 2., ratio) == accepted
    with TemporaryDirectory() as temporary, ExitStack() as stack:
        root = Path(temporary)
        out = root / "trial"
        rows = []
        for i in range(20):
            path = root / f"{i}.png"
            Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
            rows.append(dict(id=f"fixture:{i}", filename=str(i), seed=i, reference_image=str(path), prompt=str(i)))
        manifest = root / "manifest.json"
        save(manifest, rows)
        policy = dict(extractor_sha256=final.digest(final.DEFAULT_ASSETS / "inception-2015-12-05.pt"),
                      blas_thread_environment={})
        numeric = dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32)
        study = dict(feature_policy=policy, package_versions={}, base_component_hashes={}, generator_tf32=numeric,
                     source={"official": {"encoder_provenance": {"fixture": True}}})
        decision = dict(advance=True, chosen=chosen, protocol_sha256="fixture")
        save(out / "selection.json", decision)
        stack.enter_context(patch.multiple(final, OUT=out, MANIFEST=manifest, Campaign=FixtureCampaign,
                                           exclusive=lambda: None, complete_references=lambda r: "fixture"))
        stack.enter_context(patch.object(search_flux_gains, "exclusive", lambda: None))
        stack.enter_context(patch.multiple(final.flux_dev, encode_rows=lambda r: None,
            embedding_path=lambda row: Path(row["reference_image"]), load_pipeline=lambda kind: object(),
            generate_one=lambda pipe, row, **kw: Image.new("RGB", (8, 8))))
        stack.enter_context(patch.multiple(torch.cuda, synchronize=lambda: None, empty_cache=lambda: None,
            get_device_name=lambda: "5090 fixture", get_device_capability=lambda: (12, 0)))
        final.measured(study, rows, rows, decision)
        result = final.read(out / "confirmation.json")
        assert result["paired_selected_minus_official"]["full"]["difference"] < 0
        assert set(final.read(out / "latency.json")["measurements"]) == {"selected", "official", "bf16"}
        files = ("confirmation.json", "latency.json", "design.json", "timings/native.json", "timings/bf16.json")
        frozen = [final.digest(out / f) for f in files]
        final.measured(study, rows, rows, decision)
        assert frozen == [final.digest(out / f) for f in files]
    print("CPU final gate, matched scoring, paired FID, dedicated timing and resume passed")


if __name__ == "__main__":
    main()
