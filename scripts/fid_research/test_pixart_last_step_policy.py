"""CPU checks of the final-step intervention and prospective FID promotion rule."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import pixart_last_step_verify as verify


def check_mode():
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.tensor([0.125], dtype=torch.bfloat16)

        def get_submodule(self, path):
            assert path == verify.LAYER
            return SimpleNamespace(native=SimpleNamespace(bias=self.bias))

        def forward(self):
            return self.bias.item()

    pipe = SimpleNamespace(transformer=Transformer())
    policy = verify.StepPolicy(pipe, torch.tensor([0.125]), torch.tensor([0.25]))

    def generate(p, _model, row, resolution, steps):
        assert resolution == 1024 and steps == 20
        values = [p.transformer() for _ in range(steps)]
        if row.get("fail"):
            raise RuntimeError("synthetic generation failure")
        return values

    with patch.object(verify, "generate_one", generate):
        for arm, expected in (("last_step", [0.125] * 19 + [0.25]), ("all_steps", [0.25] * 20),
                              ("original", [0.125] * 20), ("last_step", [0.125] * 19 + [0.25])):
            policy.set(arm)
            assert policy.render(arm, {}) == expected
        try:
            policy.render("last_step", {"fail": True})
        except RuntimeError as error:
            assert str(error) == "synthetic generation failure"
        else:
            raise AssertionError("Expected injected failure")
        assert pipe.transformer.bias.item() == 0.125 and not pipe.transformer._forward_pre_hooks


def check_gate():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = {"source_sha256": verify.digest(verify.CONFIG), "heldout_manifest_sha256": verify.digest(verify.PANEL)}
        (root / "design.json").write_text(json.dumps(data))
        (root / "training.json").write_text("[]")
        (root / "frozen_bias.pt").write_bytes(b"test-gate-only")
        for folds, allow in (([-1., -1., -1., 2.], True), ([-1., -1., 1., 1.], False)):
            selection = {"design_sha256": verify.digest(root / "design.json"),
                         "training_sha256": verify.digest(root / "training.json"),
                         "checkpoint_sha256": verify.digest(root / "frozen_bias.pt"),
                         "ranked": [{"fid1000": 20., "fold_deltas": [0.] * 4}, {"fid1000": 19., "fold_deltas": folds}],
                         "winner": 1, "run_independent": allow}
            (root / "selection.json").write_text(json.dumps(selection))
            assert verify.receipt(root)[1]["run_independent"] == allow


if __name__ == "__main__":
    check_mode()
    check_gate()
    print("Original, all-step and last-step routes, restoration on failure, and frozen FID gate passed.")
