"""CPU fixtures for prospective PixArt MJHQ confirmation registration."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pixart_lattice_fid_panels as panel


class PanelTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "results/pixart/test_lattice"
        self.archive = self.root / "source.zip"
        self.prior = self.root / "results/mar/fresh400.json"
        self.prior.parent.mkdir(parents=True)
        self.prior.write_bytes(panel.json_bytes([
            {"id": "mjhq:id_alias", "filename": "file_alias", "prompt": "Ａ New! Photo", "seed": panel.official_seed("seed_alias")}
        ]))
        self.payloads = {f"{cat}_{i}": f"{cat}_{i}".encode() for cat in range(10) for i in range(10)}
        self.meta = {name: dict(category="c" + name.split("_")[0], prompt="unique/" + name) for name in self.payloads}
        for name, prompt in {
            "id_alias": "id only", "file_alias": "file only", "seed_alias": "seed collision",
            "text_alias": "a  NEW photo", "materialized": "prior source photo", "duplicate_bytes": "different text",
            "prior_text": "PRIOR...source photo", "material_seed": "previously used implicit seed",
        }.items():
            self.meta[name] = dict(category="c0", prompt=prompt)
            self.payloads[name] = name.encode()
        self.payloads["duplicate_bytes"] = self.payloads["materialized"]
        source = self.root / "results/sana/old/references/c0/materialized.jpg"
        source.parent.mkdir(parents=True)
        source.write_bytes(self.payloads["materialized"])
        with ZipFile(self.archive, "w") as zf:
            for name, content in self.payloads.items():
                zf.writestr(f"{self.meta[name]['category']}/{name}.jpg", content)
        self.rel = str(self.prior.relative_to(self.root))

    def run_panel(self, required=None, pin=None):
        official = panel.official_seed
        def seed(name):
            return official("materialized" if name == "material_seed" else name)
        with patch.object(panel, "official_seed", seed):
            return panel.freeze_panel(self.root, self.out, self.meta, self.archive, panel.objhash(self.meta),
                                      panel.digest(self.archive), pin or {}, {self.rel} if required is None else required, 10)

    def test_disjoint_fingerprints_groups_and_byte_identity(self):
        rows, info = self.run_panel()
        self.assertEqual(set(self.payloads).intersection(r["filename"] for r in rows),
                         {f"{c}_{i}" for c in range(10) for i in range(10)})
        self.assertEqual(info["categories"], {"c" + str(c): 10 for c in range(10)})
        hashes = [sha256(Path(r["reference_image"]).read_bytes()).hexdigest() for r in rows]
        self.assertEqual(panel.objhash(hashes), info["references_sha256"])
        for r in rows:
            self.assertEqual(Path(r["reference_image"]).read_bytes(), self.payloads[r["filename"]])
        audit = panel.read(self.out / "panel_audit.json")
        self.assertTrue(audit["inventory"]["mar_results_directory_present"])
        self.assertEqual(audit["inventory"]["prior_materialized_count"], 1)
        self.assertEqual(audit["omission_categories"], [{"c" + str(c): 1 for c in range(10)}] * 10)

    def test_replay_is_immutable_and_ignores_later_derived_inputs(self):
        rows, info = self.run_panel()
        paths = [self.out / "panel_audit.json", self.out / "confirm400.json", Path(rows[0]["reference_image"])]
        before = [p.stat().st_mtime_ns for p in paths]
        (self.prior.parent / "search80.json").write_bytes(panel.json_bytes(rows))
        (self.out / "winner.json").write_text("{}")
        self.assertEqual((rows, info), self.run_panel())
        self.assertEqual(before, [p.stat().st_mtime_ns for p in paths])
        self.assertFalse((self.out / ".panel_pending.json").exists())

    def test_refuse_late_registration_without_reading_output(self):
        image = self.out / "images/search/000.png"
        image.parent.mkdir(parents=True)
        image.touch()
        with self.assertRaisesRegex(ValueError, "Cannot prospectively freeze"):
            self.run_panel()
        image.unlink()
        (self.out / "fid.json").touch()
        with self.assertRaisesRegex(ValueError, "Cannot prospectively freeze"):
            self.run_panel()
        self.assertFalse((self.out / "confirm400.json").exists())

    def test_changed_historical_manifest_and_absent_or_forged_pin(self):
        with self.assertRaisesRegex(ValueError, "Missing mandatory"):
            self.run_panel(required={"missing"})
        with self.assertRaisesRegex(ValueError, "Changed pinned source"):
            self.run_panel(pin={self.prior: "forgery"})
        self.run_panel()
        self.prior.write_bytes(panel.json_bytes([{"id": "another", "prompt": "different"}]))
        with self.assertRaisesRegex(ValueError, "Changed exclusion manifest"):
            self.run_panel()

    def test_fail_closed_for_missing_or_modified_frozen_reference(self):
        rows, _ = self.run_panel()
        path = Path(rows[0]["reference_image"])
        path.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Frozen file missing or changed"):
            self.run_panel()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Frozen file missing or changed"):
            self.run_panel()
        self.assertFalse(path.exists())

    def test_interrupted_materialization_resumes_original_exclusion_inventory(self):
        install = panel.install
        def interrupt(path, raw, **kwargs):
            if path.suffix == ".jpg":
                raise RuntimeError("interrupted")
            install(path, raw, **kwargs)
        with patch.object(panel, "install", interrupt), self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_panel()
        self.assertTrue((self.out / ".panel_pending.json").is_file())
        (self.prior.parent / "fit100.json").write_bytes(panel.json_bytes([
            {"id": "mjhq:0_0", "filename": "0_0", "prompt": "unique/0_0"}
        ]))
        rows, _ = self.run_panel()
        self.assertIn("0_0", {r["filename"] for r in rows})
        self.assertFalse((self.out / ".panel_pending.json").exists())


if __name__ == "__main__":
    unittest.main()
