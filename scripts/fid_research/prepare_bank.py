"""Draw disjoint, category-balanced MJHQ working and final panels reproducibly."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

from audit_next_round_data import lexical
from atomic_metadata import atomic_write_text
from prepare_data import official_seed, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("artifacts/data"))
    p.add_argument("--output", type=Path, default=Path("results/fid_protocol"))
    p.add_argument("--extract", action="store_true", help="Materialize working-panel references")
    p.add_argument("--extract-panels", nargs="+", choices=("anchor1000", "search400", "verification2000", "final5000"),
                   help="Materialize the listed reference panels from the registered source archive")
    a = p.parse_args()
    data = a.data.resolve()
    meta_path = data / "sources/mjhq/meta_data.json"
    protocol = json.loads((data / "protocol.json").read_text())
    if sha256(meta_path) != protocol["mjhq"]["files"][0]["sha256"]:
        raise ValueError("MJHQ metadata differs from the pinned source")
    meta = json.loads(meta_path.read_text())
    excluded = set()
    ids = set()
    exclusions = {}
    for split in ("calibration", "search", "search_confirm256", "test5000"):
        manifest = data / (split + ".json")
        exclusions[split] = sha256(manifest)
        for row in json.loads(manifest.read_text()):
            ids.add(row["id"])
            excluded.add(lexical(row["prompt"]))
    categories = defaultdict(list)
    for name in sorted(meta):
        caption = lexical(meta[name]["prompt"])
        if caption and "mjhq:" + name not in ids and caption not in excluded:
            categories[meta[name]["category"]].append(name)
            excluded.add(caption)
    if len(categories) != 10:
        raise ValueError("Expected 10 MJHQ categories")
    panels = defaultdict(list)
    for category, names in sorted(categories.items()):
        names.sort(key=lambda name: hashlib.sha256(("mjhq-fid-round2-1/" + name).encode()).digest())
        if len(names) < 840:
            raise ValueError(f"Insufficient samples in {category}")
        for split, group in (("anchor1000", names[:100]), ("search400", names[100:140]),
                             ("verification2000", names[140:340]), ("final5000", names[340:840])):
            for name in group:
                panels[split].append({"id": "mjhq:" + name, "filename": name, "source": "MJHQ-30K",
                    "prompt": meta[name]["prompt"], "category": category, "seed": official_seed(name),
                    "split": split, "reference_image": str(data / "mjhq_images" / category / (name + ".jpg"))})
    report = {"metadata_sha256": sha256(meta_path), "excluded_manifest_sha256": exclusions,
              "sampling": "Category-stratified SHA256 order. Exclude ID and normalized ordered word duplicates.",
              "reference": "MJHQ-30K curated Midjourney images", "panels": {}}
    a.output.mkdir(parents=True, exist_ok=True)
    for split, rows in panels.items():
        # Interleave categories so small, contiguous batches have balanced representations.
        rows = [row for group in zip(*(filter_category(rows, c) for c in sorted(categories))) for row in group]
        path = a.output / (split + ".json")
        content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Panel changed at {path}")
        atomic_write_text(path, content)
        report["panels"][split] = {"n": len(rows), "sha256": sha256(path)}
    atomic_write_text(a.output / "protocol.json", json.dumps(report, indent=2) + "\n")
    if a.extract or a.extract_panels:
        with zipfile.ZipFile(data / "sources/mjhq/mjhq30k_imgs.zip") as z:
            for split in a.extract_panels or ("anchor1000", "search400"):
                for row in panels[split]:
                    path = Path(row["reference_image"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    payload = z.read(row["category"] + "/" + row["filename"] + ".jpg")
                    if path.exists():
                        if path.read_bytes() != payload:
                            raise ValueError(f"Reference bytes changed: {path}")
                    else:
                        tmp = path.with_suffix(".jpg.tmp")
                        tmp.write_bytes(payload)
                        tmp.replace(path)
    print(json.dumps(report, indent=2))


def filter_category(rows, category):
    return [row for row in rows if row["category"] == category]


if __name__ == "__main__":
    main()
