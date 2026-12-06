"""Read-only, CPU-only inventory for a later research round; does not select data.

Exclude whole recorded/reserved manifests, even when generation used only a
prefix. Never read image scores, extract images, encode text, or modify phase 0.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def lexical(text: str) -> str:
    return " ".join(re.findall(r"\w+", norm(text)))


def recorded_manifests():
    yield from sorted((ROOT / "artifacts/data").glob("*.json"))
    for folder, dirs, files in os.walk(ROOT / "results"):
        dirs[:] = sorted(d for d in dirs if d not in {"images", "embeddings", ".git"})
        if "manifest.json" in files:
            yield Path(folder) / "manifest.json"


def audit() -> dict:
    metadata = ROOT / "artifacts/data/sources/mjhq/meta_data.json"
    archive = ROOT / "artifacts/data/sources/mjhq/mjhq30k_imgs.zip"
    protocol = json.loads((ROOT / "artifacts/data/protocol.json").read_text())
    assert digest(metadata) == protocol["mjhq"]["files"][0]["sha256"]
    meta = json.loads(metadata.read_text())
    used_ids, used_prompts, used_lexical = set(), set(), set()
    sources = []
    generation_ids = set()
    reserved_confirm_ids = set()
    for path in recorded_manifests():
        data = json.loads(path.read_text())
        if not isinstance(data, list) or not data:
            continue
        if not all(isinstance(row, dict) and isinstance(row.get("prompt"), str)
                   and isinstance(row.get("id"), str) for row in data):
            continue
        ids = {row["id"] for row in data}
        used_ids.update(ids)
        used_prompts.update(norm(row["prompt"]) for row in data)
        used_lexical.update(lexical(row["prompt"]) for row in data)
        if path.is_relative_to(ROOT / "results"):
            generation_ids.update(ids)
        if path.name == "search_confirm256.json":
            reserved_confirm_ids.update(ids)
        sources.append({"path": str(path.relative_to(ROOT)), "rows": len(data),
                        "sha256": digest(path)})

    # Central-directory checks only; no multi-GB archive content hash or extraction.
    with zipfile.ZipFile(archive) as stream:
        entries = {"/".join(item.filename.split("/")[-2:]): item
                   for item in stream.infolist() if not item.is_dir()}
    exact_remaining = []
    lexical_remaining = []
    missing_members = []
    categories = Counter()
    seen_norm, seen_lexical = set(used_prompts), set(used_lexical)
    for key in sorted(meta):
        row = meta[key]
        if "mjhq:" + key in used_ids:
            continue
        caption = norm(row["prompt"])
        if caption in seen_norm:
            continue
        seen_norm.add(caption)
        exact_remaining.append(key)
        token_caption = lexical(row["prompt"])
        if not token_caption or token_caption in seen_lexical:
            continue
        seen_lexical.add(token_caption)
        member = f"{row['category']}/{key}.jpg"
        if member not in entries or entries[member].file_size == 0:
            missing_members.append(member)
            continue
        lexical_remaining.append(key)
        categories[row["category"]] += 1

    return {
        "checked_at": datetime.now().astimezone().isoformat(),
        "purpose": "Availability audit only, before phase 0 completes; no next-round split selected",
        "source": {"metadata": str(metadata.relative_to(ROOT)),
                   "metadata_sha256": digest(metadata), "total_rows": len(meta),
                   "repository": protocol["mjhq"]["repo"],
                   "revision": protocol["mjhq"]["revision"],
                   "archive": str(archive.relative_to(ROOT)),
                   "archive_check": "Member names and uncompressed sizes from central directory only"},
        "exclusions": {"policy": "Entire locally recorded or reserved prompt manifests, not only executed prefixes",
                       "sources": sources, "unique_ids": len(used_ids),
                       "unique_normalized_prompts": len(used_prompts),
                       "unique_lexical_prompts": len(used_lexical),
                       "reserved_confirm256_ids": len(reserved_confirm_ids),
                       "reserved_confirm256_overlap_recorded_result_manifests":
                           len(reserved_confirm_ids & generation_ids)},
        "remaining": {"unique_normalized_prompts": len(exact_remaining),
                      "unique_lexical_prompts_with_archive_member": len(lexical_remaining),
                      "categories": dict(sorted(categories.items())),
                      "missing_or_empty_archive_members": missing_members,
                      "sorted_ids_sha256": hashlib.sha256(
                          ("\n".join(lexical_remaining) + "\n").encode()).hexdigest()},
        "normalization": {"exact": "Unicode NFKC + casefold + whitespace collapse",
                          "lexical": "exact normalization, then ordered Unicode word tokens"},
        "limitations": [
            "No semantic/near-duplicate independence proof; lexical equality is only an additional filter",
            "Recorded manifests are an exclusion inventory, not proof every row was generated or scored",
            "Archive central-directory presence is not a decoded-image integrity check",
            "No data split, seed allocation, reference image extraction, encoding, generation or scoring performed",
            "Same source MJHQ new prompts would test prompt generalization, not a second dataset",
            "No assertion about overlap with model pretraining or unrecorded external experiments"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/next_round_data_readiness.json")
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "source_rows": result["source"]["total_rows"],
                      "excluded_unique_ids": result["exclusions"]["unique_ids"],
                      "remaining": result["remaining"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
