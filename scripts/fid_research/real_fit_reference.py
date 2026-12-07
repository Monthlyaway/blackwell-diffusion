"""Build an independent 2,500-image MJHQ clean Inception bank for FID training."""
from collections import Counter, defaultdict
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, load_manifest
from full_fid_sensitivity import METRICS, extract_source
from prepare_data import official_seed
from search_fid_features import ROOT, digest


DATA = ROOT / "artifacts/data"
PANELS = ROOT / "results/fid_protocol"
OUT = PANELS / "real_fit2500"
CACHE = ROOT / "artifacts/fid_features/real_fit2500/real.npz"
HISTORICAL = ("calibration", "search", "search_confirm256", "test5000")
REGISTERED = ("anchor1000", "search400", "verification2000", "final5000")
PER_CATEGORY = 250
SEED = "mjhq-real-fit2500-v1/"
HISTORICAL_SCORER = ROOT / "results/reports/historical5000_fid_sensitivity/summary.json"


def read(path):
    return json.loads(path.read_text())


def write_fixed(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"Changed identity of existing reference bank at {path}")
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def select(meta, excluded_rows, archive):
    forbidden_ids = {r["id"] for r in excluded_rows}
    forbidden_texts = {lexical(r["prompt"]) for r in excluded_rows}
    # Equal byte strings have equal CRC-32 and length. Conservatively exclude
    # every such match without decoding any evaluation images or features.
    def fingerprint(spec):
        return (spec.CRC, spec.file_size)

    forbidden_images = set()
    for row in excluded_rows:
        if row["id"].startswith("mjhq:"):
            member = f"{row['category']}/{row['filename']}.jpg"
            forbidden_images.add(fingerprint(archive.getinfo(member)))
    groups = defaultdict(list)
    unique_texts, unique_images = set(), set()
    for name in sorted(meta, key=lambda s: hashlib.sha256((SEED + s).encode()).digest()):
        category, prompt = meta[name]["category"], meta[name]["prompt"]
        if len(groups[category]) == PER_CATEGORY:
            continue
        row_id, text = "mjhq:" + name, lexical(prompt)
        if not text or row_id in forbidden_ids or text in forbidden_texts or text in unique_texts:
            continue
        image = fingerprint(archive.getinfo(f"{category}/{name}.jpg"))
        if image in forbidden_images or image in unique_images:
            continue
        groups[category].append(dict(id=row_id, filename=name, source="MJHQ-30K", prompt=prompt,
                                     category=category, seed=official_seed(name), split=OUT.name,
                                     reference_image=str(DATA / "mjhq_images" / category / (name + ".jpg"))))
        unique_texts.add(text)
        unique_images.add(image)
    if len(groups) != 10 or any(len(g) != PER_CATEGORY for g in groups.values()):
        raise ValueError("Insufficient unique images to balance all ten categories")
    return [row for batch in zip(*(groups[k] for k in sorted(groups)), strict=True) for row in batch]


def build():
    data = read(DATA / "protocol.json")["mjhq"]
    source = read(DATA / "image_assets.json")
    registry = read(PANELS / "protocol.json")
    meta = DATA / "sources/mjhq/meta_data.json"
    archive = DATA / "sources/mjhq/mjhq30k_imgs.zip"
    if (data["repo"] != source["repo"] or data["revision"] != source["revision"]
            or digest(meta) != registry["metadata_sha256"] or digest(meta) != data["files"][0]["sha256"]
            or digest(archive) != source["files"][0]["sha256"]):
        raise ValueError("Pinned MJHQ metadata or archive differs")
    forbidden = []
    exclusions = {}
    for name in (*HISTORICAL, *REGISTERED):
        historical = name in HISTORICAL
        path = (DATA if historical else PANELS) / (name + ".json")
        expected = registry["excluded_manifest_sha256"][name] if historical else registry["panels"][name]["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Changed excluded manifest {name}")
        group = load_manifest(path)
        forbidden.extend(group)
        exclusions[name] = dict(rows=len(group), manifest_sha256=expected)

    paths, hashes = [], []
    with ZipFile(archive) as bundle:
        rows = select(read(meta), forbidden, bundle)
        for row in rows:
            payload = bundle.read(f"{row['category']}/{row['filename']}.jpg")
            path = Path(row["reference_image"])
            if path.exists():
                if path.read_bytes() != payload:
                    raise ValueError(f"Extracted image differs from the archive: {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                    temp = Path(handle.name)
                    try:
                        handle.write(payload)
                        handle.close()
                        temp.replace(path)
                    finally:
                        temp.unlink(missing_ok=True)
            paths.append(path)
            hashes.append(hashlib.sha256(payload).hexdigest())
    ids = {r["id"] for r in rows}
    texts = {lexical(r["prompt"]) for r in rows}
    if (len(ids) != 2500 or len(texts) != 2500 or len(set(hashes)) != 2500
            or any(r["id"] in ids or lexical(r["prompt"]) in texts for r in forbidden)):
        raise ValueError("Training reference overlap or duplicate")
    manifest = OUT / "manifest.json"
    write_fixed(manifest, rows)
    scorer = dict(read(HISTORICAL_SCORER)["feature_provenance"], manifest_sha256=digest(manifest))
    if (scorer["device"] != "cpu" or scorer["threads"] != 3 or scorer["batch_size"] != 8
            or digest(ROOT / "src/blackwell_quant/evaluation.py") != scorer["evaluation_source_sha256"]
            or digest(DEFAULT_ASSETS / METRICS) != scorer["weights_sha256"]
            or any(version(pkg) != v for pkg, v in scorer["packages"].items())):
        raise ValueError("Historical CPU Clean-FID extraction policy differs")
    ordered_hash = hashlib.sha256("\n".join(hashes).encode()).hexdigest()
    plan = OUT / "protocol.json"
    write_fixed(plan, dict(source=source["repo"], revision=source["revision"],
        archive_sha256=source["files"][0]["sha256"], metadata_sha256=registry["metadata_sha256"],
        manifest_sha256=digest(manifest), excluded=exclusions, selection_seed=SEED,
        category_counts=dict(sorted(Counter(r["category"] for r in rows).items())),
        ordered_image_hashes_sha256=ordered_hash, scoring=scorer, extractor_sha256=digest(Path(__file__)),
        sampling="SHA256 order within each category, keep the first 250 valid rows. Exclude ID, canonical "
                 "prompt, and archive CRC/size matches within the bank and against the eight named splits.",
        usage="Fixed real reference features for optimization. No generated sample or evaluation score used."))
    receipt = OUT / "real_fit2500.json"
    origin = dict(label="real_fit2500", protocol_sha256=digest(plan), archive_sha256=source["files"][0]["sha256"])
    if receipt.exists():
        evidence = read(receipt)
        if (evidence["source"] != origin or evidence["sha256"] != digest(CACHE)
                or evidence["count"] != len(rows) or evidence["image_hashes_sha256"] != ordered_hash):
            raise ValueError("Completed reference bank differs")
        return
    torch.set_num_threads(scorer["threads"])
    torch.set_num_interop_threads(1)
    evaluator = ImageEvaluator(device="cpu", batch_size=scorer["batch_size"])
    features, _ = extract_source(evaluator, scorer, rows, paths, hashes, origin, OUT, CACHE)
    if features.shape != (2500, 2048) or features.dtype != np.float32:
        raise ValueError("Unexpected Inception output representation")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
        print(f"Verified {CACHE} using {OUT / 'real_fit2500.json'}", flush=True)
