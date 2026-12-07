"""Recompute published deployment points from ordered Inception features and raw timings."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "results/reports/direct_fid/development_sources.csv"


@lru_cache(maxsize=None)
def checked_path(name, expected):
    path = ROOT / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"File checksum differs at {name}")
    return path


def lookup(obj, key):
    for name in key.split("/"):
        obj = obj[name]
    return obj


def features(path, ids):
    with np.load(path, allow_pickle=False) as archive:
        x = archive["features"]
        metadata = json.loads(archive["provenance"].item())
        if (archive["ids"].tolist() != ids or x.shape != (len(ids), 2048)
                or x.dtype != np.float32 or not np.isfinite(x).all()
                or metadata["mode"] != "clean" or metadata["device"] != "cuda"
                or metadata["batch_size"] != 8 or metadata["tf32"] is not False
                or len(metadata["image_hashes"]) != len(ids)):
            raise ValueError(f"Feature population or extraction settings differ at {path}")
        # Older FLUX receipts put the Inception checkpoint hash in extractor_sha256.
        # Newer receipts store the scorer source and checkpoint hashes separately.
        extractor = metadata["extractor_sha256"]
        return x, (extractor, metadata.get("weights", extractor))


def gaussian_fid(x, y):
    """Exact empirical FID using centered row factors of the sample covariances."""
    def factor(bank):
        if len(bank) < 2:
            raise ValueError("An empirical covariance requires at least two images")
        bank = np.asarray(bank, dtype=np.float64)
        mean = bank.mean(0)
        centered = (bank - mean) / math.sqrt(len(bank) - 1)
        if centered.shape[0] > centered.shape[1]:
            centered = np.linalg.qr(centered, mode="r")
        return mean, centered

    mx, a = factor(x)
    my, b = factor(y)
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(np.sum((mx - my)**2) + np.vdot(a, a) + np.vdot(b, b) - 2 * cross)


def verify(row):
    ids = [r["id"] for r in json.loads(checked_path(row["manifest"], row["manifest_sha256"]).read_text())]
    if len(ids) != int(row["count"]) or len(set(ids)) != len(ids):
        raise ValueError("Manifest count or unique image IDs differ")
    x, extractor = features(checked_path(row["generated"], row["generated_sha256"]), ids)
    y, ref_extractor = features(checked_path(row["reference"], row["reference_sha256"]), ids)
    if extractor != ref_extractor:
        raise ValueError("Generated and reference features use different Inception code or weights")
    fid = gaussian_fid(x, y)
    score = json.loads(checked_path(row["score_source"], row["score_sha256"]).read_text())
    if (not math.isclose(fid, lookup(score, row["fid_key"]), rel_tol=0, abs_tol=1e-7)
            or not math.isclose(fid, float(row["fid"]), rel_tol=0, abs_tol=1e-7)):
        raise ValueError(f"Recomputed FID {fid} differs from the score receipt or table")

    timing = json.loads(checked_path(row["timing_source"], row["timing_sha256"]).read_text())
    seconds = [s["seconds"] for s in lookup(timing, row["samples_key"])]
    if len(seconds) != int(row["calls"]) or not all(math.isfinite(s) and s > 0 for s in seconds):
        raise ValueError("Invalid timed calls")
    clock = median(seconds), min(seconds), max(seconds)
    if clock != tuple(float(row[k]) for k in ("seconds", "min_seconds", "max_seconds")):
        raise ValueError("Raw timing samples differ from the published latency")
    return fid, clock[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT)
    args = parser.parse_args()
    seen = set()
    with args.index.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], row["protocol"], row["method"])
            if key in seen:
                raise ValueError(f"Duplicate deployment {key}")
            seen.add(key)
            fid, latency = verify(row)
            print(f"{key[0]:8s} {key[2]:20s} FID{row['count']} {fid:10.5f}  {latency:8.5f} s/image")
    if not seen:
        raise ValueError("Empty deployment table")


if __name__ == "__main__":
    main()
