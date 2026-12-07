"""Prospectively reserve and independently replay a fresh MJHQ400 for PixArt lattice FID."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from audit_next_round_data import lexical
from pixart_last_step_paired2000 import groups, objhash
from prepare_data import official_seed
from search_fid_features import ROOT, digest

OUT = ROOT / "results/pixart/rank32_lattice_direct_fid_v1"
DATA = ROOT / "artifacts/data/sources/mjhq"
SALT = "pixart-rank32-lattice-direct-fid-confirm-v1/"
SCAN = ("artifacts/data", "artifacts/calibration", "artifacts/eval_smoke", "artifacts/probes", "results")
SKIP_DIRS = {"images", "features", "embeddings", "observations", "rows", "sessions", "weights",
             "sources", "mjhq_images", "references", ".git", "__pycache__"}
INPUT_NAME = re.compile(r"(?:[\w.-]*manifest|(?:new_)?(?:search|confirm|fit|line|fresh|test|anchor|verification|validation)\d+"
                        r"|calibration(?:_diagnostic)?|\w+_encode_exploration)\.json")
EXTRA = {"results/pixart/trajectory_gain_fid_v1/" + name + ".json" for name in ("fit", "search", "confirm")}
REQUIRED = EXTRA | {
    "results/pixart/time_contrast_fid_v1/fresh400.json",
    "results/pixart/masked_kv_fid_v1/search200.json", "results/pixart/masked_kv_fid_v1/confirm800.json",
    "results/sana/public_cfg_image_fid_v1/confirm400.json", "results/flux_dev/pooled_fid_v1/new_fit128.json",
    "results/sana/depth_fid_v1/confirm400.json", "results/sana/masked_kv_fid_transfer_v1/confirm400.json",
}
HISTORICAL = ("calibration", "search", "search_confirm256", "test5000")
REGISTERED = ("anchor1000", "search400", "verification2000", "final5000")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def install(path, content, verify_only=False):
    """Publish an intact file once. A completed freeze always uses verify-only."""
    staged = path.with_name("." + path.name + ".partial")
    if path.exists() or verify_only:
        check(path.is_file() and path.read_bytes() == content, f"Frozen file missing or changed: {path}")
        if not verify_only:
            staged.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with staged.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def input_paths(root, out, pinned):
    paths = set(pinned)
    reference_dirs = {root / "artifacts/data/mjhq_images"}
    for base in SCAN:
        for folder, dirs, files in os.walk(root / base):
            parent = Path(folder)
            if "references" in dirs:
                reference_dirs.add(parent / "references")
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and parent / d != out)
            for name in files:
                path = parent / name
                if INPUT_NAME.fullmatch(name) or str(path.relative_to(root)) in EXTRA:
                    paths.add(path)
    return paths, reference_dirs


@dataclass
class Exclusions:
    ids: set = field(default_factory=set)
    filenames: set = field(default_factory=set)
    prompts: set = field(default_factory=set)
    seeds: set = field(default_factory=set)

    def add(self, rows):
        for row in rows:
            self.ids.add(row["id"])
            self.prompts.add(lexical(row["prompt"]))
            if "filename" in row:
                self.filenames.add(Path(row["filename"]).stem)
            if row["id"].startswith("mjhq:"):
                self.filenames.add(row["id"][5:])
            if row.get("seed") is not None:
                self.seeds.add(int(row["seed"]))


def inventory(root, out, meta, pinned, frozen=None):
    if frozen is None:
        paths, directories = input_paths(root, out, pinned)
        names = sorted(meta)
        materialized, source_counts = set(), {}
        for directory in sorted(d for d in directories if d.is_dir()):
            present = [p.stem for p in directory.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")]
            check(all(n in meta for n in present), f"Unidentified source JPEG under {directory}")
            source_counts[str(directory.relative_to(root))] = len(present)
            materialized.update(present)
        bitmap = np.packbits([n in materialized for n in names]).tobytes().hex()
        namespaces = sorted(p.name for p in (root / "results").iterdir() if p.is_dir())
        snapshot = dict(scan_roots=list(SCAN), research_namespaces=namespaces,
                        mar_results_directory_present=(root / "results/mar").is_dir(),
                        prior_materialized_count=len(materialized), reference_source_counts=source_counts,
                        sorted_metadata_names_bitmap=bitmap, input_manifests={})
    else:
        snapshot = frozen
        paths = {root / rel for rel in frozen["input_manifests"]}
        names = sorted(meta)
        flags = np.unpackbits(np.frombuffer(bytes.fromhex(frozen["sorted_metadata_names_bitmap"]), dtype=np.uint8))
        check(len(flags) == 8 * ((len(names) + 7) // 8) and not flags[len(names):].any()
              and int(flags.sum()) == frozen["prior_materialized_count"], "Invalid inventory bitmap")
        materialized = {n for n, flag in zip(names, flags[:len(names)], strict=True) if flag}

    excluded = Exclusions()
    for path in sorted(paths):
        with path.open("rb") as stream:
            first = stream.read(80).lstrip()[:1]
        if first != b"[":
            check(frozen is None and path not in pinned, f"Expected input rows in {path}")
            continue
        raw = path.read_bytes()
        rows = json.loads(raw)
        if not rows or not all(isinstance(r, dict) and isinstance(r.get("id"), str)
                               and isinstance(r.get("prompt"), str) for r in rows):
            check(frozen is None and path not in pinned, f"Missing immutable input rows in {path}")
            continue
        rel = str(path.relative_to(root))
        description = {"sha256": sha256(raw).hexdigest(), "rows": len(rows)}
        if frozen is None:
            snapshot["input_manifests"][rel] = description
        else:
            check(frozen["input_manifests"][rel] == description, f"Changed exclusion manifest {rel}")
        excluded.add(rows)
    for path, signature in pinned.items():
        rel = str(path.relative_to(root))
        check(snapshot["input_manifests"].get(rel, {}).get("sha256") == signature, f"Changed pinned source {rel}")
    return excluded, materialized, snapshot


def reserve(meta, archive, excluded, materialized, per_category, out):
    names = excluded.filenames | set(materialized)
    ids, texts, seeds = set(excluded.ids), set(excluded.prompts), set(excluded.seeds)
    def entry(name):
        return archive.getinfo(f"{meta[name]['category']}/{name}.jpg")

    def fingerprint(name):
        info = entry(name)
        return info.CRC, info.file_size

    known = names.intersection(meta)
    check(all(ident[5:] in meta for ident in ids if ident.startswith("mjhq:")), "Unknown historical MJHQ identity")
    texts.update(lexical(meta[n]["prompt"]) for n in known)
    seeds.update(official_seed(n) for n in known)
    crcs = {fingerprint(n) for n in known}
    proof = dict(prior_ids=len(ids), prior_filenames=len(names), prior_source_filenames=len(known),
                 prior_normalized_prompts=len(texts), prior_seeds=len(seeds), prior_content_signatures=len(crcs))
    chosen = defaultdict(list)
    for name in sorted(meta, key=lambda n: sha256((SALT + n).encode()).digest()):
        item = meta[name]
        category = item["category"]
        if len(chosen[category]) == per_category:
            continue
        ident, prompt, seed = "mjhq:" + name, lexical(item["prompt"]), official_seed(name)
        if name in names or ident in ids or not prompt or prompt in texts or seed in seeds:
            continue
        signature = fingerprint(name)
        if signature in crcs:
            continue
        crcs.add(signature)
        seeds.add(seed)
        texts.add(prompt)
        names.add(name)
        ids.add(ident)
        path = out / "references" / category / (name + ".jpg")
        chosen[category].append(dict(id=ident, filename=name, prompt=item["prompt"], source="MJHQ-30K",
                                     category=category, seed=seed, split="pixart_rank32_lattice_confirm400",
                                     reference_image=str(path)))
    check(len(chosen) == 10 and all(len(v) == per_category for v in chosen.values()), "Insufficient fresh MJHQ rows")
    return [r for batch in zip(*(chosen[k] for k in sorted(chosen)), strict=True) for r in batch], proof


def ensure_prospective(out):
    allowed = {"confirm400.json", "panel_audit.json"}
    for path in out.rglob("*"):
        if path.relative_to(out).parts[0] == "references":
            continue
        if path.is_file() and path.name not in allowed:
            check(path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".npy", ".npz", ".webp"} and
                  not re.search(r"(?:^|_)(?:fid\d*|scores?|winner|selection|confirmation|completion|features?|observations?|hybrid_search|latency)(?:_|$)", path.stem)
                  and not {"images", "features", "scores", "observations"}.intersection(path.relative_to(out).parts[:-1]),
                  f"Cannot prospectively freeze after study output {path}")


def freeze_panel(root, out, meta, archive_path, metadata_sha, archive_sha, pinned, required, per_category):
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        audit_path = out / "panel_audit.json"
        audit = read(audit_path) if audit_path.exists() else None
        if audit is None:
            ensure_prospective(out)
        else:
            check(audit["metadata_sha256"] == metadata_sha and audit["archive_sha256"] == archive_sha,
                  "Different frozen source metadata or archive")
        pending = out / ".panel_pending.json"
        saved = read(pending) if pending.exists() else None
        frozen = audit if audit is not None else saved
        if frozen is not None:
            check(frozen["metadata_sha256"] == metadata_sha and frozen["archive_sha256"] == archive_sha,
                  "Different source during panel replay")
        excluded, materialized, snapshot = inventory(root, out, meta, pinned, None if frozen is None else frozen["inventory"])
        check(required <= set(snapshot["input_manifests"]), "Missing mandatory previous input manifests: "
              + str(sorted(required - set(snapshot["input_manifests"]))))
        if audit is None:
            install(pending, json_bytes(dict(inventory=snapshot, archive_sha256=archive_sha, metadata_sha256=metadata_sha)))
        with ZipFile(archive_path) as archive:
            rows, proof = reserve(meta, archive, excluded, materialized, per_category, out)
            hashes = []
            for row in rows:
                path = Path(row["reference_image"])
                raw = archive.read(f"{row['category']}/{row['filename']}.jpg")
                hashes.append(sha256(raw).hexdigest())
                install(path, raw, verify_only=audit is not None)
        check(len(set(hashes)) == len(rows), "Repeated JPEG bytes")
        check({Path(r["reference_image"]) for r in rows} == {p for p in (out / "references").rglob("*") if p.is_file()},
              "Unexpected reference files")
        labels = groups(rows).tolist()
        omissions = [dict(Counter(r["category"] for r, label in zip(rows, labels, strict=True) if label == j))
                     for j in range(10)]
        check(all(len(g) == 10 and set(g.values()) == {per_category // 10} for g in omissions),
              "Invalid category-stratified delete groups")
        manifest = out / "confirm400.json"
        content = json_bytes(rows)
        info = dict(manifest=str(manifest.relative_to(root)), n=len(rows), manifest_sha256=sha256(content).hexdigest(),
                    ordered_rows_sha256=objhash(rows), references_sha256=objhash(hashes), reference_jpeg_count=len(hashes),
                    groups_sha256=objhash(labels), categories=dict(Counter(r["category"] for r in rows)))
        record = dict(**info, inventory=snapshot, exclusions=proof, omission_categories=omissions, selection_salt=SALT,
                      metadata_sha256=metadata_sha, archive_sha256=archive_sha,
                      novelty_scope="Known input manifests and materialized original MJHQ JPEGs in the listed local "
                                    "namespaces at freeze time. Exclude IDs, filenames, normalized prompts, official or "
                                    "recorded seeds, and archive (CRC32, byte length). Ordered selected JPEGs use SHA-256.")
        if audit is None:
            ensure_prospective(out)
        install(manifest, content, verify_only=audit is not None)
        install(audit_path, json_bytes(record), verify_only=audit is not None)
        pending.unlink(missing_ok=True)
        return rows, dict(**info, audit_sha256=digest(audit_path))
    finally:
        os.close(fd)


def prepare():
    bank = ROOT / "results/fid_protocol/real_fit2500"
    cert = read(bank / "protocol.json")
    paths = {ROOT / "artifacts/data" / (k + ".json"): cert["excluded"][k]["manifest_sha256"] for k in HISTORICAL}
    paths.update({bank.parent / (k + ".json"): cert["excluded"][k]["manifest_sha256"] for k in REGISTERED})
    paths[bank / "manifest.json"] = cert["manifest_sha256"]
    unified = read(bank.parent / "unified_native_final5000/protocol.json")["files"]["final_manifest"]
    check(paths[ROOT / unified["path"]] == unified["sha256"], "Changed registered unified final5000")
    archive, meta = DATA / "mjhq30k_imgs.zip", DATA / "meta_data.json"
    archive_sha, metadata_sha = digest(archive), digest(meta)
    check(archive_sha == cert["archive_sha256"] and metadata_sha == cert["metadata_sha256"], "Changed MJHQ archive or metadata")
    return freeze_panel(ROOT, OUT, read(meta), archive, metadata_sha, archive_sha, paths, REQUIRED, 40)


if __name__ == "__main__":
    _, panel = prepare()
    print(json.dumps(panel, indent=2))
