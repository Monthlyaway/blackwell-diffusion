"""Crash-recoverable single-image output bookkeeping; no inference code."""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image


def atomic_save_png(image, destination: Path) -> None:
    """A failed save/publish never exposes a partial final PNG."""
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        # Lossless level1 reduces CPU encoding time; measured inference excludes
        # PNG writing. Existing valid images are preserved unchanged on resume.
        image.save(temporary, format="PNG", compress_level=1)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write(destination: Path, payload: bytes) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class SingleImageTimings:
    """Preserve existing JSONL bytes; append new rows, atomically replace repairs.

    The normal 5000-image path is linear in metadata size. Only regenerating a
    previously recorded image requires rewriting the keyed timing registry.
    A truncated final append is recoverable; malformed complete/middle records
    are errors. A valid run that is only skipped never rewrites its timing file.
    """

    def __init__(self, path: Path):
        self.path = path
        data = path.read_bytes() if path.exists() else b""
        self.lines = data.splitlines(keepends=True)
        self.records: dict[str, dict] = {}
        self.positions: dict[str, int] = {}
        for index, line in enumerate(self.lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if index == len(self.lines) - 1 and not line.endswith((b"\n", b"\r")):
                    # The old append writer can leave exactly this interrupted
                    # tail. Keep all complete preceding bytes unchanged.
                    self.lines.pop()
                    _atomic_write(path, b"".join(self.lines))
                    break
                raise ValueError(f"Malformed complete timing record {path}:{index + 1}") from error
            if (not isinstance(record, dict) or not isinstance(record.get("filename"), str)
                    or not isinstance(record.get("seed"), int)):
                raise ValueError(f"Invalid timing record {path}:{index + 1}")
            filename = record["filename"]
            if filename in self.records:
                raise ValueError(f"Duplicate timing record for {filename}: {path}")
            self.records[filename] = record
            self.positions[filename] = index

    def complete(self, row: dict, destination: Path) -> bool:
        record = self.records.get(row["filename"])
        if (record is None or record.get("seed") != row["seed"]
                or record.get("includes_capture_hooks") is not False):
            return False
        seconds = record.get("seconds")
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            return False
        try:
            with Image.open(destination) as image:
                if image.format != "PNG":
                    return False
                image.verify()
            with Image.open(destination) as image:
                image.load()
        except (OSError, ValueError, SyntaxError):
            return False
        return True

    def record(self, entry: dict) -> None:
        filename = entry["filename"]
        line = (json.dumps(entry) + "\n").encode()
        if filename in self.positions:
            position = self.positions[filename]
            revised = self.lines.copy()
            revised[position] = line
            _atomic_write(self.path, b"".join(revised))
            self.lines = revised
        else:
            # A complete legacy final line may lack its line terminator. Add
            # one only when another record is actually being appended.
            separator = b"\n" if self.lines and not self.lines[-1].endswith((b"\n", b"\r")) else b""
            with self.path.open("ab") as stream:
                stream.write(separator + line)
            if separator:
                self.lines[-1] += separator
            self.positions[filename] = len(self.lines)
            self.lines.append(line)
        self.records[filename] = entry
