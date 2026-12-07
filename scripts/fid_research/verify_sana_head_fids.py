"""Recompute ordinary SANA output-head FIDs directly from the published feature banks."""
import argparse
import json
import math
from pathlib import Path

from verify_deployment_table import ROOT, checked_path, features, gaussian_fid


def verify(session):
    session = session.resolve()
    study = session.parent
    receipt = json.loads((session / "completion.json").read_bytes())
    folder = ROOT / receipt["folder"] if "folder" in receipt else session
    if not folder.resolve().is_relative_to(session):
        raise ValueError("Session feature directory lies outside the experiment")
    execution = json.loads(checked_path(folder / "execution.json", receipt["run"]).read_bytes())
    protocol_hash = execution.get("protocol_sha256") or execution["protocol"]
    protocol = json.loads(checked_path(study / "protocol.json", protocol_hash).read_bytes())
    panels = protocol["panels"] if "panels" in protocol else protocol["panel_audit"]["panels"]
    panel = panels["confirm" if session.name == "confirm" else "search"]
    if execution["cohort"] != panel or execution["stage"] != session.name:
        raise ValueError("Session and registered prompt panel differ")
    manifest = json.loads(checked_path(panel["manifest"], panel["manifest_sha256"]).read_bytes())
    ids = [row["id"] for row in manifest]
    measured = receipt["ordinary"]
    arms = execution["arms"]
    if (len(ids) != len(set(ids)) or len(ids) != panel["n"] or measured["n"] != len(ids)
            or measured["run"] != receipt["run"] or set(measured["scores"]) != set(arms)
            or set(measured["feature_sha256"]) != {*arms, "reference"}):
        raise ValueError("Prompt count, arms or measurement receipt differs")
    banks = {}
    scorer = protocol["scorer"]
    for name, digest in measured["feature_sha256"].items():
        path = checked_path(folder / "features" / (name + ".npz"), digest)
        banks[name], identity = features(path, ids)
        if identity != (scorer["extractor_sha256"], scorer["weights"]):
            raise ValueError(f"Unexpected feature extractor for {name}")
    for arm in arms:
        fid = gaussian_fid(banks[arm], banks["reference"])
        if not math.isclose(fid, measured["scores"][arm]["fid"], rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Recomputed FID differs for {arm}")
        print(f"{study.name}/{session.name} {arm:8s} FID{len(ids)} {fid:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    for session in parser.parse_args().sessions:
        verify(session)
