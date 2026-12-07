"""Output namespaces and checksum verification for preserved legacy results."""
import json
from pathlib import Path

from jia.core.protocol import ROOT, sha256

REFERENCE = ROOT / "runs/legacy_results_snapshot.json"


def require_output_namespace(path, namespace):
    target, base = Path(path).resolve(), (ROOT / namespace).resolve()
    if target == base or not target.is_relative_to(base):
        raise ValueError(f"Output must be a new path under {base}; legacy result directories are protected")
    return target


def verify_previous_results(reference):
    manifest_path = Path(reference["manifest"])
    if sha256(manifest_path) != reference["manifest_sha256"]:
        raise RuntimeError("Legacy-results snapshot manifest changed")
    manifest = json.loads(manifest_path.read_text())
    checked = 0
    for record in manifest["files"]:
        if not record["protected_result"]:
            continue
        source, backup = Path(record["source"]), manifest_path.parent / record["archive_path"]
        if sha256(source) != record["sha256"]:
            raise RuntimeError(f"A preserved legacy result changed: {source}")
        if sha256(backup) != record["sha256"]:
            raise RuntimeError(f"A legacy-results backup changed: {backup}")
        checked += 1
    return {"manifest": str(manifest_path), "protected_files_verified": checked}
