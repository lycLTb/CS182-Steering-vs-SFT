"""Verify shared splits; never resample or silently rewrite team data."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import ROOT, data_manifest, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifest.json")
    args = parser.parse_args()
    manifest = data_manifest()
    save_json(args.output, manifest)
    for split, info in manifest["files"].items():
        print(f"{split}: {info['n']} rows, sha256={info['sha256']}")
    for overlap in manifest["train_overlaps"]:
        print(f"Deferred overlap: {overlap['splits']} share {overlap['n']} prompt(s); shared data retained per user decision.")


if __name__ == "__main__":
    main()
