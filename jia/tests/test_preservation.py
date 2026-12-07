"""Protect old results and detect changes to their verified backups."""
import json
from pathlib import Path
import tempfile
import unittest

from jia.core.protocol import REPO, sha256
from jia.core.preservation import require_output_namespace, verify_previous_results


class PreservationTests(unittest.TestCase):
    def test_legacy_output_paths_are_rejected(self):
        for old in (REPO.parent / "benchmarks/steering_v2", REPO / "Jia_V1/learned_steering/figures"):
            for namespace in ("runs", "outputs"):
                with self.assertRaises(ValueError):
                    require_output_namespace(old, namespace)
        self.assertEqual(require_output_namespace(REPO / "jia/runs/new", "runs"), REPO / "jia/runs/new")
        with self.assertRaises(ValueError):
            require_output_namespace(REPO / "jia/runs/../../Jia_V1", "runs")

    def test_original_and_archive_checksums_are_both_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, backup = folder / "original.json", folder / "snapshot.json"
            source.write_text('{"result": 42}\n')
            backup.write_bytes(source.read_bytes())
            manifest = folder / "MANIFEST.json"
            manifest.write_text(json.dumps({"files": [{"source": str(source), "archive_path": backup.name,
                "sha256": sha256(source), "protected_result": True}]}))
            reference = {"manifest": str(manifest), "manifest_sha256": sha256(manifest)}
            self.assertEqual(verify_previous_results(reference)["protected_files_verified"], 1)
            source.write_text('{"result": 0}\n')
            with self.assertRaises(RuntimeError):
                verify_previous_results(reference)
            source.write_bytes(backup.read_bytes())
            backup.write_text("changed backup")
            with self.assertRaises(RuntimeError):
                verify_previous_results(reference)


if __name__ == "__main__":
    unittest.main()
