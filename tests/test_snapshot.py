"""Stage and restoration checks for trusted synthetic packages."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import reproduce
import run_analysis as run
import verify_workflow as verify


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        config = demo.generate(self.root)
        run.set_workspace(config)
        self.card = run.load_card(config)
        self.out = self.root / "res"
        self.out.mkdir()

    def test_develop_boundary(self):
        run.run_scan(self.card, self.out, "develop")
        digest = (self.out / "freeze.sha256").read_text()
        with self.assertRaisesRegex(ValueError, "Validation-only"):
            run.evaluate(self.out, digest, self.out)
        self.assertFalse((self.out / "study.ipynb").exists())
        self.assertFalse((self.out / "access.jsonl").exists())

    def test_absolute_and_relative(self):
        paths = [sample["files"] for sample in self.card["samples"]]
        self.card["samples"][0]["files"] = str(self.root / paths[0])
        reproduce.snapshot(run, self.card, self.out, "develop")
        inputs = json.loads((self.out / "inputs.json").read_text())
        self.assertEqual(set(inputs), {(self.root / paths[0]).as_posix(), paths[1]})

    def test_environment_reference(self):
        env = run.record_environment(self.out, self.card, self.root)
        self.assertNotIn("expected_environment", env)
        self.assertNotIn("probe.py", env["parallelism"]["note"])
        ref = self.root / "prior.json"
        ref.write_bytes((self.out / "environment.json").read_bytes())
        self.card["reproducibility"]["expected_environment"] = ref.name
        saved = run.record_environment(self.out, self.card, self.root)["expected_environment"]
        self.assertTrue(reproduce.file_matches(ref, saved["sha256"]))
        ref.write_bytes(b"{}")
        self.assertFalse(reproduce.file_matches(ref, saved["sha256"]))
        with self.assertRaisesRegex(ValueError, "Environment differs"):
            run.record_environment(self.out, self.card, self.root)

    def test_empty_discovery_rejected(self):
        failures = []
        with patch.object(unittest.TestLoader, "discover", return_value=unittest.TestSuite()):
            verify.check_test_inventory(failures)
        self.assertTrue(failures)
