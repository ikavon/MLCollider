"""Environment diagnostics must work without importing analysis code."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import check_environment as check
import reproduce


class EnvironmentTests(unittest.TestCase):
    def test_empty_interpreter(self):
        p = subprocess.run([sys.executable, "-S", str(Path(check.__file__).resolve())],
                           text=True, capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("packaging", json.loads(p.stdout)["errors"][0])

    def test_study_constraints(self):
        for invalid in ("numpy", [123], ["demo @ https://example.invalid/wheel"],
                        ["demo[extra]"], ['numpy; python_version < "2"']):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                check.study_requirements(invalid)
        with self.assertRaisesRegex(ValueError, "numpy"):
            reproduce.extension_files(Path(check.__file__).resolve().parents[1], dict(source="scripts/demo.py", requires=["numpy<0"]))
        self.assertTrue(reproduce.extension_files(Path(check.__file__).resolve().parents[1], dict(source="scripts/demo.py", requires=["numpy>=1"])))

    def test_feature_selection(self):
        card = dict(samples=[dict(format="delphes_root")],
                    classifiers=dict(list=[dict(name="dnn", enabled=False)]))
        self.assertEqual(check.features(card), {"root"})
        card["classifiers"]["list"][0]["enabled"] = True
        self.assertEqual(check.features(card), {"root", "dnn"})

    def test_reference_deviation_is_explicit(self):
        self.assertEqual(check.probe("numpy<0", reference=True)["status"], "different")
        self.assertEqual(check.probe("numpy<0")["status"], "incompatible")
        self.assertEqual(check.probe("ml-collider-missing-fixture")["status"], "missing")
