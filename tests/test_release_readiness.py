"""Regression checks using synthetic data and isolated installation targets."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import install
import run_analysis as run
import verify_workflow as verify
import demo


class GenericTests(unittest.TestCase):
    def test_generic_lhco_never_uses_profile(self):
        with tempfile.TemporaryDirectory() as tmp, patch("event_features.load_lhco", side_effect=AssertionError, create=True):
            path = Path(tmp) / "toy.lhco"
            path.write_text("0 1 0\n1 4 0 0 100 80 0 0\n0 2 0\n1 4 0 0 50 60 0 0\n")
            frame = run.load_event_file(path, "lhco")
            self.assertIsInstance(frame, pd.DataFrame)
            self.assertEqual(frame["_w_candidates"].tolist(), [1, 0])
            self.assertEqual(frame["_source_event"].tolist(), [0, 1])
            first = run.load_event_file(path, "lhco", max_events=1, w_mass_window=(40, 70))
            self.assertEqual(first["_w_candidates"].tolist(), [0])

    def test_unknown_fields(self):
        run.validate_generic_fields(yaml.safe_load((ROOT / "skills/ml-collider/assets/TEMPLATE.yaml").read_text()))
        for invalid in ({"unsupported": 1}, {"cut_optimization": {"stpe": .1}},
                        {"samples": [{"rol": "signal"}]}, {"selection": {"w_tag": {"enable": True}}},
                        {"classifiers": {"list": [{"name": "xgboost", "params": {"n_estimator": 5}}]}},
                        {"feature_engineering": {"custom_features": [{"name": "z"}]}},
                        {"bdt": {"include_features": []}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run.validate_generic_fields(invalid)

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "card.yaml"
            path.write_text("bdt:\n  random_seed: 42\n  random_seed: 0\n")
            with self.assertRaisesRegex(ValueError, "Duplicate YAML"):
                run.load_card(path)

    def test_custom_features(self):
        df = pd.DataFrame({"x": [3., 4.], "y": [4., 3.], "weight": [0., 1.], "gid": [0, 1]})
        def compute(*rows):
            return run.compute_custom_features(df, {"split": {"group_by": "gid"},
                "feature_engineering": {"custom_features": [dict(name=k, expr=v) for k, v in rows]}})
        result = compute(("r", "sqrt(x**2 + y**2)"), ("double", "r * 2"))
        self.assertEqual(result["double"].tolist(), [10., 10.])
        for bad in [("x", "2*y"), ("label", "x"), ("_event_key", "x"),
                    ("v", "weight*2"), ("v", "gid + 1"), ("v", "role"), ("v", "x.values"),
                    ("v", "x/0"), ("v", "x[0]"), ("v", "abs(x, y)"), ("v", "abs(missing)")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute(bad)
        self.assertEqual(df.columns.tolist(), ["x", "y", "weight", "gid"])

    def test_fixture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "PROJECT", Path(tmp)):
            path = demo.generate(Path(tmp))
            self.assertEqual(len(run.validate_card(run.load_card(path), "full")["files"]), 2)
            with self.assertRaises(FileExistsError):
                demo.generate(Path(tmp))


class ReleaseTests(unittest.TestCase):
    def test_scanner(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(verify, "PROJECT", Path(tmp)):
            path = Path(tmp) / "package.json"
            path.write_text("Sensitive " + "someone" + "@example.org " + "ghp_" + "x"*24)
            self.assertEqual(set(verify.release_findings(path, ("sensitive",))),
                             {"email address", "possible credential", "private marker"})
            with self.assertRaises(ValueError):
                verify.read_markers(path)
            card = Path(tmp) / "analysis_cards/private.yaml"
            card.parent.mkdir()
            card.write_text("test")
            self.assertIn("study material pending publication review", verify.release_findings(card, ()))

    def test_study_artifacts_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(verify, "PROJECT", Path(tmp)):
            path = Path(tmp) / "inputs/notes.md"
            path.parent.mkdir()
            path.write_text("D" + ":/example/notes")
            findings = set(verify.release_findings(path, ()))
            self.assertIn("local drive path", findings)
            self.assertIn("local research workspace", findings)

    def test_initial_guard(self):
        with patch.object(verify.subprocess, "check_output", side_effect=[b"", b"", b"", b"false", b"4"]):
            items = []
            verify.check_release_git(items, True)
            self.assertTrue(items)

    def test_skill_only_install_and_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "minimal/skills/ml-collider"
            shutil.copytree(install.SOURCE, src, ignore=shutil.ignore_patterns("__pycache__"))
            dest = root / "target skills"
            args = [sys.executable, str(src / "scripts/install.py"), "--skills-dir", str(dest)]
            for extra in ([], ["--check"]):
                subprocess.run(args + extra, cwd=root, check=True, capture_output=True)
            script = dest / "ml-collider/scripts/new_study.py"
            cmd = [sys.executable, str(script), "--name", "toy", "--workspace", str(root)]
            help_text = subprocess.run(cmd, cwd=root, check=True, capture_output=True).stdout
            self.assertIn(b"--stage review", help_text)
            self.assertIn(b"stop if cross sections", help_text)
            self.assertNotIn(b"--stage bdt --execute", help_text)
            path = root / "analysis_cards/toy.yaml"
            card = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertFalse(any(card["intake"]["confirmations"].values()))
            self.assertTrue((root / "inputs/toy").is_dir())
            self.assertNotEqual(subprocess.run(cmd, cwd=root, capture_output=True).returncode, 0)

    def test_shared_discovery(self):
        self.assertEqual(install.destinations("codex"), [Path.home() / ".agents/skills"])
        self.assertEqual(len(set(install.destinations("all"))), len(install.destinations("all")))

    def test_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "skills"
            install.install(base)
            install.install(base, check=True)
            file = base / "ml-collider/SKILL.md"
            file.write_text("local")
            install.install(base)
            self.assertEqual(file.read_text(), "local")
            with self.assertRaises(ValueError):
                install.install(base, check=True)
            install.install(base, force=True)
            install.install(base, check=True)
            backup, = base.parent.glob("ml-collider-backup-*")
            self.assertEqual((backup / "SKILL.md").read_text(), "local")
