"""First-use checks on fictional data without approval or training."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import install
import run_analysis as run


class Product(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        self.config = demo.generate(self.root)
        run.set_workspace(self.config)
        self.card = run.load_card(self.config)

    def test_review(self):
        c = self.card
        c["intake"]["confirmations"] = {}
        c["intake"]["confirmation_hashes"] = {}
        before = copy.deepcopy(c)
        plain = run.review_settings(c)
        self.assertEqual(c, before)
        self.assertEqual(plain["settings"]["split"]["random_seed"], 42)
        self.assertEqual(plain["origins"]["/split/random_seed"], "unknown")
        def request(value):
            return dict(value=value, source="user")
        for blank in ("", " ", None, "<seed>", "{{SEED}}"):
            result = run.review_settings(c, {"/split/random_seed":request(blank)})
            self.assertEqual(plain, result)
        c["bdt"]["random_seed"] = 0
        c["split"].update(stratify_by=[], reuse_saved_split=False)
        report = run.review_settings(c, {"/split/random_seed": request(42),
            "/bdt/random_seed":request(0), "/split/stratify_by":request([]),
            "/split/reuse_saved_split":request(False)})
        self.assertEqual(report["models"]["xgboost"]["params"]["random_state"], 0)
        self.assertEqual(report["origins"]["/split/random_seed"], "user")
        self.assertEqual(report["models"]["xgboost"]["origins"]["random_state"], "user")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            run.review_settings(c, {"/bdt/random_seed": request(12)})
        with self.assertRaises(ValueError):
            run.validate_card(c, "full")

    def test_review_errors(self):
        for fields in (dict(train_fraction=0.3), dict(strategy="stable_hash_v1"), dict(bogus=True)):
            with self.assertRaises(ValueError):
                run.review_settings(dict(self.card, split=fields))
        self.card["classifiers"]["list"] = [dict(name="xgboost", params=dict(random_state=1, random_seed=2))]
        with self.assertRaises(ValueError):
            run.review_settings(self.card)
        self.card["classifiers"]["list"] = []
        self.card["samples"][0]["cross_section_fb"] = None
        with self.assertRaises(ValueError):
            run.review_settings(self.card)

    def test_legacy_review(self):
        command = [sys.executable, run.__file__, "--config", self.config, "--stage", "review"]
        target = self.root / "review.json"
        legacy = subprocess.check_output(command)
        self.assertEqual(legacy, subprocess.check_output(command + ["--review-file", target]))
        self.assertEqual(json.loads(legacy), json.loads(target.read_text(encoding="utf8"))["confirmation_hashes"])

    def test_new_workspace_draft(self):
        work = self.root / "new workspace"
        subprocess.run([sys.executable, demo.__file__, "--draft", "--workspace", work], check=True)
        draft = next(work.glob(".quickstart/*/analysis_cards/toy.yaml"))
        card = run.load_card(draft)
        self.assertFalse(any(card["intake"]["confirmations"].values()))
        self.assertFalse(card["intake"]["confirmation_hashes"])
        self.assertFalse(list(work.rglob("freeze.json")))

    def test_installed_path_preflight(self):
        if sys.platform != "win32":
            return
        base = self.root / "copy"
        install.install(base)
        installed = base / "ml-collider/scripts/demo.py"
        deep = self.root / ("nested/" * 26)
        result = subprocess.run([sys.executable, installed, "--workspace", deep], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"shorter writable directory", result.stderr)
        self.assertFalse(deep.exists())

    def test_file_check_does_not_recommend_calling_python(self):
        args = [sys.executable, install.__file__, "--skills-dir", self.root / "skills"]
        for option in ("--skill-only", "--check"):
            output = subprocess.check_output([*args, option], text=True)
            self.assertIn("Verified", output)
            self.assertIn("analysis environment", output)
            self.assertNotIn(sys.executable, output)

    def test_failed_upgrade(self):
        base = self.root / "install"
        install.install(base)
        real = Path.rename
        def fail_stage(path, target):
            if path.parent.parent == base and path.name == "ml-collider":
                raise OSError("simulated copy failure")
            return real(path, target)
        with patch.object(Path, "rename", fail_stage), self.assertRaises(OSError):
            install.install(base, force=True)
        install.install(base, check=True)

