"""Check that runtime verification fails closed without repairing files."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / "skills/ml-collider"
sys.path.insert(0, str(SKILL / "scripts"))
import skill_bundle as bundle


class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "skill"
        shutil.copytree(SKILL, self.root, ignore=shutil.ignore_patterns("__pycache__"))
        self.lock = self.root / bundle.LOCK_NAME
        self.assertEqual(bundle.verify_from_lock(self.root), [])

    def test_missing_lock(self):
        self.lock.unlink()
        self.assertTrue(bundle.verify_from_lock(self.root))
        self.assertFalse(self.lock.exists())

    def test_unlisted_and_missing(self):
        extra = self.root / ".private"
        extra.touch()
        self.assertTrue(bundle.verify_from_lock(self.root))
        extra.unlink()
        (self.root / "LICENSE").unlink()
        self.assertTrue(bundle.verify_from_lock(self.root))

    def test_modified(self):
        before = self.lock.read_bytes()
        (self.root / "assets/TEMPLATE.yaml").write_bytes(b"changed")
        self.assertTrue(bundle.verify_from_lock(self.root))
        self.assertEqual(before, self.lock.read_bytes())

    def test_link_detection(self):
        original = Path.is_symlink
        target = self.root / "assets"
        with patch.object(Path, "is_symlink", lambda path: path == target or original(path)):
            self.assertIn("linked path", bundle.verify_from_lock(self.root)[0])
