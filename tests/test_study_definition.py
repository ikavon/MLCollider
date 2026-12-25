"""A02 acceptance checks using a private temporary synthetic study."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import run_analysis as run


class Definition(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        path = demo.generate(self.root)
        run.set_workspace(path)
        self.card = run.load_card(path)
        self.out = self.root / "result"
        self.out.mkdir()
        self.study = self.root / "inputs/toy"

    def test_fitted_parameters_and_origins(self):
        card = self.card
        card["classifiers"] = dict(default="best_validation", list=[
            dict(name="xgboost", params=dict(n_estimators=7, random_seed=8)),
            dict(name="logistic_regression", params=dict(C=0.2))])
        card["bdt"]["random_seed"] = 19
        card["split"].pop("group_by", None)
        card["cut_optimization"].pop("max")
        card["intake"]["confirmation_hashes"] = run.confirmation_hashes(card)
        run.run_scan(card, self.out, "develop")
        info = json.loads((self.out / "resolved.json").read_text())
        self.assertEqual(info["settings"]["cut_optimization"]["max"], 0.95)
        self.assertEqual(info["sources"]["/split/group_by"], "core")
        self.assertEqual(info["sources"]["/bdt/random_seed"], "card")
        models = info["points"][0]["models"]
        self.assertEqual(models["xgboost"]["params"]["n_estimators"], 7)
        self.assertEqual(models["xgboost"]["sources"]["random_state"], "/classifiers/list/0/params/random_seed")
        lr = models["logistic_regression"]
        self.assertEqual(lr["params"]["random_state"], 19)
        self.assertEqual(lr["sources"]["random_state"], "/bdt/random_seed")
        self.assertEqual(lr["params"]["C"], 0.2)
        self.assertIn("_make_logistic_regression", lr["sources"]["solver"])
        self.assertIn("sklearn", lr["sources"]["tol"])
        self.assertIn("scaler", lr["transforms"])
        self.assertIn("resolved.json", json.loads((self.out / "freeze.json").read_text())["files"])

    def test_support_files(self):
        for name, code in {"obs": "def compute(data, params): return kin.delta(data.x, data.y)",
                           "kin": "def delta(a,b): return a-b", "check": "assert 4-3 == 1"}.items():
            (self.study / (name + ".py")).write_text(code)
        self.card["extensions"] = [dict(name="delta", kind="feature", unit="GeV",
            source="obs.py", inputs=["x","y"], params={}, dependencies={"kin":"kin.py"},
            tests=["check.py"], requires=["numpy>=1"])]
        self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
        run.run_scan(self.card, self.out, "develop")
        env = json.loads((self.out / "environment.json").read_text())
        self.assertEqual(env["study_requires"], {"delta": ["numpy>=1"]})
        self.assertIn("loaded_thread_pools", env)
        frozen = json.loads((self.out / "freeze.json").read_text())["files"]
        for name in ("scripts/check_environment.py", "requirements.txt", "requirements-optional.txt"):
            self.assertIn(name, frozen)
        doc = json.loads((self.out / "resolved.json").read_text())
        self.assertEqual(set(doc["extensions"][0]["files"]), {"obs.py","kin.py","check.py"})
        # Same features, new helper bytes. Never replace the previous split silently.
        (self.study / "kin.py").write_text("def delta(a,b): return a-b  # revision")
        other = self.root / "other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "Saved split"):
            self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
            run.run_scan(self.card, other, "develop")
        path = self.out / "inputs/toy/kin.py"
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "kin.py"):
            run.verify_freeze(self.out, (self.out / "freeze.sha256").read_text())

    def test_missing_or_external_dependency(self):
        (self.study / "obs.py").write_text("def compute(data, params): return data.x")
        for dep in ("missing.py", "../other.py"):
            self.card["extensions"] = [dict(name="v", kind="feature", unit="1",
                source="obs.py", inputs=["x"], params={}, dependencies={"helper":dep})]
            with self.assertRaises(ValueError):
                run.validate_card(self.card, "full")


    def test_physics_extensions(self):
        (self.study / "norm.py").write_text("def compute(data, params): return params['k']")
        (self.study / "ratio.py").write_text(
            "def compute(data, params): return data['signal_events_per_ab'] / data['background_events_per_ab']")
        self.card["extensions"] = [
            dict(kind="normalization", name="scale", unit="1", sample="signal",
                 inputs=["point"], params={"k": 2}, source="norm.py"),
            dict(kind="inference", name="ratio", unit="1", params={}, source="ratio.py",
                 inputs=["signal_events_per_ab", "background_events_per_ab"])]
        self.card["samples"][0]["branching_factor"] = 1.0
        self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
        results = run.run_scan(self.card, self.out, "full")
        run.run_full(self.card, results, self.out)
        data = run.pd.read_csv(self.out / "yields_and_reach.csv").iloc[0]
        self.assertAlmostEqual(data["inference_ratio"], data.signal_events_per_ab / data.background_events_per_ab)
        rows = run.pd.read_csv(self.out / "section2_yield_breakdown.csv").set_index("sample")
        self.assertEqual(rows.loc["signal", "normalization_factor"], 2)
        self.assertEqual(rows.loc["background", "normalization_factor"], 1)
        info = json.loads((self.out / "resolved.json").read_text())
        self.assertEqual(info["points"][0]["normalization"]["signal"], 2)
        self.card["samples"][0]["normalization_factor"] = 3
        with self.assertRaisesRegex(ValueError, "normalization"):
            run.validate_card(self.card, "full")

    def test_reject_nonfinite_scale(self):
        (self.study / "norm.py").write_text("def compute(data, params): return float('nan')")
        self.card["extensions"] = [dict(kind="normalization", name="scale", unit="1",
            sample="signal", inputs=["point"], params={}, source="norm.py")]
        with self.assertRaisesRegex(ValueError, "finite"):
            self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
            run.run_scan(self.card, self.out, "full")
        self.assertFalse((self.out / "state.joblib").exists())

