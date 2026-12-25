import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import run_analysis as run
import prepare_inputs


class Study(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = demo.generate(self.root)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        run.set_workspace(self.config)
        self.card = run.load_card(self.config)

    def test_defaults(self):
        draft = prepare_inputs.make_draft_card("toy", "standalone", self.root, [])
        self.assertEqual(draft["split"], run.load_card(demo.TEMPLATE_CARD)["split"])

    def test_extension(self):
        self.card["extensions"] = [dict(source="observable.py", inputs=["x","y"],
            name="delta", kind="feature", unit="GeV", params={})]
        path = self.root / "inputs/toy/observable.py"
        path.write_text("def compute(data, params): return data.x - data.y")
        events, _ = run.load_point_events(self.card, 1)
        self.assertTrue((events.delta == events.x - events.y).all())
        path.write_text("def compute(data, params): return data.x.iloc[::-1]")
        with self.assertRaises(ValueError):
            run.load_point_events(self.card, 1)

    def test_joint(self):
        self.card["scan"]["points"] = [1,2]
        self.card["cut_optimization"]["mode"] = "common"
        out = self.root / "out"
        out.mkdir()
        with patch.object(run, "compute_shap", side_effect=AssertionError):
            self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
            run.run_scan(self.card, out, "develop")
        with self.assertRaises(ValueError):
            run.verify_freeze(out, "invalid")
        (out / "state.joblib").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            run.verify_freeze(out, (out / "freeze.sha256").read_text())

    def test_inventory_conflict(self):
        rows = prepare_inputs.discover_standalone(self.root / "inputs/toy")
        draft = prepare_inputs.make_draft_card("toy", "standalone", self.root, rows)
        self.assertEqual(len(draft["samples"]), 2)
        self.card["intake"]["inventory"] = draft["intake"]["inventory"]
        run.validate_card(self.card, "full")
        self.card["intake"]["inventory"][0]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Inventory conflict"):
            run.validate_card(self.card, "full")

    def test_invalid_extensions(self):
        path = self.root / "inputs/toy/observable.py"
        path.write_text("def compute(data, params): return data.x")
        for change in (dict(name="x"), dict(inputs=["CLASS"]), dict(inputs=["missing"]),
                       dict(source="../escape.py"), dict(unit=""), dict(unknown=True)):
            spec = dict(source="observable.py", inputs=["x"], name="z", kind="feature",
                        unit="GeV", params={})
            self.card["extensions"] = [{**spec, **change}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                run.load_point_events(self.card, 1)

    def test_scoring_order(self):
        import json
        import pandas as pd
        out = self.root / "trace"
        out.mkdir()
        self.card["scan"]["points"] = [1, 2]
        self.card["cut_optimization"]["mode"] = "common"
        events = []
        predict = run.XGBClassifier.predict_proba
        auc = run.roc_auc_score

        def trace(model, data, *args, **kwargs):
            sealed = (out / "freeze.json").exists()
            subset = "test" if sealed else "validation"
            point = 1 + sum(e == subset for e in events)
            table = pd.read_csv(out / f"toy_point_{point}/split_assignments.csv")
            keys = table.loc[table.split == subset, "_event_key"]
            raw = {}
            for sample in self.card["samples"]:
                path = self.root / sample["files"]
                raw.update({f"{run.file_hash(path)}:{i}": x for i, x in enumerate(pd.read_csv(path).x)})
            run.np.testing.assert_allclose(data.x, [raw[k] for k in keys])
            if sealed:
                self.assertEqual(len(json.loads((out / "freeze.json").read_text())["points"]), 2)
                self.assertIn("attempt", (out / "access.jsonl").read_text())
            events.append(subset)
            return predict(model, data, *args, **kwargs)

        def metric(*args):
            events.append("auc")
            return auc(*args)

        def explain(*args):
            events.append("explain")
            return None, None

        with patch.object(run.XGBClassifier, "predict_proba", trace), patch.object(
                run, "roc_auc_score", metric), patch.object(run, "compute_shap", explain):
            self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
            run.run_scan(self.card, out, "full")
        self.assertEqual(events, ["validation", "auc"] * 2 + ["test", "auc", "explain"] * 2)
        with patch.object(run, "_evaluate_classifier", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            run.evaluate(out, (out / "freeze.sha256").read_text(), out)
        self.assertEqual([json.loads(line)["status"] for line in (out / "access.jsonl").read_text().splitlines()],
                         ["attempt", "scoring_complete", "attempt", "failed"])

