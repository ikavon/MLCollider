"""Synthetic regression for study-local event building and coupled decisions."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import run_analysis as run


class StudyHooks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        root = Path(temp.name)
        path = demo.generate(root)
        run.set_workspace(path)
        self.out = root / 'run'
        self.out.mkdir()
        self.study = root / 'inputs/toy'
        self.card = demo_card = run.load_card(path)
        self.reader = self.study / "read.py"
        self.reader.write_text("""import pandas as pd
def compute(data, params):
    f = pd.read_csv(data['path'])
    f['_source_event'] = f.index
    return f.iloc[::2].copy(), len(f)
""")
        demo_card["extensions"] = [dict(kind="reader", source="read.py", name="objects",
            unit="1", inputs=["path"], params={})]
        for name, direction in [("low","min"),("high","max")]:
            (self.study / (name + ".py")).write_text(
                "def compute(data, params): return data['selected_bdt_cut'] + 1")
            demo_card["extensions"].append(dict(kind="inference", source=name+".py", name=name,
                unit="1", inputs=["selected_bdt_cut"], params={},
                optimize=dict(direction=direction, relative_tolerance=0., grid=[0., .1, .2])))
        demo_card["cut_optimization"].update(mode="per_point", objective="low")
        demo_card["plot"]["kind"]="inference"
        demo_card["classifiers"]["list"]=[dict(name="xgboost", params=dict(
            n_estimators=4, objective="multi:softprob", num_class=2, signal_index=0,
            eval_metric=["merror","mlogloss"]))]

    def test_frozen_decisions(self):
        self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
        results = run.run_scan(self.card,self.out,"full")
        self.assertEqual(list(results[1]["counts"]["before_preselection"]), [800,800])
        self.assertEqual(list(results[1]["counts"]["after_preselection"]), [400,400])
        decisions=json.loads((self.out/"freeze.json").read_text())["points"][0]["cuts"]
        self.assertEqual(decisions, {"low":0., "high":.2})
        run.run_full(self.card,results,self.out)
        row=run.pd.read_csv(self.out/"yields_and_reach.csv").iloc[0]
        self.assertEqual((row.inference_low,row.inference_high),(1.,1.2))
        yields = run.pd.read_csv(self.out/"objective_yields.csv")
        self.assertEqual(yields.groupby("objective").cut.first().to_dict(), decisions)
        self.assertEqual(set(yields.evaluation_split), {"test"})
        self.assertGreater(results[1]["auc"],0.6)

    def test_missing_secondary_stops_before_evaluation(self):
        (self.study / "high.py").write_text("def compute(data, params): return None")
        from unittest.mock import patch
        with patch.object(run, "_evaluate_classifier") as evaluate:
            with self.assertRaisesRegex(ValueError, "No finite validation objective for high"):
                self.card["intake"]["confirmation_hashes"] = run.confirmation_hashes(self.card)
                run.run_scan(self.card, self.out, "full")
            evaluate.assert_not_called()
        self.assertFalse((self.out / "freeze.json").exists())

    def test_explicit_class_mapping(self):
        for index in (None, True, -1, 2):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "signal_index"):
                run.make_classifier("xgboost", dict(objective="multi:softprob",
                                                      num_class=2, signal_index=index))

    def test_invalid_identity(self):
        self.reader.write_text(self.reader.read_text().replace("f.index","0"))
        with self.assertRaisesRegex(ValueError, "identity"):
            run.load_point_events(self.card,1)

    def test_invalid_direction(self):
        self.card["extensions"][1]["optimize"]["direction"]="choose"
        with self.assertRaises(ValueError):
            run.validate_card(self.card,"full")

