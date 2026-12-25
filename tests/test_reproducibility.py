"""Independent synthetic fixtures only; all generated artifacts live in temp dirs."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import reproducibility as rep
import run_analysis as run


def events():
    rng = np.random.default_rng(1701)
    label = np.repeat([0, 1], 200)
    return pd.DataFrame({"x": rng.normal(label, 1), "class": label,
        "sample": np.where(label, "signal", "background"), "source_file": "synthetic",
        "_source_event": np.arange(400), "_event_key": [f"synthetic:{i}" for i in range(400)],
        "group_id": np.repeat(np.arange(200), 2)})


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.card = {"split": {"stratify_by": ["class", "sample"]}}
        self.frame = events()

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, frame=None, card=None):
        return rep.prepare_splits(self.frame if frame is None else frame, ["x"],
            self.card if card is None else card, self.root/"cache.json", self.root)

    def test_replay_and_single_train_shuffle(self):
        first, audit = self.prepare()
        second, _ = self.prepare()
        self.assertEqual([len(first[k]) for k in ("train", "validation", "test")], [240, 80, 80])
        for key in first:
            pd.testing.assert_frame_equal(first[key], second[key])
        ordered = np.sort(first["train"].index)
        expected = pd.Series(ordered).sample(frac=1, random_state=42).to_numpy()
        np.testing.assert_array_equal(expected, first["train"].index)
        self.assertEqual(len(set().union(*(set(f.index) for f in first.values()))), 400)

    def test_reject_changed_input(self):
        self.prepare()
        changed = self.frame.copy(); changed.loc[0, "x"] += 0.001
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.prepare(changed)

    def test_reject_changed_order(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.prepare(self.frame.iloc[::-1])

    def test_reject_changed_seed(self):
        self.prepare()
        c = copy.deepcopy(self.card); c["split"]["random_seed"] = 17
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.prepare(card=c)

    def test_reject_tampered_membership(self):
        self.prepare()
        p = self.root/"cache.json"; data = json.loads(p.read_text())
        data["indices"]["train"][0] = data["indices"]["test"][0]
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.prepare()

    def test_group_isolation(self):
        c = copy.deepcopy(self.card); c["split"]["group_by"] = "group_id"
        parts, _ = self.prepare(card=c)
        seen = set()
        for f in parts.values():
            groups = set(f.group_id)
            self.assertFalse(seen & groups); seen |= groups

    def test_mixed_stratum_group_fails(self):
        c = copy.deepcopy(self.card); c["split"]["group_by"] = "group_id"
        f = self.frame.copy(); f.loc[200, "group_id"] = 0
        with self.assertRaisesRegex(ValueError, "multiple strata"):
            self.prepare(f, c)

    def test_duplicate_source_fails(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.prepare(pd.concat([self.frame, self.frame.iloc[:1]], ignore_index=True))

    def test_small_stratum_no_fallback(self):
        f = self.frame.copy(); f.loc[0, "sample"] = "rare"
        with self.assertRaisesRegex(ValueError, "no fallback"):
            self.prepare(f)

    def test_legacy_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "move bdt.test_fraction"):
            rep.split_settings({"bdt": {"test_fraction": 0.3}})

    def test_forbidden_explicit_feature(self):
        with self.assertRaisesRegex(ValueError, "cannot be training"):
            run.choose_features(self.frame, {"include_features": ["class"]})

    def test_unknown_training_settings_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            run.make_classifier("xgboost", {"num_class": 2})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            run.make_classifier("random_forest", {"silently_ignored_option": True})


class IntegrationTests(unittest.TestCase):
    def test_clean_kernel_replay_and_validation_only_cut(self):
        with tempfile.TemporaryDirectory(prefix="collider-synthetic-") as temp:
            root = Path(temp); (root/"analysis_cards").mkdir()
            source = events()
            samples = []
            for label, name in [(1, "signal"), (0, "background")]:
                path = root/f"{name}.csv"
                source.loc[source["class"] == label, ["x"]].to_csv(path, index=False)
                samples.append(dict(name=name, role=name, format="csv", files=str(path),
                    cross_section_fb=1.0, cross_section_stage="after_decay",
                    cross_section_source="independent synthetic fixture", branching_factor=1.0))
            card = yaml.safe_load((ROOT/"skills/ml-collider/assets/TEMPLATE.yaml").read_text())
            card["analysis"].update(name="synthetic", physics_model="Independent Gaussian classifier fixture", collision_energy_TeV=1, level="csv")
            card["intake"].update(confirmed_by="synthetic_test", confirmation_note="Synthetic fixture, not research data")
            card["intake"]["confirmations"] = {k: True for k in card["intake"]["confirmations"]}
            card["scan"]["points"] = [1]
            card["samples"] = samples
            card["bdt"]["include_features"] = ["x"]
            card["bdt"]["early_stopping_rounds"] = 3
            card["classifiers"] = {"default": "best_validation", "list": [
                {"name": "xgboost", "params": {"n_estimators": 12, "max_depth": 2}},
                {"name": "logistic_regression", "params": {"max_iter": 100}}]}
            card["cut_optimization"].update(mode="per_point", min=0., max=1., step=.25)
            card["intake"]["confirmation_hashes"] = run.confirmation_hashes(card, root)
            config = root/"analysis_cards/synthetic.yaml"; config.write_text(yaml.safe_dump(card))
            run.set_workspace(config); run.validate_card(card, "full")
            a, b, c = [root/name for name in ("first", "second", "perturbed")]
            for p in (a, b, c): p.mkdir()
            first = run.train_point(card, 1, a)
            second = run.train_point(card, 1, b)
            pd.testing.assert_frame_equal(first["test"], second["test"])
            self.assertEqual(first["auc"], second["auc"])
            run.run_full(card, {1:first}, a)
            # Changing ONLY test predictions cannot change selected cuts.
            perturbed = dict(first); perturbed["test"] = first["test"].copy()
            perturbed["test"]["bdt_score"] = 1 - perturbed["test"]["bdt_score"]
            run.run_full(card, {1:perturbed}, c)
            pd.testing.assert_frame_equal(pd.read_csv(a/"selected_bdt_cuts.csv"), pd.read_csv(c/"selected_bdt_cuts.csv"))
            # Boundary semantics and zero-background policy.
            boundary = dict(first); boundary["test"] = first["test"].copy()
            boundary["test"]["bdt_score"] = .5
            s, bkg, _ = run.rate_at_cut(card, boundary, 1, .5)
            self.assertEqual((s, bkg), (0., 0.))
            self.assertTrue(np.isinf(run.required_luminosity(1, 0, 2, "asimov")))
            altered = copy.deepcopy(card); altered["cut_optimization"]["pass_condition"] = ">="
            s, bkg, _ = run.rate_at_cut(altered, boundary, 1, .5)
            self.assertGreater(s, 0); self.assertGreater(bkg, 0)
            # A missing finite solution stays in output (common and per-point modes).
            for mode in ("common", "per_point"):
                no_solution = copy.deepcopy(card); no_solution["cut_optimization"]["mode"] = mode
                zero = dict(first); zero["validation"] = first["validation"].copy()
                zero["validation"]["bdt_score"] = 0.
                missing_dir = root/f"missing_{mode}"; missing_dir.mkdir()
                # Deliberate offline validation experiment with a changed card.
                # A sealed result must never be reoptimized in place.
                if mode != card["cut_optimization"]["mode"]:
                    with self.assertRaisesRegex(ValueError, "frozen card"):
                        run.run_full(no_solution, {1:zero}, missing_dir)
                offline = {key: zero[key] for key in ("validation", "test", "counts")}
                run.run_full(no_solution, {1:offline}, missing_dir)
                cuts = pd.read_csv(missing_dir/"selected_bdt_cuts.csv")
                self.assertEqual(len(cuts), 1); self.assertTrue(cuts.selected_bdt_cut.isna().all())
            env = os.environ.copy(); env["HEP_BDT_PROJECT"] = str(root)
            result = subprocess.run([sys.executable, str(ROOT/"skills/ml-collider/scripts/build_notebook.py"),
                "--config", str(config), "--stage", "full", "--execute"],
                cwd=root, env=env, text=True, capture_output=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            notebooks = list((root/"synthetic/output").glob("*.ipynb"))
            self.assertEqual(len(notebooks), 1)
            notebook = json.loads(notebooks[0].read_text())
            self.assertFalse(any(o.get("output_type") == "error" for cell in notebook["cells"] for o in cell.get("outputs", [])))
            prediction = next((root/"synthetic/output").glob("*/mass_GeV_1/bdt_test_predictions.csv"))
            pd.testing.assert_frame_equal(pd.read_csv(first["point_output"]/"bdt_test_predictions.csv"), pd.read_csv(prediction))


if __name__ == "__main__":
    unittest.main()
