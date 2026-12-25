"""Regression cases for development-time information leakage."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("skills/ml-collider/scripts", "tools")]
import demo
import run_analysis as run
import reproducibility as rp


class Isolation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, run, "PROJECT", run.PROJECT)
        cfg = demo.generate(self.root)
        run.set_workspace(cfg)
        self.card = run.load_card(cfg)
        self.folder = self.root/"inputs/toy"

    def test_cache(self):
        frame, _ = run.load_point_events(self.card, 1)
        cache = self.root/"cache.json"
        def split():
            return rp.prepare_splits(frame, ["x"], self.card, cache, self.root)[0]
        split()
        split()
        doc = json.loads(cache.read_text())
        a, b = doc["indices"]["train"], doc["indices"]["test"]
        a[0], b[0] = b[0], a[0]
        cache.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Saved split"):
            split()

    def test_nonlocal(self):
        for kind, expr in [("feature","data.x*0+round(data.x.mean())"),
                           ("feature","data.x*0+(data.x.mean()>0.5)"),
                           ("selection","(data.x*0+round(data.x.mean()))>0"),
                           ("selection","(data.x*0+data.x.mean())>0.5"),
                           ("feature","data.x*0+data.x.mean()"),
                           ("feature","(data.x-data.x.mean())/data.x.std()"),
                           ("selection","data.x>data.x.quantile(.4)")]:
            self.card["extensions"] = [dict(kind=kind, source="bad.py", name="bad",
                params={}, inputs=["x"], unit="1")]
            (self.folder/"bad.py").write_text("def compute(data, params): return "+expr)
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                run.load_point_events(self.card, 1)

    def test_event_objects(self):
        self.card["extensions"] = [dict(kind="feature", source="objects.py", name="total",
            params={}, inputs=["objects"], unit="GeV")]
        (self.folder/"objects.py").write_text(
            "def compute(data, params):\n    assert list(data)==['objects']\n    return data.objects.map(sum)")
        refs = {}
        for objects in ([[1., 2.], [3.]], [[4.], [5., 6., 7.]]):
            frame = run.pd.DataFrame(dict(objects=objects, source_file="private"))
            result = run.apply_extensions(frame, self.card, refs)
            self.assertEqual(result.total.tolist(), list(map(sum, objects)))

    def test_stale_confirmation(self):
        for field in ("role","trees","rate","formula"):
            c = copy.deepcopy(self.card)
            a,b = c["samples"]
            if field=="role": a["role"],b["role"]=b["role"],a["role"]
            if field=="trees": c["bdt"]["n_estimators"]=800
            if field=="rate": a["cross_section_fb"]=3.
            if field=="formula": c["significance"]["formula"]="asimov"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,"confirmation"):
                run.validate_card(c,"full")
        self.card["plot"]["title"]="Updated figure"
        run.validate_card(self.card,"full")

    def test_target(self):
        for value in (0,-1,True,float("nan"),float("inf"),"5"):
            for domain, key, setting in [("cut_optimization","target_sigma",value),
                                         ("significance","targets",[value])]:
                c=copy.deepcopy(self.card)
                c[domain][key]=setting
                with self.subTest(value=value,key=key), self.assertRaisesRegex(ValueError,"target"):
                    run.validate_card(c,"full")

    def test_joint_conflict(self):
        c=self.card
        run.pd.read_csv(self.folder/"signal.csv").iloc[:650].to_csv(self.folder/"second.csv",index=False)
        c["samples"][0]["files"]={"1":"inputs/toy/signal.csv","2":"inputs/toy/second.csv"}
        c["scan"]["points"]=[1,2]
        c["cut_optimization"]["mode"]="common"
        if hasattr(run, "confirmation_hashes"):
            c["intake"]["confirmation_hashes"]=run.confirmation_hashes(c)
        (self.root/'out').mkdir()
        with patch.object(run,"_optimize",side_effect=AssertionError), self.assertRaisesRegex(ValueError,"Shared"):
            run.run_scan(c,self.root/"out","develop")
        self.assertFalse((self.root/"out/freeze.json").exists())

    def test_hash_groups(self):
        frame,_=run.load_point_events(self.card,1)
        frame["group"]=frame.index//2
        self.card["split"].update(strategy="stable_hash_v1",group_by="group",stratify_by=[])
        def roles(data):
            parts,_=rp.prepare_splits(data,["x"],self.card,self.root/"cache",self.root)
            return {k:name for name,f in parts.items() for k in f.group}
        first=roles(frame)
        self.assertEqual(first,roles(frame))
        self.card["split"]["reuse_saved_split"]=False
        subset=roles(frame.iloc[100:].sample(frac=1,random_state=31))
        self.assertTrue(all(first[k]==v for k,v in subset.items()))

    def test_distinct_and_repeated_groups(self):
        def state(n):
            return {role: run.pd.DataFrame({"_event_key":[f"{n}-{i}"],"g":[n*10+i]})
                    for i,role in enumerate(("train","validation","test"))}
        a,b=state(1),state(2)
        run.check_shared_roles({1:a,2:b},"g")
        b["test"]["g"]=a["validation"]["g"]
        with self.assertRaisesRegex(ValueError,"Shared g"):
            run.check_shared_roles({1:a,2:b},"g")
        b["test"]["_event_key"]=a["train"]["_event_key"]
        with self.assertRaisesRegex(ValueError,"Shared _event_key"):
            run.check_shared_roles({1:a,2:b},None)

    def test_joint_stable_and_repeat(self):
        c=self.card
        run.pd.read_csv(self.folder/"signal.csv").iloc[:650].to_csv(self.folder/"second.csv",index=False)
        c["samples"][0]["files"]={"1":"inputs/toy/signal.csv","2":"inputs/toy/second.csv"}
        c["scan"]["points"]=[1,2]
        c["cut_optimization"]["mode"]="common"
        c["split"].update(strategy="stable_hash_v1",stratify_by=[])
        c["intake"]["confirmation_hashes"]=run.confirmation_hashes(c)
        with patch.dict("os.environ", ML_COLLIDER_ACCESS_DIR=str(self.root/"ledger")):
            for stage in ("bdt","full"):
                out=self.root/stage
                out.mkdir()
                results=run.run_scan(c,out,stage)
                records=[json.loads(row) for row in (out/"access.jsonl").read_text().splitlines()]
                self.assertEqual([r["status"] for r in records],["attempt","scoring_complete"])
                if stage=="full":
                    self.assertTrue(records[0]["known_test_overlap"])
                    run.run_full(c,results,out)
                    run.report_complete(out,results)
                    self.assertIn("report_complete",(out/"access.jsonl").read_text())
                a,b=[run.pd.read_csv(out/f"toy_point_{i}/split_assignments.csv") for i in (1,2)]
                common=a.merge(b,on="_event_key",validate="1:1")
                self.assertEqual(len(common),800)
                self.assertTrue((common.split_x==common.split_y).all())

    def test_cli_metrics(self):
        result=dict(best_classifier="other",primary_classifier="fixed",auc=.71,accuracy=.6)
        text=run.classifier_summary(result)
        self.assertIn("validation_best=other",text)
        self.assertIn("primary=fixed, primary_test_AUC=0.71000",text)

    def test_reviewed_bytes_and_targets(self):
        original=self.card["intake"]["confirmation_hashes"]
        name=self.folder/"signal.csv"
        renamed=self.folder/"moved.csv"
        renamed.write_bytes(name.read_bytes())
        self.card["samples"][0]["files"]="inputs/toy/moved.csv"
        self.assertEqual(original,run.confirmation_hashes(self.card))
        renamed.write_bytes(name.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"file_roles_confirmed"):
            run.validate_card(self.card,"full")
        for values in ([],[3,3.]):
            self.card["significance"]["targets"]=values
            with self.assertRaisesRegex(ValueError,"targets"):
                run.validate_card(self.card,"full")
