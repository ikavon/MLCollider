"""Run the generic workflow on generated, unphysical teaching data only."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml
from _paths import TEMPLATE_CARD

ROOT = Path(__file__).resolve().parents[1]


def generate(work, *, approve=True):
    name = "toy"
    inputs = work / "inputs" / name
    inputs.mkdir(parents=True)
    rng = np.random.default_rng(42)
    card = yaml.safe_load(TEMPLATE_CARD.read_text(encoding="utf-8"))
    card["analysis"].update(name=name, description="Synthetic teaching example. No physics inference.",
                            physics_model="Gaussian toy classes with fictional rates and beam energy",
                            collision_energy_TeV=1, level="csv")
    card["intake"].update(source_root="inputs/toy", confirmed_by="synthetic fixture generator",
                          confirmation_note="Generated toy inputs only. All numbers are illustrative.")
    card["intake"]["confirmations"] = dict.fromkeys(card["intake"]["confirmations"], True)
    card["scan"].update(parameter="toy_point", points=[1], x_label="Toy point")
    card["samples"] = []
    for role, shift, rate in [("signal", 1., 1.), ("background", 0., 10.)]:
        path = inputs / (role + ".csv")
        pd.DataFrame(rng.normal(shift, 1., (800, 2)), columns=["x", "y"]).to_csv(path, index=False)
        card["samples"].append(dict(name=role, role=role, format="csv",
            files=path.relative_to(work).as_posix(), cross_section_fb=rate,
            cross_section_stage="after_decay", cross_section_source="fictional teaching rate",
            branching_factor=1., branching_factor_source="unity after decay", normalization_factor=1.))
    card["event_yields"]["notes"] = "Fictional rates in fb. Unit branching and normalization factors."
    card["classifiers"] = {"default": "xgboost", "list": []}
    card["bdt"].update(n_estimators=24, include_features=["x", "y"])
    card["cut_optimization"].update(max=0.95, step=0.05)
    card["plot"].update(title="Synthetic demonstration only", y_min=0.00001, y_max=10.)
    config = work / "analysis_cards/toy.yaml"
    import run_analysis
    if approve:
        card["intake"]["confirmation_hashes"] = run_analysis.confirmation_hashes(card, work)
    else:
        intake = card["intake"]
        intake.update(confirmations=dict.fromkeys(intake["confirmations"], False),
                      confirmation_hashes={}, confirmed_by="", confirmation_note="")
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    return config


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="Parent of a fresh .quickstart directory")
    parser.add_argument("--draft", action="store_true", help="Generate a fictional unapproved study without training")
    args = parser.parse_args()
    base = args.workspace.expanduser().resolve() / ".quickstart"
    if sys.platform == "win32":
        sample = base / "demo-00000000/toy/output/toy_notebook_20000101_000000_000000/toy_point_1/xgboost_validation_predictions.csv"
        if len(str(sample)) >= 260:
            parser.error(f"Projected output length {len(str(sample))} risks a Windows path error. "
                         "Use --workspace with a shorter writable directory.")
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=base, prefix="demo-"))
    config = generate(work, approve=not args.draft)
    if args.draft:
        print("Fictional draft for independent review", config)
        return
    print("Synthetic inputs only. No real data or physical interpretation.", flush=True)
    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=work, check=True)
    run("prepare_inputs.py", "--mode", "standalone", "--input", "inputs/toy",
        "--name", "toy", "--output-dir", str(work))
    print(config.read_text(encoding="utf-8"), flush=True)
    run("build_notebook.py", "--config", str(config), "--stage", "full", "--execute")
    output = work / "toy/output"
    notebook, = output.glob("*_SECTION123.ipynb")
    result, = output.glob("toy_notebook_*")
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    if not code or any(c["execution_count"] is None or any(o["output_type"] == "error"
                       for o in c["outputs"]) for c in code):
        raise RuntimeError("Incomplete notebook execution")
    for filename in ("notebook_run_manifest.json", "section1_bdt_summary.csv",
                     "section2_quantity_audit.csv", "selected_bdt_cuts.csv", "yields_and_reach.csv"):
        if not (result / filename).stat().st_size:
            raise RuntimeError(f"Empty demo artifact: {filename}")
    audit = pd.read_csv(result / "section2_quantity_audit.csv")
    if audit.empty or not audit["status"].eq("KNOWN").all():
        raise RuntimeError("Incomplete synthetic quantity audit")
    print("Synthetic demo verified. Open", notebook)


if __name__ == "__main__":
    main()
