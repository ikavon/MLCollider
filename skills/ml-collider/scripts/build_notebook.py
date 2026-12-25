#!/usr/bin/env python3
"""Build and optionally execute a reproducible Section 1/2/3 BDT notebook."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
import re
import sys
from pathlib import Path

import nbformat as nbf
import yaml

from _paths import SCRIPTS_DIR, workspace_for_config, workspace_root


WORKSPACE = workspace_root()


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("._-") or "collider_bdt"


def latex_formula(card: dict, key: str, fallback: str) -> str:
    return str(card.get("event_yields", {}).get(key, fallback))


def build_notebook(config: Path, target: Path, stage: str, *, portable=False) -> None:
    card = yaml.safe_load(config.read_text(encoding="utf-8"))
    profile = str((card.get("reproducibility") or {}).get("parity_profile") or "")
    if profile:
        raise ValueError("Generic cards only")
    config_relative = config.relative_to(WORKSPACE)
    analysis = card["analysis"]
    scan = card["scan"]
    signal_formula = latex_formula(
        card,
        "signal_formula_latex",
        r"N_S=\mathcal{L}\sum_{i\in S}\sigma_i\,\epsilon_i\,B_i",
    )
    background_formula = latex_formula(
        card,
        "background_formula_latex",
        r"N_B=\mathcal{L}\sum_{j\in B}\sigma_j\,\epsilon_j\,B_j",
    )
    significance_names = {
        "s_over_sqrt_s_plus_b": r"Z=N_S/\sqrt{N_S+N_B}",
        "s_over_sqrt_b": r"Z=N_S/\sqrt{N_B}",
        "asimov": (
            r"Z_A=\sqrt{2[(N_S+N_B)\ln(1+N_S/N_B)-N_S]}"
        ),
    }
    significance_formula = significance_names.get(
        card.get("significance", {}).get("formula"), "Defined in the analysis card"
    )

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3"}

    cells = [
        nbf.v4.new_markdown_cell(
            f"""# {analysis['name']}: MLCollider analysis

**Physics model:** {analysis.get('physics_model', analysis.get('description', ''))}

**Input level:** {analysis.get('level', 'not stated')}

**Collision energy:** {analysis.get('collision_energy_TeV', 'not stated')} TeV

**Scan:** `{scan['parameter']}` at {scan['points']}

This notebook is generated from `{config_relative}`. The YAML card is the
single source of truth. Model selection and cut scans use validation events.
Final AUC, score plots and physical reach use the independent held-out test set. Run **Restart Kernel and Run All
Cells** to create a new result directory with the same fixed random seed."""
        ),
        nbf.v4.new_code_cell(
            f"""from pathlib import Path
from datetime import datetime
import json, os, shutil, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

CONFIG_RELATIVE = Path({str(config_relative)!r})
STAGE = {stage!r}
TOOLKIT_SCRIPTS = {'Path.cwd() / "scripts"' if portable else "Path(" + repr(str(SCRIPTS_DIR)) + ")" }
if not (TOOLKIT_SCRIPTS / "run_analysis.py").is_file():
    raise FileNotFoundError(f"Skill toolkit missing at: {{TOOLKIT_SCRIPTS}}")

WORKSPACE = next(
    (p for p in [Path.cwd(), *Path.cwd().parents]
     if (p / CONFIG_RELATIVE).is_file()),
    None,
)
if WORKSPACE is None:
    raise FileNotFoundError(
        "Cannot find the workspace that owns the analysis card. "
        "Re-run build_notebook.py from the workspace root, or set ML_COLLIDER_PROJECT."
    )
WORKSPACE = WORKSPACE.resolve()
os.environ["ML_COLLIDER_PROJECT"] = str(WORKSPACE)
sys.path.insert(0, str(TOOLKIT_SCRIPTS))
import run_analysis as workflow

CONFIG = WORKSPACE / CONFIG_RELATIVE
card = workflow.load_card(CONFIG)
validation = workflow.validate_card(card, STAGE)
input_files = workflow.input_audit(card, validation)
physics_quantities = workflow.quantity_audit(card, STAGE)
run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT = WORKSPACE / card["analysis"]["name"] / "output" / f"{{card['analysis']['name']}}_notebook_{{run_stamp}}"
OUT.mkdir(parents=True)
shutil.copy2(CONFIG, OUT / "analysis_card_used.yaml")
workflow.record_environment(OUT, card, WORKSPACE)
input_files.to_csv(OUT / "section1_input_file_audit.csv", index=False)
physics_quantities.to_csv(OUT / "section2_quantity_audit.csv", index=False)

print("Workspace:", WORKSPACE)
print("Analysis card:", CONFIG)
print("New output directory:", OUT)
print("Validated input files:", len({{row["path"] for row in validation["files"]}}))
print("CONFIRMATION GATE PASSED:", card["intake"]["confirmations"])"""
        ),
        nbf.v4.new_markdown_cell(
            """## Section 1 - Inputs, BDT training, scores, and variables

This section loads the signal/background samples defined in the analysis card,
builds scalar event features, applies only explicitly enabled preselection,
performs a fixed train/validation/test split after preselection, and trains one BDT per scan point.
Training rows are shuffled once by the shared preparation function. No second
shuffle occurs at the training entry point. Group-aware splits keep related events together.

The score distributions use normalized held-out test density with a logarithmic
vertical axis. The tables below explicitly list every feature used by each BDT."""
        ),
        nbf.v4.new_code_cell(
            """print("Exact signal/background file mapping confirmed by the user:")
display(input_files)

training_settings = pd.DataFrame([{
    "classifier": name, "split": workflow.split_settings(card), **params,
} for name, params in workflow.training_plan(card).items()])
training_settings.to_csv(OUT / "section1_training_settings.csv", index=False)
print("Fixed training parameters used for every scan point:")
display(training_settings)"""
        ),
        nbf.v4.new_code_cell(
            """results = workflow.run_scan(card, OUT, STAGE)
for point, result in results.items():
    print(
        f"{card['scan']['parameter']}={point}: "
        f"AUC={result['auc']:.5f}, "
        f"test S/B={int((result['test']['class']==1).sum())}/"
        f"{int((result['test']['class']==0).sum())}"
    )

workflow.combined_score_plot(card, results, OUT)
summary = pd.DataFrame([result["summary"] for result in results.values()])
summary.to_csv(OUT / "section1_bdt_summary.csv", index=False)

feature_rows = [{
    "scan_point": point,
    "number_of_features": len(result["features"]),
    "features_used": ", ".join(result["features"]),
} for point, result in results.items()]
features_used = pd.DataFrame(feature_rows)
features_used.to_csv(OUT / "section1_features_used.csv", index=False)

importance_rows = []
for point, result in results.items():
    table = pd.read_csv(result["point_output"] / "feature_importance.csv")
    table.columns = ["feature", "importance"]
    table = table.sort_values("importance", ascending=False).head(15)
    table.insert(0, "scan_point", point)
    importance_rows.append(table)
top_features = pd.concat(importance_rows, ignore_index=True)
top_features.to_csv(OUT / "section1_top_features.csv", index=False)

display(summary.round(5))
pd.set_option("display.max_colwidth", None)
display(features_used)
for point, result in results.items():
    print("Split protocol and matrix hashes:", point)
    display(json.loads((result["point_output"] / "split_audit.json").read_text()))
display(top_features)
display(Image(filename=str(OUT / "combined_bdt_scores.png")))"""
        ),
        nbf.v4.new_markdown_cell(
            f"""## Section 2 - Event yields, significance, and BDT-cut optimization

{card.get("event_yields", {}).get("notes", "")}

The user-supplied event formulas are

$$
{signal_formula}
$$

$$
{background_formula}
$$

The configured significance is

$$
{significance_formula}.
$$

For every signal and background process, the code calculates its own
preselection efficiency and conditional BDT efficiency before multiplying by
that process's cross section, branching factor, optional normalization factor,
and luminosity conversion. The BDT cut strategy is
`{card.get('cut_optimization', {}).get('mode', 'common')}`.
Cuts are optimized only on validation, then frozen before test yields are evaluated.
Preselection efficiency is measured once on the full input for each process.
Zero-background candidates are excluded; a missing finite solution remains missing."""
        ),
        nbf.v4.new_code_cell(
            """print("Known/missing audit for every Section 2 quantity:")
display(physics_quantities)
if (physics_quantities["status"] != "KNOWN").any():
    print("STOP: ask the user for every MISSING/CONFLICT item; do not invent it.")"""
        ),
        nbf.v4.new_code_cell(
            """if STAGE == "full":
    full_result = workflow.run_full(card, results, OUT)
    selected_cuts = pd.read_csv(OUT / "selected_bdt_cuts.csv")
    efficiencies = pd.read_csv(OUT / "cut_efficiencies.csv")
    reach = pd.read_csv(OUT / "yields_and_reach.csv")
    display(selected_cuts)
    display(efficiencies.round(6))
    print("Numeric N_S/N_B substitutions, one row per process and scan point:")
    display(pd.read_csv(OUT / "section2_yield_breakdown.csv"))
    display(reach)
    display(Image(filename=str(OUT / "common_cut_scan.png")))
else:
    full_result = None
    print(
        "BDT-only notebook: provide cross sections, yield formulas, "
        "significance, and plot axes, then regenerate with --stage full."
    )"""
        ),
        nbf.v4.new_markdown_cell(
            f"""## Section 3 - Requested parameter-space result

Horizontal axis: **{scan.get('x_label', scan['parameter'])}**

Vertical axis: **{card.get('plot', {}).get('y_label', 'configured result')}**

The final figure uses the scale, limits, labels, and target significance curves
specified in the analysis card."""
        ),
        nbf.v4.new_code_cell(
            """if STAGE == "full":
    display(Image(filename=str(OUT / full_result["final_plot_file"])))
    print("Final numerical values:")
    display(pd.read_csv(OUT / "yields_and_reach.csv"))
else:
    print("Section 3 is waiting for the Section 2 physics inputs.")"""
        ),
        nbf.v4.new_code_cell(
            """import platform
from importlib.metadata import PackageNotFoundError, version

def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"

workflow.write_report(card, OUT, summary, full_result)
manifest = {
    "analysis_name": card["analysis"]["name"],
    "stage": STAGE,
    "analysis_card": str(CONFIG_RELATIVE),
    "random_seed": card["bdt"].get("random_seed", 42),
    "confirmation_record": card["intake"],
    "effective_training_settings": workflow.training_plan(card),
    "scan_points": card["scan"]["points"],
    "features_by_point": {
        str(point): result["features"] for point, result in results.items()
    },
    "environment": {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "packages": {
            package: package_version(package)
            for package in [
                "numpy", "pandas", "matplotlib", "scikit-learn", "xgboost",
                "PyYAML", "nbformat", "nbclient", "pyarrow", "uproot", "awkward",
            ]
        },
    },
    "bdt_summary": summary.to_dict(orient="records"),
    "full_result": full_result,
}
(OUT / "notebook_run_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
workflow.report_complete(OUT, results)
print("Reproducibility manifest:", OUT / "notebook_run_manifest.json")
print("Completed output:", OUT)"""
        ),
        nbf.v4.new_markdown_cell(
            """### Reproducibility and interpretation

- The analysis card, random seed, feature list, train/validation/test counts, package
  results, and final tables are saved in the output directory.
- Re-running creates a new directory; it does not overwrite an earlier result.
- AUC measures classifier ranking, not discovery significance.
- Simplified significance formulas omit nuisance parameters, systematic
  uncertainties, and look-elsewhere effects unless the analysis is explicitly
  extended."""
        ),
    ]
    nb.cells = cells
    nbf.write(nb, target)


def execute_notebook(path: Path, timeout: int) -> None:
    from nbclient import NotebookClient

    class CurrentPythonNotebookClient(NotebookClient):
        """Launch the kernel with the interpreter running this command."""

        def create_kernel_manager(self):
            manager = super().create_kernel_manager()
            if manager.kernel_spec is not None:
                manager.kernel_spec.argv[0] = sys.executable
            return manager

    nb = nbf.read(path, as_version=4)
    client = CurrentPythonNotebookClient(
        nb,
        timeout=timeout,
        kernel_name=nb.metadata["kernelspec"]["name"],
        resources={"metadata": {"path": str(path.parent)}},
    )
    if sys.platform == "win32" and sys.version_info < (3, 14):
        # pyzmq needs add_reader. Avoid a fallback thread surviving kernel shutdown.
        import asyncio
        previous = asyncio.get_event_loop_policy()
        policy = asyncio.WindowsSelectorEventLoopPolicy()
        asyncio.set_event_loop_policy(policy)
        try:
            client.execute()
        finally:
            asyncio.set_event_loop_policy(previous)
    else:
        client.execute()
    nbf.write(nb, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a transparent three-section collider BDT notebook"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("bdt", "full"), default="full")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    config = args.config.expanduser().resolve()
    if not config.is_file():
        parser.error(f"Analysis card not found: {config}")
    global WORKSPACE
    WORKSPACE = workspace_for_config(config)
    try:
        config.relative_to(WORKSPACE)
    except ValueError:
        parser.error(
            "The analysis card must live under <workspace>/analysis_cards/ "
            "(or set ML_COLLIDER_PROJECT to the workspace)."
        )

    sys.path.insert(0, str(SCRIPTS_DIR))
    import run_analysis as workflow

    workflow.set_workspace(config)
    card = workflow.load_card(config)
    workflow.validate_card(card, args.stage)
    if sys.platform == "win32" and not workflow.get_parity_profile(card):
        study = card["analysis"]["name"]
        projected = WORKSPACE / study / "output" / (study + "_notebook_20000101_000000_000000") / "section1_input_file_audit.csv"
        if len(str(projected)) >= 260:
            parser.error(f"Projected output length {len(str(projected))} risks a Windows path error. "
                         "Prepare a shorter private workspace before execution.")
    profile_name = workflow.get_parity_profile(card)
    if profile_name:
        os.environ.setdefault("PYTHONHASHSEED", "42")
        omp = os.environ.get("OMP_NUM_THREADS") or "unset"
        print("Kernel environment: PYTHONHASHSEED pinned; under this profile "
              "the thread count is an execution property, so it is recorded "
              "in environment.json instead of being asserted; "
              "OMP_NUM_THREADS=" + omp + ", machine logical cores: "
              + str(os.cpu_count()))
    target = (
        args.output.expanduser().resolve()
        if args.output
        else WORKSPACE
        / card["analysis"]["name"]
        / "output"
        / f"{slugify(card['analysis']['name'])}_{datetime.now():%Y%m%d_%H%M%S_%f}_SECTION123.ipynb"
    )
    if target.exists() and not args.force:
        parser.error(f"Notebook already exists: {target}; use --force to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    build_notebook(config, target, args.stage)
    print(f"Notebook created: {target}")
    if args.execute:
        execute_notebook(target, args.timeout)
        print(f"Notebook executed and saved: {target}")


if __name__ == "__main__":
    main()
