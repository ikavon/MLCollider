---
name: ml-collider
description: Build confirmed and reproducible three-section collider BDT studies from complete MG5 outputs or standalone LHE, LHCO, Delphes ROOT, CSV, or Parquet samples. Use for input and normalization audits, BDT scores/AUC/features, cut efficiencies, Ns/Nb, significance, cross-section or parameter-space reach plots, and executed Jupyter notebooks.
---

# MLCollider

The toolkit turns a confirmed analysis card into an executed three-section notebook:
inputs and training, yields/significance/cut optimization, and the requested
parameter-space result. Model and cut decisions use validation only. The generic runner
freezes all points together before Section 1 displays test metrics.
Use run_analysis.py --stage develop for validation-only work with a full card.
For development freezes use verify or validation-only retrain. Avoid replay and
notebooks, especially with older snapshots. Final testing requires an explicit
full run. See references/reproducibility.md for restoration and stage limits.
Keep research packages private and preserve freeze.sha256 independently.
See references/studies.md for extension contracts and replay commands.

Use references/intake_contract.md and references/mg5_intake.md for input
requirements. The analysis card controls the study. Read references/studies.md
before creating a trusted study-local extension. Never replace shared splitting,
freeze or evaluation code. Use an explicit cut mode. Check for shared events
and physical group IDs before fitting.

## Workspace model

- **Analysis workspace** = the directory holding `analysis_cards/`, each study's
  inputs and each study's `output/`. Run commands from there, or set
  `ML_COLLIDER_PROJECT`; `build_notebook.py` and `run_analysis.py` also derive it from
  the card path (`<workspace>/analysis_cards/<study>.yaml`).
- **Toolkit** = this skill's `scripts/` directory. Scripts are self-locating, so they
  can be invoked from anywhere.
- Event files are read-only. Keep trusted extension sources separate from event files. Timestamped run directories are
  never reused.

## Prepare the analysis environment

Installation copies Skill files only by default. The installer can check
an existing interpreter with `--python` or create an environment with `--venv`.
Run the synthetic check for each new environment even when the researcher
skips the tutorial. Replace example input paths with the supplied location.

1. Honor the user's selected Python or environment manager. Otherwise inspect
   the workspace and available interpreters. Keep the skill installation and
   the analysis environment separate. Use the same interpreter for pip,
   the runner and the notebook.
2. Run `python scripts/check_environment.py` from the skill directory. Add
   `--config /path/to/card.yaml` for a study. Check `errors` and
   `different_pins`. For an existing environment with different versions,
   test the requested features before reuse. Do not silently change versions,
   algorithms or physics definitions to clear a failure.
3. When setup is needed, create an isolated environment in a private workspace
   using available tools such as venv, Conda or uv. Avoid modifying system
   Python, base or another study's environment. For the reference setup use
   Python 3.9 and `python -m pip install -r /path/to/skill/requirements.txt`.
   Review any study-specific distribution names and sources before installing.
   Respect network and permission restrictions. Report unresolved dependencies
   with the attempted command, interpreter and error.
4. Check the resulting environment with `python -m pip check` and the checker.
   Use `--reference` to enforce core pins. From a writable workspace run
   `python /path/to/skill/scripts/demo.py` for a new environment. Verify the
   synthetic notebook before using real inputs. Test study extensions separately.
   Preserve the commands and resolved environment with the study. For replay,
   start from its recorded versions and follow references/studies.md.

`requirements.txt` (this skill's copy) lists the required packages; optional extras
are needed only for specific inputs or classifiers:

- `uproot` + `awkward` — Delphes ROOT input only;
- `shap` — SHAP summary plots for the generic `random_forest` / `gradient_boosting`
  path only, when requested,
- `torch` — the `dnn` classifier only (disabled by default).

The checker detects ROOT and enabled DNN entries in a card. Request
`--extra shap` explicitly for optional sklearn explanation plots. For a custom
reader check its own requirements. Keep study-only distributions in each
extension's `requires` list.

## New study prompt

Read references/prompts.md for minimal and custom requests, partial overrides
and the private effective review. Before training, present one consolidated
plan with the complete inventory and roles, cross sections and units, luminosity,
normalization, preselection, features, split and model seeds, enabled model
parameters, threads, threshold policy, significance, isolation and open issues.
Show origins, proposals and conflicts. Resolve missing facts together.
Request one explicit approval of the complete applicable plan. Record it with
the hashes. Ask again only for unresolved or changed decisions.

    Study {{NAME}}. Inventory {{INPUT_PATH}} using {{mg5 or standalone}}.
    The process is {{PROCESS}} at {{ENERGY}}. Scan {{PARAMETER_AND_POINTS}}.
    Show every file, proposed role and training setting. Wait for my confirmation.
    Record missing physics inputs. Do not train or infer missing normalization.

In standalone mode resolve scripts/ relative to the directory containing
this SKILL.md. Run from the user's workspace with the selected interpreter.
Use new_study.py only when a blank card is needed. Its printed commands are
suggestions. It does not merge the intake draft. Transfer reviewed values to
analysis_cards/STUDY_NAME.yaml and pass that file explicitly to --config.

## Inventory before analysis

    python scripts/prepare_inputs.py --mode mg5 --input PATH --name STUDY
    python scripts/prepare_inputs.py --mode standalone --input PATH --name STUDY

MG5 mode scans final event files and pairs final/production banners; standalone mode
leaves normalization deliberately missing. Outputs go to
`STUDY/output/intake/` (`input_inventory.csv`, `analysis_card_DRAFT.yaml`,
`REVIEW_REQUIRED.yaml`). Show `input_inventory.csv`; roles ending in `?` are
suggestions. Obtain explicit confirmation of each file role, scan point, fixed BDT
setting before training. Confirm normalization and formulas for full runs.

## Decide the stage

Choose the endpoint before training. For a planned full study with missing
cross sections or other required inputs, stop after inventory and card review.
Ask for the missing facts. Never use bdt as a trial run.

- run_analysis.py --stage review prints candidate hashes without approval.
- run_analysis.py --stage validate checks the basic card without training.
- run_analysis.py --stage develop uses validation only with a complete generic card.
- build_notebook.py --stage bdt is a classification endpoint exposing test metrics.
- build_notebook.py --stage full exposes test results for the physics endpoint.

Use `--stage full` only when every
Section 2/3 field in `references/intake_contract.md` is explicit. Never invent cross
sections, branching ratios, normalization, significance or axes.

Before a full run, display the known/missing/conflict quantity audit and stop on any
entry that is not `KNOWN`. Use either final-state cross sections with BR = 1, or
production cross sections times an explicit sourced BR — never both conventions in
one chain.

## Create or edit the analysis card

    python scripts/new_study.py --name STUDY_NAME

Section 1 records the model, collision energy, input level, scan points, all samples,
preselection, fixed seed and BDT settings. W-tag and extra kinematic preselection are
opt-in and stay disabled unless requested. `classifiers.list` selects trained models
and may include `logistic_regression`, whose importance is `|coef_|`, not SHAP; use it
as a BDT-versus-linear comparison, not a discovery result
(`references/linear_model_theory.md`). Section 2 records exact yield formulas and
factors per process, significance and cut strategy; Section 3 records axis labels,
scales, ranges, title and curve semantics.
Review the final card with the researcher. Use run_analysis.py --config CARD
--stage review to display candidate intake.confirmation_hashes. Copy only the
digests for explicitly approved domains, with the matching Boolean flags,
confirmed_by and confirmation_note. Never refresh stale approvals automatically.
The demo alone can approve its own generated synthetic facts.

## Validate and generate the notebook

    python scripts/build_notebook.py --config analysis_cards/STUDY_NAME.yaml \
        --stage full --execute

Use `--force` only to replace a generated notebook deliberately. The notebook must
contain exactly the visible Section 1, 2 and 3 workflow, display results rather than
only code, show the file/role table, fixed hyperparameters, the complete actual
feature list, the quantity audit and every numeric Ns/Nb substitution, and contain no
execution errors. Set `JUPYTER_PATH` to the analysis environment's own kernelspec
directory when the default user-level kernel points elsewhere.

## Review before reporting

Confirm: train/validation/test counts, group isolation, source hashes and saved-split
reuse; validation-only selection followed by frozen-cut test evaluation; score plots on
held-out normalized densities; every actual feature saved; cut counts and efficiencies
per process; cross sections, branching factors, normalization and luminosity applied
exactly once; genuine confirmation flags; provenance and cross-section stage for every
normalized quantity; final PNG consistent with the yield/reach table; and a
clean-kernel rerun reproducing the numbers with the fixed seed.

For a standalone skill, run the installed scripts/verify_skill.py with the
analysis interpreter. This checks package integrity. Inspect the run outputs
separately. Repository release checks are maintainer tasks.
Keep all inputs and results private. Preserve the workspace access history.
Report known test reuse and state when earlier access is unknown.

## Deliver

Give clickable paths to the executed notebook, the card used, the output directory,
the score and final plots, the complete input/feature/quantity-audit tables, the
environment, digest and access history. Identify the primary classifier
and its test metrics separately from the validation winner. Report the
assumptions and limitations of any significance or reach claim.
