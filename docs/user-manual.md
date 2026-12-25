# MLCollider User Manual

[Installation](installation.md) · [Quickstart](quickstart.md) · [Results](#6-read-the-results) · [Replay](#7-verify-and-replay-a-run) · [Command line](#appendix-a-command-line-workflow) · [Settings](#parameter-reference) · [Troubleshooting](#troubleshooting)

## 1. What you need

Bring your event samples and a question. You can describe the analysis in
your own words. The agent inventories files, prepares a study card and
runs MLCollider after you approve the plan. You do not need to write YAML
or invoke the analysis scripts yourself.

## 2. Install once

Follow [Installation](installation.md) for your agent. The Skill belongs
to your user account. Keep the analysis environment. For each new study,
start a fresh session in its own writable directory. You can keep the
original data in a separate location.

## 3. Try the example

The installer copies only the Skill by default. Use `--python` to check
an existing interpreter or `--venv` to create an environment. Ask the agent
to run the [built-in Quickstart](quickstart.md) once per new environment
before real data. You may skip the teaching walkthrough after this check. Use a separate workspace for your real analysis.

## 4. Prepare your own study

Open an empty folder for the results. Give your agent the actual path to
the samples, what they represent and what you want to measure. The input
folder must be readable from the environment where the agent runs.
Keep the original files read-only. Confirm that the data and proposed
use of the agent service are authorized before sharing any study material.

### Example | A resonance search

Replace the path and supply the physics facts you know. Specify the
final state, scan variable and target observable for your own analysis.

> Use MLCollider for a resonance search. My simulated signal and
> background samples are in /path/to/samples. Leave those files in place.
> Write results in the current folder. I want the expected sensitivity
> at each mass point. Keep the machine-learning presets. Show me the
> proposed analysis and anything you still need before training.

| If you have… | Tell the agent… |
|---|---|
| A complete MadGraph5 directory | Where the study starts. Ask it to inspect run banners and match them to the final event files. |
| Standalone LHE, LHCO, Delphes ROOT, CSV or Parquet files | Which files are signal or background, their scan points, and the cross sections, units, sources and decay conventions. |
| Reused backgrounds or related events | Which events are linked and what stable identifier connects them. |
| A specific result in mind | The energy, luminosity, selection, target quantity and inference rule. For coupling reach, supply the reference coupling and justified rate scaling. |

If you only need a classifier, say so. For a planned full analysis, resolve
missing rates and physical assumptions before training. Running a
classification-only analysis exposes held-out data too.

### Customize only what matters

You can add a sentence to the first request. For example:

> Keep the data split unchanged. Set the XGBoost random seed to 17.

Or ask for a separate score threshold at each mass point. The
[request examples](prompts.md) list
additional options. A proposed change to a frozen analysis requires
a new study. Preserve the earlier result.

## 5. Review and run

Ask for one consolidated plan. Check the following before you agree.

- **Files and roles.** Are all processes and mass points present once? Has
  the agent confused production and decayed samples?
- **Physics.** Verify the energy, luminosity, cross sections, units and
  branching factors. Do not apply a decay factor twice.
- **Events and training.** Check selections, features, shared events,
  enabled models, split and model seeds. Ask which settings came from you,
  the supplied card, the defaults or an agent proposal.
- **Decision rule.** Confirm the cut mode, optimization objective,
  significance formula and requested outputs. Model and cut decisions
  should use validation data only.

If anything is unclear, ask for a corrected plan. A missing measurement
must not be guessed. When satisfied, you can reply:

> I approve the displayed file mapping, training settings, normalization
> and formulas. Run this plan and show me the notebook and result tables.

The agent records your confirmation against the reviewed settings. Changed
decisions require renewed review of the affected items. Before test scoring,
the workflow freezes decisions across all scan points. Do not tune the
analysis on the test results. If a run stops, check whether it already
accessed the test set before retrying.

## 6. Read the results

Open the executed `*_SECTION123.ipynb` in `study/output/`. Find the
matching timestamped run directory beside it. For a full run, inspect
the three sections in order.

| Question | Open in the run directory | What to check |
|---|---|---|
| How did the classifier perform? | `section1_bdt_summary.csv` | Model names, scores and test AUC. AUC measures discrimination, not discovery significance. |
| Which events went where? | Per-point `split_assignments.csv` and `split_audit.json` | Event IDs, counts, grouping, ordering and hashes |
| Which settings were used? | `resolved.json` and `analysis_cards/study.yaml` | Actual parameters, feature order and selection versus your plan |
| Are rates accounted for? | `section2_quantity_audit.csv` | Investigate missing or conflicting quantities before quoting results |
| Which cuts were applied? | `selected_bdt_cuts.csv` | Compare the selected cuts with the intended mode and grid |
| What is the projected reach? | `yields_and_reach.csv` | Signal, background and units at each point under the declared assumptions |
| What should I preserve? | `notebook_run_manifest.json`, `freeze.json`, `freeze.sha256`, `environment.json` | Keep the entire run, original inputs and a separate trusted digest |

Check a representative yield independently. Verify selection efficiency,
normalization factors and the units of cross section times luminosity.
A zero selected background in finite simulation does not establish zero
physical background. Inspect empty bins and non-finite estimates. Report
systematic uncertainties only if explicitly modeled.

## 7. Verify and replay a run

Keep the complete run directory and original event files. Save the
digest in `freeze.sha256` separately when the run finishes. Use only
trusted packages because saved models and Python extensions can execute
code. Work on a copy and give your agent the independently saved digest.

> Verify the frozen run in /path/to/run-copy against this digest:
> SAVED_SHA256. Report any changes, environment differences or missing
> original inputs. Stop before evaluating or retraining.

A `develop` freeze is validation-only. Verify checks integrity and retrain
repeats development. There is no executable study notebook. Replay and
notebook rebuild are blocked before scoring. For final evaluation, explicitly
run `run_analysis.py --stage full` with the approved card in the original
workspace. This trains and freezes again in a new directory. Preserve the
access history. Earlier packages carry their own scripts and may expose test
data from development via replay, retraining or notebooks. Keep old freezes
intact and check their stage and provenance before use.

A valid freeze can coexist with missing raw inputs. Once the package is
verified, choose among these options for full and bdt runs.

| Request | What to expect |
|---|---|
| Replay the frozen result | Re-evaluate the saved models and decisions. Record the repeated test access. |
| Retrain from the original events | Restore matching original files first. Compare assignments, settings and predictions. |
| Rebuild the notebook | Restore the inputs and run in the recorded environment. |

Keep prior access records. Replaying a run does not create a new independent
test set. Matching seeds cannot guarantee identical results across platforms.

---

## Appendix A. Command-line workflow

The following steps are optional. Use them to work without an agent or
to diagnose a run. Choose a short, private working directory.

The examples below use the variables from [Quickstart](quickstart.md#set-the-paths-once-per-terminal).
For the command-line route, define a short helper in the same terminal.
It passes arguments directly to the chosen interpreter.

**PowerShell**

```powershell
function Invoke-MLColliderScript($scriptName) {
    & $python "$skill/scripts/$scriptName.py" @args
}
```

**Bash**

```bash
mlcollider_script() {
    local script_name="$1"
    shift
    "$python" "$skill/scripts/$script_name.py" "$@"
}
```

Examples below use `mlcollider_script`. In PowerShell substitute
`Invoke-MLColliderScript` for that first word. Run each command from
the workspace root unless directed otherwise. Stop on errors.

### Create a working card

For manual setup, start with

```bash
mlcollider_script new_study --name study
```

This creates `analysis_cards/study.yaml` and `inputs/study/`.
Replace the template examples with your own study information. If a card
already exists, inspect it first. Do not create a second card over it.

### Choose one input route

**Standalone samples.** Place the files under `inputs/study/`. Supported
formats include LHE, LHCO, Delphes ROOT, CSV and Parquet. For tables,
identify the feature columns and exclude identifiers, labels and any
information unavailable at inference. Supply cross sections, their source,
the production or decay stage and branching factors explicitly.

```bash
mlcollider_script prepare_inputs --mode standalone --input inputs/study --name study
```

**Complete MG5 directory.** Keep the directory structure intact. Replace
the quoted path with the directory containing the study. Check the discovered
run banners, production and decay information and selected event files.

```bash
mlcollider_script prepare_inputs --mode mg5 --input "/path/to/complete-study" --name study
```

See the [MG5 input guide](../skills/ml-collider/references/mg5_intake.md)
for the expected layout. Do not combine production and decayed copies of
the same event sample as independent processes.

### Review the inventory

Open `study/output/intake/`. Compare `input_inventory.csv` with the
original files. Read `REVIEW_REQUIRED.yaml` and use
`analysis_card_DRAFT.yaml` to complete the working card under
`analysis_cards/`. Reconcile differences explicitly. Do not blindly replace
an existing card or accept a role inferred from a filename.

Before proceeding, check these items together.

1. Map every input file to its signal or background sample and scan point.
   Check the energy, input level and event counts.
2. Specify the objects, fixed selections and model inputs. Identify shared
   background events or correlated variants across scan points.
3. Record rates and their sources. A final-state cross section already
   including the decay must not receive the same branching factor twice.
   Check units, normalization denominator, luminosity and all extra factors.
4. Choose enabled models, validation objective, threshold grid and whether
   the cut is shared. Confirm the intended significance and reach formulas.

For a planned full study, stop if a required quantity is missing. Check
dependencies after filling the card.

```bash
mlcollider_script check_environment --config analysis_cards/study.yaml
```

Use `--extra root`, `--extra shap` or `--extra dnn` as needed. See the
[study guide](../skills/ml-collider/references/studies.md) for optional
dependencies and trusted Python extensions. Keep extension code separate
from input events and review it before execution.

### Inspect a plan without training

Use the correct endpoint, `full` or `bdt`. For the Quickstart draft,
work in the generated directory containing `analysis_cards/` and replace
`study.yaml` with `toy.yaml`. Inventory `inputs/toy` under the name `toy`
first if you have not already done so.

```bash
mlcollider_script run_analysis --config analysis_cards/study.yaml --stage review --endpoint full --review-file plan.json
```

Read `plan.json`. The terminal prints candidate confirmation hashes.
Check the files and roles, resolved settings, each model's actual constructor
parameters and sources, proposed cuts, warnings and pending decisions.
A plan is a proposal. It cannot report fitted results or measured split counts.

To document explicit requests, add `--declarations origins.yaml` and use a
fresh output name such as `plan-2.json`. For the toy draft with the model
seed already changed to 17, an example declarations file is

```yaml
/bdt/random_seed: {source: user, value: 17}
/split/random_seed: {source: template, value: 42}
```

Use only truthful sources. A declaration checks a value already in the
draft. It does not edit the card. A mismatch requires a decision before
approval. Unknown origin is acceptable when no reliable record exists.
For explicit model lists use the path to that model's own parameter.

### Approve the reviewed version

Ask the agent to present one consolidated plan. Correct discrepancies
before accepting it. Keep the request, draft, declarations, plan and
approval together in the private workspace.

For manual operation, after the researcher explicitly approves the displayed
values, enter the reviewer's identity and a short description of the decision
in `intake.confirmed_by` and `intake.confirmation_note`. For each approved
domain, set the corresponding flag in `intake.confirmations` to true and
copy the matching digest from the plan into `intake.confirmation_hashes`
under the same key.

| Confirmation key | What the researcher checks | Required for |
|---|---|---|
| `file_roles_confirmed` | Files, scan points and sample roles | Both |
| `training_settings_confirmed` | Event preparation, split, features and models | Both |
| `normalization_confirmed` | Rates, factors and units | Full |
| `formulas_confirmed` | Inference formulas and decision objective | Full |

If an input or decision changes, review the affected domains again. Do
not copy fresh hashes into an old approval. A digest detects changes to
covered content. It cannot establish who approved it.

### Choose one execution path

| Intent | Command |
|---|---|
| Check the card | `mlcollider_script run_analysis --config analysis_cards/study.yaml --stage validate` |
| Validation-only development on a complete confirmed card | `mlcollider_script run_analysis --config analysis_cards/study.yaml --stage develop` |
| Final classification only | `mlcollider_script build_notebook --config analysis_cards/study.yaml --stage bdt --execute` |
| Final analysis including inference | `mlcollider_script build_notebook --config analysis_cards/study.yaml --stage full --execute` |

The last two rows are alternatives. Both use held-out data. Select models
and cuts on validation data only. The generic workflow freezes all scan
points before scoring the test events. Do not retune on displayed results.
If an execution stops, check the access history before retrying. An
interruption after scoring does not undo exposure to the test set.

### Reproduction commands

Keep the original run intact. Copy the complete run directory to a private
location and enter the copy. Obtain the original digest from a separate,
trusted record. Use the Python environment for that run. Only open trusted
packages, since saved models and extensions can execute code.

Use the **scripts inside the copied run** for these commands. Replace
`SAVED_SHA256` with the saved digest. In PowerShell replace the initial
`"$python"` with `& $python`.

```bash
"$python" scripts/reproduce.py verify --digest SAVED_SHA256
```

Check the freeze verification and the environment, reference and input
diagnostics. A successful integrity check can coexist with missing
retraining inputs. Stop on a digest mismatch. Never regenerate the digest
to make a changed package pass.

| Action | Purpose | Requirement |
|---|---|---|
| `verify` | Check the frozen files and report diagnostics | Trusted digest |
| `replay` | Evaluate a full or bdt run again | Trusted run and compatible environment |
| `retrain` | Train again from the recorded inputs | Restore matching input bytes |
| `notebook` | Rebuild a full or bdt notebook | Restore matching input bytes |

Choose the action you need. For example, to replay a full or bdt run after verification:

```bash
"$python" scripts/reproduce.py replay --digest SAVED_SHA256
```

Keep the original `reproducibility.expected_environment` file separately
when configured. Restore the exact bytes at the path recorded with its SHA-256
in `environment.json`. Relative paths start at the run copy. Absolute paths
stay fixed even for files inside the original workspace. Verify reports the
reference separately. Diagnostics alone cannot guarantee retraining. The
runner still checks Python, packages, machine, platform and thread settings.

Before retraining or rebuilding a notebook, inspect `inputs.json`.
Restore each **relative** input path under the copied run root and verify
its bytes. For instance, copy the two original toy CSVs to `inputs/toy/`
inside the run copy. Absolute paths require the original mount. Run
`verify` again. Compare assignments, ordered matrices and model parameters
before interpreting differences in scores. Matching seeds alone do not
guarantee identical results across platforms.

For linked workspaces set `ML_COLLIDER_ACCESS_DIR` to the same private
ledger directory before the first execution. Use one writer at a time.
Keep the access history with the study and disclose repeated access.
Missing history leaves prior test exposure unknown.

## Parameter reference

| Setting | How to use it |
|---|---|
| `split.train_fraction`, `validation_fraction`, `test_fraction` | Default 0.60 / 0.20 / 0.20 after preselection. Use positive fractions summing to one. |
| `split.random_seed` | Default 42. Separate from the classifier seed. |
| `split.strategy` and `split.stratify_by` | Default strategy `default` stratifies by `[class]`. For `stable_hash_v1` explicitly set `stratify_by: []`. Hash membership is approximate in proportion. Its seed changes training order, not membership. |
| `split.group_by` | Use a globally stable identifier for related events. Exclude it from features. A file hash and row number cannot link re-exported variants. |
| `split.cache_dir` | Use a new directory for a deliberate protocol change. Investigate mismatches before replacing an existing split. |
| `classifiers.list` | Set parameters on each enabled entry. Use either `random_state` or `random_seed` per estimator. Without an override the model inherits `bdt.random_seed`, then 42. |
| `bdt` | An empty classifier list uses this block for a single XGBoost model. With an explicit list, inspect the effective plan for inherited settings. |
| `cut_optimization.mode` | `common` uses one threshold across points. `per_point` chooses one per point. Set the mode explicitly and review the objective and scan grid. |

For the complete card layout see the [template](../skills/ml-collider/assets/TEMPLATE.yaml).
For the detailed input contract see [intake](../skills/ml-collider/references/intake_contract.md).

## Troubleshooting

| Symptom | What to do |
|---|---|
| Skill installed, imports fail | Confirm the analysis interpreter. Installation without `--venv` copies files only. `--check` verifies files, not packages. |
| Agent cannot find the Skill | Check the target directory and start a fresh session. Give it the full path to `SKILL.md`. |
| Windows path warning or failure writing a long prediction filename | Use a short private workspace and study name. For the demo, pass `--workspace`. For source tests, [shorten the temporary path](installation.md#install-from-source). Keep failed attempts for diagnosis. |
| Missing rate or conflicting role | Return to the inventory and verify the source with the researcher. Leave unknown values unset. |
| Stale confirmation or existing plan file | Use a new review filename and obtain approval for the changed domains. |
| Split or shared-event conflict | Check grouping keys and sample identity across points. Revisit the split strategy before fitting. |
| Verification succeeds but retraining fails | Check all diagnostics, restore the original inputs and match the recorded environment. |

For upgrades, recovery and removal see [Installation](installation.md#alternative-installations).
