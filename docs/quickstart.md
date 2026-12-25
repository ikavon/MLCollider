# Quickstart | Your first notebook

[Installation](installation.md) · [User Manual](user-manual.md)

Installation copies only the Skill by default. Use `--python` to check an
existing interpreter or `--venv` to create a new environment. Run this
synthetic check once per new environment before real data. The remaining
teaching exercises are optional.

## Ask your agent to run the example

After [installing once](installation.md), open a new agent session in an
empty, writable folder. Send this message.

> Use MLCollider to run the built-in Quickstart in this folder.
> Open the executed notebook or give me its path, and summarize the results.

The agent should run the installed `demo.py`. No personal data or physics
inputs are needed. Only the built-in synthetic example approves its own
settings. If the agent starts writing a new analysis program, stop and ask
it to load the installed `ml-collider` Skill instead.

**Success** means the program reports `Synthetic demo verified` and
the agent can point you to an executed notebook under
`.quickstart/demo-…/toy/output/`. Open it in a notebook viewer. Look
for the classifier scores, selected cut and estimated yields. The
1,600 events and rates are fictional.

If the agent cannot find the Skill or Python, use
[the setup reference](installation.md#start-using-it). For an actual study,
go to [your own samples](user-manual.md#4-prepare-your-own-study).

## Optional exercise | Change one setting

Start in a second empty folder and ask the agent to prepare a draft.

> Use MLCollider to create a fresh synthetic study with demo.py --draft.
> Use that draft and its fictional inputs. Change only the XGBoost seed
> to 17 and keep the split seed at 42. Show me the plan before training.

Check that the plan lists the two files, keeps the fictional rates and
changes only the model seed. Resolve any open questions. If it is correct,
reply “I approve this plan. Run the full study and show me the notebook.”

Ask the agent to show the model setting in `resolved.json` and the split
seed in `split_audit.json`. They should be 17 and 42. A changed seed
need not produce a visibly different plot.

---

## Manual checks

Use these steps if you prefer the command line or want to diagnose
a failed example. You can run them without an agent.

## Set the paths once per terminal

Start with the [installed Skill and analysis environment](installation.md).

These examples assume Pi and a dedicated environment called `mc-env`.
For another client, replace `$skill` with the
[matching directory](installation.md#choose-your-agent). Use a short,
private workspace outside the extracted ZIP and installed Skill.

**PowerShell**

```powershell
$python = "$HOME/mc-env/Scripts/python.exe"
$skill = "$HOME/.pi/agent/skills/ml-collider"
$work = "$HOME/mc-work"
& $python "$skill/scripts/verify_skill.py"
& $python "$skill/scripts/check_environment.py" --reference
```

**Bash**

```bash
python="$HOME/mc-env/bin/python"
skill="$HOME/.pi/agent/skills/ml-collider"
work="$HOME/mc-work"
"$python" "$skill/scripts/verify_skill.py"
"$python" "$skill/scripts/check_environment.py" --reference
```

Check for `SKILL VERIFIED` and empty `errors` and `different_pins` lists.
If a check fails, use [Troubleshooting](user-manual.md#troubleshooting)
before continuing.

### Run the automatic example

PowerShell

```powershell
& $python "$skill/scripts/demo.py" --workspace $work
```

Bash

```bash
"$python" "$skill/scripts/demo.py" --workspace "$work"
```

Each invocation creates a new `.quickstart/demo-…` folder under the workspace.
Use the folder named in this run's output. The script generates 800 signal
and 800 background events, inventories them and executes the notebook.
It approves only its own generated example. It never takes your event files.

### Inspect the result

Wait for `Synthetic demo verified. Open` followed by an absolute path.
Open that `_SECTION123.ipynb` in a notebook viewer. The results are
already saved. You do not need to rerun the cells.

| Check | Where to look | Expected result |
|---|---|---|
| Did the model train? | First notebook section and `section1_bdt_summary.csv` | XGBoost using features `x` and `y` |
| Which rows were held out? | `toy_point_1/split_assignments.csv` in the run directory | 960 train, 320 validation, 320 test |
| Were the rates supplied? | `section2_quantity_audit.csv` | All rows marked `KNOWN` |
| Which cut was chosen? | `selected_bdt_cuts.csv` | A validation-selected cut for the toy point |
| Where is the final estimate? | `yields_and_reach.csv` | A nonempty result using fictional rates |

The run directory sits next to the notebook under `toy/output/toy_notebook_…/`.
Keep that directory intact. This small exercise uses one XGBoost model
with 24 trees. It deliberately differs from the general study template.
Exact scores can vary across environments.

### Prepare an unapproved draft

Make a fresh draft. Leave the completed run above untouched.

PowerShell

```powershell
& $python "$skill/scripts/demo.py" --workspace $work --draft
```

Bash

```bash
"$python" "$skill/scripts/demo.py" --workspace "$work" --draft
```

The final line gives the path to `analysis_cards/toy.yaml`. Open the
**parent of analysis_cards** as the workspace in a new agent session.
You should see `inputs/toy/` and the card. No model has been trained.
Continue with the [manual review steps](user-manual.md#inspect-a-plan-without-training).
