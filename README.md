# MLCollider

MLCollider helps a researcher and a coding agent turn collider event samples
into an executed Jupyter notebook. Inspect the event inventory, BDT features
and scores, then follow the chosen cut through per-process yields and
significance to the requested reach plot and numerical tables.

> Use ml-collider to inventory the standalone samples in inputs/study and
> propose a full study. Wait for my approval before training.

Replace `inputs/study` with your sample location.

## Install once

For a new environment follow the [installation guide](docs/installation.md)
first and run the synthetic self-check before using real data. If you already
have an analysis interpreter, add `--python PATH_TO_PYTHON` to the command below.

From the extracted installation ZIP or a source checkout, choose one row.
These commands copy the Skill only. They leave Python environments unchanged.

| Target | Bash | Windows PowerShell |
|---|---|---|
| Pi | `bash install.sh --target pi` | `python skills/ml-collider/scripts/install.py --target pi` |
| Codex | `bash install.sh --target codex` | `python skills/ml-collider/scripts/install.py --target codex` |
| Claude Code | `bash install.sh --target claude` | `python skills/ml-collider/scripts/install.py --target claude` |

Use `--venv NEW_DIRECTORY` to create an environment and install core dependencies. Save the
interpreter path. See [installation and verification](docs/installation.md)
for prerequisites, checksums and optional readers. Local checks cover Windows
with CPython 3.9.18. Target names select directories. Client discovery,
macOS and Linux require separate validation.

## Start in a writable folder

1. Try the [synthetic Quickstart](docs/quickstart.md) without research data.
   Open the executed notebook in `.quickstart/demo-*/toy/output/`.
2. For your own study, open a new agent session in a private workspace.
   Supply the sample path and your question. For example, add
   `Use model seed 17 and keep split seed 42`. See [requests](docs/prompts.md)
   and the [user manual](docs/user-manual.md) for MG5 and standalone inputs.
3. Review file roles, physics inputs, preselection, split, training and cut
   settings in the proposed plan. Resolve missing values and approve the
   applicable plan explicitly. Keep `analysis_cards/<study>.yaml`.
4. Open `<study>/output/*_SECTION123.ipynb` and the adjacent run directory.
   Check the audit tables and assumptions before interpreting a curve.
   A classification score alone cannot establish discovery sensitivity.

Keep inputs, cards, models, predictions and executed notebooks private.
Save the freeze digest separately. Read [reproducibility](REPRODUCIBILITY.md)
before using the frozen package. Inspect the [installed source](skills/ml-collider/scripts/)
and [Skill instructions](skills/ml-collider/SKILL.md). See [MIT license](LICENSE).
