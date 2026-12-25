# Reproducing a collider study

An independent implementation starts from a research question and data.
Object definitions, event grouping, feature construction, normalization and
model selection may differ. Compare the decisions and their provenance before
interpreting any numerical difference. A fixed-study recomputation starts
from the reviewed card, exact input bytes, code and frozen decisions.

## Before opening the test sample

Review the [study definition](skills/ml-collider/references/studies.md).
Record file roles and hashes, physical groups, preselection, features, split
membership and order, seeds, effective parameters, threads and dependency
versions. Select classifiers and cuts on validation data. Freeze every point
before evaluating any test events. Use the development stage for validation
only. A classification endpoint exposes test scores.

A `develop` freeze is validation-only. Verify checks integrity and retrain
repeats development. There is no executable study notebook. Replay and
notebook rebuild are blocked before scoring. For final evaluation, explicitly
run `run_analysis.py --stage full` with the approved card in the original
workspace. This trains and freezes again in a new directory. Preserve the
access history. Earlier packages carry their own scripts and may expose test
data from development via replay, retraining or notebooks. Keep old freezes
intact and check their stage and provenance before use.

## Work inside a trusted run directory

Preserve an independent copy of the SHA-256 of `freeze.json` at freeze time.
Check the origin of the package and inspect its Python code and extensions
before running anything. A digest stored beside the files alone cannot
establish their provenance. Use the recorded analysis interpreter as `python`
and replace SAVED_SHA256 with the retained value.

~~~bash
python scripts/reproduce.py verify --digest SAVED_SHA256
python scripts/reproduce.py replay --digest SAVED_SHA256
python scripts/reproduce.py retrain --digest SAVED_SHA256
~~~

Run each command separately. Stop and investigate unexpected differences.

| Action | What to check |
|---|---|
| verify | Checks the freeze and recorded files. Read the separate diagnostics for Python, platform and package agreement, and for original input availability. Either may be false even on exit zero. |
| replay | For full or bdt only. Scores frozen test matrices with saved models and decisions. Full studies also regenerate inference outputs. Original event files can be absent. |
| retrain | Requires every input in `inputs.json` with matching bytes. Runs the recorded study again from its snapshot, preserving the recorded stage. |

Keep the original `reproducibility.expected_environment` file separately
when configured. Restore the exact bytes at the path recorded with its SHA-256
in `environment.json`. Relative paths start at the run copy. Absolute paths
stay fixed even for files inside the original workspace. Verify reports the
reference separately. Diagnostics alone cannot guarantee retraining. The
runner still checks Python, packages, machine, platform and thread settings.

Restore relative paths under the package and absolute paths at the original
mount. Check both requirements files and study-specific dependencies. Preserve
extension code, tests and declared dependencies. Keep access logs with copies.
Repeated evaluations reuse test information and cannot count as independent
held-out evidence. Never tune from a replay.

Compare membership and row order, matrix hashes, actual parameters, validation
choices, test scores, cuts and per-process yields separately. Record paths,
timestamps and code changes apart from numerical differences. A successful
command does not compare all outputs. Hardware, library builds and threading
can change floating-point results across platforms even with fixed seeds.
See the [manual](docs/user-manual.md) for package handling and limitations.
