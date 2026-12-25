# Running a generic study

Run commands from the workspace. With an installed skill, replace scripts/
with the installed script directory. Use a new study name for each analysis.
Run `python scripts/demo.py` for a fictional, unattended example.

## Environment

Use a dedicated interpreter or check a compatible existing environment.
Run commands with that interpreter. Replace scripts/ with the skill script
directory when installed separately.

```sh
python -m pip check
python scripts/check_environment.py --config analysis_cards/study.yaml
```

Omit --config before a card exists. The JSON report lists installed versions
and import errors. Different core pins are reported in different_pins.
Use --reference to fail on those differences too. A successful probe only
checks distribution versions and selected imports. Run the synthetic demo
and relevant study tests to verify behavior. Review requirements.txt before
installing in a new environment. Keep the installation commands with the study.

For Delphes ROOT install uproot and awkward using the constraints in
requirements-optional.txt. For sklearn explanation plots select shap from
that file and check with --extra shap. For DNN install a PyTorch build for
your platform. The checker accepts repeated --extra flags (root, shap, dnn).
It detects standard ROOT inputs and enabled DNN models from a card.
The optional list groups independent features. Install only what you use.

A trusted extension may declare `requires: ["scipy>=1.9"]` alongside source.
Use distribution names with optional version constraints. URLs, markers
and extras are rejected. The runner checks these requirements before loading
the extension. The checker reads metadata without importing study modules.
Review package sources and run extension tests independently. Local Python
helpers still belong in dependencies.

For a frozen run inspect environment.json for the Python version, architecture,
thread settings, loaded numerical libraries and study requirements. Thread pool
information is a snapshot at capture time. It cannot prove actual training
parallelism. The packaged requirements.txt describes the generic reference.
Use environment.lock.txt as an inventory of the actual installed distributions,
including transitive and possibly unrelated packages. Review the inventory
before rebuilding in a fresh environment with matching Python and platform.
Platform-specific binaries, Conda build choices and local sources may require
additional records. Check the restored versions against environment.json.
Keep local paths and environment files private.

## Review

Start with `python scripts/new_study.py --name study` or inventory events
with `python scripts/prepare_inputs.py --name study --mode standalone --input inputs/study`.
Use mg5 for complete generator directories. Review the draft in study/output/intake
and save the selected card under analysis_cards/study.yaml. The inventory binds
file bytes and formats. Keep event paths relative to the workspace. Never merge
drafts automatically. Confirm roles, production and decay, energy, feature list,
preselection, model settings and split. Clear affected confirmations on edits.
Record the reviewer and note. Review the quantity audit before a full run.
Leave unavailable rates unset. For planned full inference, stop before training.
Use bdt only for an explicitly requested classification endpoint.

### Binding reviewed decisions

With the final input files and extension sources present, run
`python scripts/run_analysis.py --config analysis_cards/study.yaml --stage review`.
This prints candidate hashes only. Compare the actual files, roles and
scientific settings with the researcher. After explicit approval copy the
approved entries to intake.confirmation_hashes and set the matching Boolean
fields, reviewer and note. Older generic cards need this review before reuse.
Preserve old cards. Never refresh a stale hash automatically.

The four bindings cover file content and roles, training and event preparation,
normalization, and formulas including decision objectives. Only the first two
are required for bdt. Edits invalidate the changed domains at validation time.
Moving identical event bytes or changing a plot title preserves the bindings.
Hashes detect edits and do not authenticate the reviewer.

### Shared samples

Declare common or per_point explicitly in experiment cards. Common mode
minimizes the equally weighted mean required luminosity over all points
on the declared grid. Keep the existing defaults for earlier comparisons.
Before fitting, the generic runner verifies consistent train, validation and
test assignments across the scan for every shared source row and group.
When re-exporting or correlating events supply a globally stable group_by
column excluded from features. File hash plus row number cannot link variants.

For a new protocol use split.strategy stable_hash_v1 with stratify_by: []
and a new cache directory. Membership uses the first 64 bits of SHA-256
of the string group identifier or event key modulo 10000, with cumulative
fraction thresholds. Fractions are approximate. Rows sort by event key
before the single seeded training permutation. Keep group types stable.
Require both classes and every process in each split. Rebuild comparisons
when changing strategies. Cache hits recompute membership and order.

### Test contact

Keep .ml-collider-access/ private. For linked workspaces and copied packages
set ML_COLLIDER_ACCESS_DIR to the same private directory before executing
commands. Use one writer at a time. access.jsonl records attempts, scoring
completion or failure and separate report completion. Review known overlaps
by event key. Missing records, unrelated workspaces, different encodings
and unobserved earlier access leave history unknown. An interrupted report
does not undo test exposure. A successful verify confirms frozen integrity.
Review its separate environment and retraining input diagnostics.

## Trusted Python

An optional declaration in the card can replace the empty extensions list.

```yaml
extensions:
  - name: separation
    kind: feature
    source: separation.py
    inputs: [x, y]
    unit: GeV
    params: {}
```

For two energy measurements in GeV, create inputs/study/separation.py.

```python
def compute(data, params):
    return (data.x - data.y).abs()
```

For x=3 and y=7 check that the result is 4 GeV. Include separation in
bdt.include_features if using a feature whitelist. A selection uses kind
selection, unit '1' and a Boolean Series. Both preserve the input event index.
Declarations run in order before built-in cuts. Feature and selection
callbacks must be deterministic per event. The runner checks reordered
batches, partitions and replacement of neighbours with temporary indices.
It also places fixed events from the first sample in later samples and vice
versa using up to 64 context rows per callback. Only declared inputs enter
these batches. Boolean masks and integers must match exactly. Float features
allow a relative difference of eight machine epsilons of the original dtype
with zero absolute tolerance. Test extensions on synthetic events first.
These probes cannot prove locality of arbitrary Python. Reader authors
must test a physical event in isolation and in different files, allowing
multiple objects inside one event. Keep fitted transformations inside
training pipelines fitted only on training rows. Use finite values and test
each formula independently. The loader runs trusted Python with local permissions.
Declare local Python helpers with `dependencies: {kin: lib/kin.py}`. The
runner exposes the module as `kin` to compute. Declare test scripts with
`tests: [test_kin.py]`. Paths are relative to inputs/<study>/. Run those
tests independently. The package preserves them without executing them.
Keep helpers self-contained. Dynamic imports and undeclared data files cannot
be recovered automatically. A changed event extension, helper, declared test,
parameter or Python package version invalidates its split cache. Select a new
cache directory after reviewing the change. Older extension caches lack this
identity and require regeneration.

### Physics callbacks

A normalization callback supplies one dimensionless multiplicative factor per
point for exactly one sample. Use unit '1' and leave the sample's ordinary
normalization_factor at unity. Allowed inputs are point, cross_section_fb and
branching_factor. The runner still applies cross section and branching fraction
once each. Return a finite nonnegative number. The same frozen factor enters
validation and evaluation. For a fixed factor prefer normalization_factor with
normalization_factor_source in the sample itself.

An inference callback receives a dictionary containing only its selected keys
from point, selected_bdt_cut, signal_events_per_ab and background_events_per_ab.
It adds inference_<name> and its unit to yields_and_reach.csv. Return None for
an undefined result. Undefined cuts or rates propagate as missing values.
For example, use the following declaration and ratio.py to report S/B.

```yaml
extensions:
  - name: ratio
    kind: inference
    source: ratio.py
    inputs: [signal_events_per_ab, background_events_per_ab]
    unit: "1"
    params: {}
```

```python
def compute(data, params):
    b = data["background_events_per_ab"]
    return data["signal_events_per_ab"] / b if b > 0 else None
```

### Validation objectives

By default inference runs at the primary frozen cut. To choose a cut for
the ratio callback above, add this field inside its declaration.

```yaml
optimize:
  direction: max
  relative_tolerance: 0.001
  grid: [0.0, 0.25, 0.5, 0.75]
```

Set cut_optimization.mode to per_point and cut_optimization.objective to
the primary callback name. Each optimized callback supplies its own increasing
grid in [0, 1] in place of the default luminosity scan. Validation excludes
zero background and undefined values. The runner chooses the smallest cut
within relative_tolerance times the absolute optimum of the min or max.
Every objective needs a finite candidate. All cuts freeze together before
testing. Callbacks must be deterministic and handle undefined test rates.
Inspect validation_cut_scan.csv and objective_yields.csv for the validation
choices and per-sample test substitutions. Set plot.kind to inference to
plot the primary callback. Document why the chosen objective is meaningful.

### Study readers and model conventions

For custom object reconstruction declare one trusted reader with kind reader
and inputs [path]. The function compute(data, params) reads data["path"] and
returns a pandas DataFrame and a positive Python int counting all generated
events in that file. Include _source_event with strictly increasing zero-based
integer positions in the original file, preserving gaps after selection.
Return only feature columns alongside this identity. Document units, test
object definitions and preserve the original event order. Disable built-in
W tagging and leave max_events_per_file null. Ordinary feature and selection
callbacks still run after reading. The runner binds hashes, samples and
labels and calls prepare_splits. A sample may supply an integer stratum
for the nbkg column. Event weighting requires separate support.

For two-class XGBoost multi:softprob set num_class to 2 and explicitly set
signal_index to 0 or 1 in classifier params. Exported class 1 always means
signal. Optional classifiers.native_contributions saves XGBoost test-set
contributions for the selected iteration range, their mean absolute ranking
and the raw margin additivity check. See the source checkout for extension tests.

### Reading a frozen study

Inspect analysis_cards/study.yaml and resolved.json before loading a model.
The settings and sources fields map JSON paths to authored or default values.
Each point lists the actual classifiers, their constructor values and origins,
transforms, feature order, validation scores, normalization and selection.
The decisions list gives the selected cuts. A model source starting with /
references a field in the study card. With an explicit classifiers.list the
individual params control training. Seeds, n_jobs and XGBoost early stopping
can inherit from bdt. Without a list, bdt defines a single XGBoost model.
Library parameters that defer to native defaults may be null. See each
frozen_booster.json for the actual booster configuration and environment.json
for package versions. The freeze covers these files and declared Python sources.

## Decisions and reproduction

Use `python scripts/run_analysis.py --config analysis_cards/study.yaml --stage develop`
to freeze a fully confirmed validation scan without scoring test events.
Use `python scripts/build_notebook.py --config analysis_cards/study.yaml --stage full --execute`
for a fresh full run. The bdt stage exposes test metrics. Choose it only
as a classification endpoint. For planned full inference with missing facts
stop at inventory and review. Use develop only with a complete generic card.
Isolate independent experimental repeats. Share the private access ledger
within each repeat and keep cross-repeat tracking with the evaluator.
Each new run has its own freeze. Never retune on displayed results.

The run directory is private. It contains event-level state, fitted objects,
environment records, a source snapshot and the card. Preserve it
intact and keep the digest from freeze.sha256 separately. Use a trusted copy
and the recorded environment. Joblib and extension files can execute Python.
A `develop` freeze is validation-only. Verify checks integrity and retrain
repeats development. There is no executable study notebook. Replay and
notebook rebuild are blocked before scoring. For final evaluation, explicitly
run `run_analysis.py --stage full` with the approved card in the original
workspace. This trains and freezes again in a new directory. Preserve the
access history. Earlier packages carry their own scripts and may expose test
data from development via replay, retraining or notebooks. Keep old freezes
intact and check their stage and provenance before use.

Keep the original `reproducibility.expected_environment` file separately
when configured. Restore the exact bytes at the path recorded with its SHA-256
in `environment.json`. Relative paths start at the run copy. Absolute paths
stay fixed even for files inside the original workspace. Verify reports the
reference separately. Diagnostics alone cannot guarantee retraining. The
runner still checks Python, packages, machine, platform and thread settings.

Choose commands from the copied run directory. The full list applies to full and bdt only.

```sh
python scripts/reproduce.py verify --digest SAVED_SHA256
python scripts/reproduce.py replay --digest SAVED_SHA256
python scripts/reproduce.py retrain --digest SAVED_SHA256
python scripts/reproduce.py notebook --digest SAVED_SHA256
```

Replace SAVED_SHA256 with the saved value. Restore the paths in inputs.json
before retraining or regenerating a notebook. External absolute paths require
the original mount. Use the notebook command to preserve the sealed study.ipynb.
Verification covers frozen inputs to evaluation. Inspect subsequent reports
separately. Keep access.jsonl across repeats. Repeating a run after inspection
cannot restore test independence.
