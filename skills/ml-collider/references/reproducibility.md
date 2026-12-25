# MLCollider numerical protocol v2.2

After fixed preselection the default split is 60/20/20 with seed 42 and
class stratification. Keep model seeds separate. Use prepare_splits and
reject stale membership or ordering. Save input and code hashes, ordered
matrices, constructor parameters, actual threads and environment. Compare
these before comparing aligned scores or yields. Seeds alone cannot
guarantee cross-platform equality.

Use validation for all model and threshold decisions. Freeze all points
before test scoring. Record repeated access. Preserve the freeze digest
independently. Changes of protocol require a new comparison baseline.
Consult the study guide for alternative strategies and extension limits.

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
