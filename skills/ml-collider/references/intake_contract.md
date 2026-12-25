# Intake contract

## Section 1 required

- complete displayed file inventory and explicit user-confirmed roles;
- `intake.mode`: complete MG5 or standalone;
- LHE/LHCO/Delphes ROOT/CSV/Parquet format;
- model, production/decay, final state, collider energy;
- scan parameter and points;
- requested preselection;
- BDT seed and event cap, or explicit acceptance of defaults.
- `confirmed_by`, file-role confirmation, and training-setting confirmation.

## Section 2 required

- exact `N_S` and `N_B` formulas;
- cross section for every process and scan dependence;
- cross-section stage (`before_decay` or `after_decay`) and exact source;
- branching and normalization factors, with duplication check;
- source/provenance for every nontrivial factor;
- luminosity unit and conversion;
- significance formula and target values;
- common or per-point score threshold;
- optimization objective and cut range.
- explicit normalization and formula confirmations.

## Section 3 required

- requested quantity and physical interpretation;
- x/y variables, labels, units, linear/log scales and ranges;
- desired curves, reference comparison, and styling constraints.

For planned full inference, stop before training when any required field
is absent. Return a concrete missing-input list. Do not guess physics numbers.
Reserve bdt for an explicitly requested classification endpoint because it
exposes held-out test metrics.

The notebook must show the per-process numeric substitution:
`sigma × BR × normalization × preselection efficiency × BDT efficiency ×
luminosity conversion = events`.
