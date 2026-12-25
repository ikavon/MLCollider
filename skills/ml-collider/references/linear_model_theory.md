# Linear models in collider classification

A short reference for the `logistic_regression` classifier included in
`run_analysis.py` and the card's `classifiers.list`.

## What it is

- `LogisticRegression` from scikit-learn, wrapped in a
  `Pipeline([("scaler", StandardScaler()), ("logistic_regression", ...)])`.
- It predicts `P(signal | features)` via a linear combination of features fed
  through the logistic function, so it is a **linear decision boundary**.
- It produces probability scores (`predict_proba`), so it plugs into the same
  AUC / score-distribution / cut-optimization machinery as the tree models.

## Why standardization

Linear models are sensitive to feature scale. Collider kinematic features
(transverse momenta, invariant masses, angles, logs of energy) span very
different ranges. Without scaling, the largest-magnitude raw feature can
dominate the fit regardless of physics relevance. The StandardScaler
(mean-zero, unit-variance) makes coefficient magnitudes comparable across
features.

## Feature importance for a linear model

Trees report `feature_importances_`; linear models do not. Here importance is
the absolute standardized coefficient magnitude `|coef_|`:

- larger `|coef_|` ⇒ the feature moves the signal probability more per
  standardized unit;
- the sign of `coef_` gives the **direction** (push toward signal or
  background), which a single-magnitude importance score hides — check the
  coefficient directly when the direction matters.

This is a linear model's own importance, not SHAP, and not causality.

## Caveats

- A linear boundary cannot capture interactions or strongly nonlinear
  separations that a boosted tree can. A worse linear AUC than the BDT is
  expected and informative as a baseline, not a bug.
- Coefficients are confounded under **multicollinearity** (correlated features
  share importance unpredictably). Do not over-interpret individual coefficient
  magnitudes without checking feature correlations.
- LR is a **regularized** linear classifier (`penalty`, `C`). Low `C` strongly
  shrinks coefficients toward zero; high `C` reduces regularization.
- `lbfgs` solver with `penalty: l1` is unsupported — use `saga`/`liblinear` if
  L1 is required in the card.
- AUC measures ranking, not discovery significance. Never present a linear
  score distribution as a physics result.

## How it compares in the workflow

- It appears automatically in `classifier_comparison.csv` / `classifier_comparison.png`
  and the per-point summary once enabled.
- The primary classifier (card `classifiers.default`) drives Section 2/3 cut
  optimization regardless of model type, so you can optimize cuts on the linear
  baseline if you set it as default.
- SHAP is not generated for linear models; interpretation is via coefficients.