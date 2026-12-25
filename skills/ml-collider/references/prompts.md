# Start a study with MLCollider

## Minimal

Use ml-collider to inventory my standalone samples in INPUT_PATH for STUDY.
I want a full study. Keep the workflow presets. Show missing facts and
the effective plan before asking for one approval. Wait before training.

## Custom

Use ml-collider for STUDY at INPUT_PATH in mg5 mode. My process is PROCESS
at ENERGY. Scan PARAMETER at POINTS. I want full inference.
Review the plan with me before training.

Optional analysis settings (delete any line to inherit the card or presets)

- Split fractions 0.60 / 0.20 / 0.20, strategy default, seed 42, stratify_by [class].
- Event grouping by the existing global column event_group.
- XGBoost model seed 17, max_depth 4, early_stopping_rounds 20.
- Cut objective minimize_required_luminosity, target_sigma 5, mode per_point,
  min 0.05, max 0.99, step 0.01.
- Execution threads for XGBoost (n_jobs) 2.
- Additional requirements or physical inputs as needed.

Only request event_group when present and compatible with the selected split.
Provide confirmed roles and physical facts up front when known. The agent
must flag conflicts with an existing card. A request is never approval.
For shared events an alternative is stable_hash_v1 with stratify_by [].
It uses approximate fractions. Its seed changes training order, not membership.

## Agent procedure

Keep the original request privately. Populate the draft using the supported
YAML fields. Skip blank optional inputs, null and unfilled placeholders.
Preserve 0, false and []. Never infer intent from equality to defaults.
If a supplied card conflicts with a request or a physical fact, list all
conflicts together and wait. Never edit a frozen study to change its results.

Record origins in a separate private YAML file. Use paths into the drafted
card and the exact typed values. Mark inherited template fields as template,
specified card fields as card, suggestions as agent, requests as user.
Omitted origins are unknown except for program defaults. Example for a
partial request with explicit classifier parameters and an inherited split

    /classifiers/list/0/params/random_state: {source: user, value: 17}
    /split/random_seed: {source: template, value: 42}

For an explicit classifiers.list set hyperparameters on the relevant
entry in classifiers.list, not on the fallback bdt block. Choose only one
of random_state and random_seed per model. Otherwise its seed inherits
bdt.random_seed and finally 42. Do not change the split seed implicitly.
Treat a request that disagrees with the effective constructor as unresolved.
Only include entries applicable to this draft. Run from the private workspace
with scripts relative to this Skill

    python scripts/run_analysis.py --stage review --config analysis_cards/STUDY.yaml --endpoint full --review-file plan.json --declarations origins.yaml

Choose bdt only for a classification endpoint. The report checks declarations
against the draft. It does not apply overrides or approve values. Keep the
request, draft, declarations, plan, explicit reply and approved card together.
Use a fresh report path after a change. Preserve each report privately.
Report every enabled estimator, its actual constructor settings and sources.
Where a model inherits a seed, distinguish it from the split seed.
Distinguish the requested settings from observed counts, effective thread
usage, fitted parameters and selected thresholds recorded after running.
