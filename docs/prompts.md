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

See the [Skill procedure](../skills/ml-collider/references/prompts.md) for source declarations, conflicts and approval.
