# Maintaining MLCollider

Read README.md, REPRODUCIBILITY.md and docs/build.md first. Edit runtime
code only under skills/ml-collider. Keep tools and tests outside the Skill.
For studies follow skills/ml-collider/SKILL.md and the selected card. Preserve
explicit approval, event isolation, shared splitting, validation-only selection
and the common freeze before test access. Review protocol changes separately.

Use synthetic fixtures in isolated workspaces. Never commit user data, cards,
identifiers, credentials, models, plots, notebooks or private validation logs.
Review every lock change. Run the test suite and tools/verify_workflow.py
before handoff. Resolve hygiene advisories before distribution. Publication
requires independent review and explicit authorization.
