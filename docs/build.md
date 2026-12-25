# Source checks and installation asset

Run from a clean source checkout using the analysis interpreter. The Skill
contains the only runtime source, card template and dependency lists.
Keep both license files identical. Review edits against the explicit FILES
inventory in skills/ml-collider/scripts/skill_bundle.py. After reviewing an
intentional change, run `python tools/bundle.py --write` and inspect the lock
diff. Verification never updates the lock. Commit reviewed changes before
release checks. Use a private marker list and output directory outside Git.

~~~bash
python tools/bundle.py --check
python skills/ml-collider/scripts/verify_skill.py
python -m unittest discover -s tests -v
python tools/verify_workflow.py --release --initial --markers "$MARKERS"
python tools/build_release.py --version "$VERSION" --output "$OUT"
~~~

Release checks discover the reviewed tests without running them. Keep the
reviewed identities in tools/verify_workflow.py current when moving tests.
Run the suite separately to check outcomes. New cases may be added freely.

Use --initial for a first publication with a single root commit. Review the
tracked list and author metadata independently. Compare a second build from
a fresh checkout. Distribute one installation ZIP and its SHA-256 file.
Source remains in Git. See [first-use checks](acceptance.md).
