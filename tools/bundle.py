"""Explicitly update or verify the reviewed Skill lock."""
import argparse
from pathlib import Path
import sys

SKILL = Path(__file__).resolve().parents[1] / "skills/ml-collider"
sys.path.insert(0, str(SKILL / "scripts"))
import skill_bundle as bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write:
        (SKILL / bundle.LOCK_NAME).write_bytes(bundle.lock_bytes(SKILL))
    errors = bundle.verify_from_lock(SKILL)
    if errors:
        parser.error(str(errors))
    print("Skill inventory verified")
