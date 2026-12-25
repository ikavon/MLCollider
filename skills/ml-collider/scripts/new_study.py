#!/usr/bin/env python3
"""Create a new analysis card without overwriting existing work.

Run from your analysis workspace (or set ``ML_COLLIDER_PROJECT``). The card
template ships inside this skill's ``assets/`` directory, so the skill works
standalone wherever it is installed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from _paths import SCRIPTS_DIR, TEMPLATE_CARD, workspace_root


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("._-") or "new_analysis"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a ml-collider study card in the current workspace"
    )
    parser.add_argument("--name", required=True, help="Short study name")
    parser.add_argument(
        "--workspace",
        type=Path,
        help="Analysis workspace root (default: $ML_COLLIDER_PROJECT or cwd)",
    )
    args = parser.parse_args()
    name = slugify(args.name)
    workspace = (
        args.workspace.expanduser().resolve() if args.workspace else workspace_root()
    )
    cards_dir = workspace / "analysis_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    target = cards_dir / f"{name}.yaml"
    if target.exists():
        parser.error(f"Refusing to overwrite existing card: {target}")
    text = TEMPLATE_CARD.read_text(encoding="utf-8")
    target.write_text(
        text.replace('name: "replace_with_short_study_name"', f'name: "{name}"').replace("inputs/replace_with_study", f"inputs/{name}"),
        encoding="utf-8",
    )
    (workspace / "inputs" / name).mkdir(parents=True, exist_ok=True)
    print(f"Created: {target}")
    print(f"Input folder: inputs/{name}/")
    prefix = "& " if sys.platform == "win32" else ""
    print("Review the inventory first. Replace standalone with mg5 for a complete study.")
    print(f'{prefix}"{sys.executable}" "{SCRIPTS_DIR / "prepare_inputs.py"}" '
          f'--input "{workspace / "inputs" / name}" --name {name} '
          f'--output-dir "{workspace}" --mode standalone')
    print("After filling the card, review candidate hashes without training.")
    print(f'{prefix}"{sys.executable}" "{SCRIPTS_DIR / "run_analysis.py"}" '
          f'--config "{target}" --stage review')
    print("Use --stage validate for basic checks. For planned full inference, stop "
          "if cross sections or other required facts are missing. "
          "Use --stage develop for validation only with a complete generic card.")
    print("Notebook endpoints expose test results. Choose --stage bdt only for "
          "classification as the endpoint or --stage full for confirmed physics inference.")


if __name__ == "__main__":
    main()