#!/usr/bin/env python3
"""One-command release gate for the self-contained ml-collider skill.

Verifies that this skill directory is a clean, portable, distributable unit:

1. Structure — required files exist and the SKILL.md frontmatter / card
   template are well formed.
2. Privacy — no event data, trained models, plots, notebooks, or other result
   artifacts are bundled; no developer/user machine paths are hard-coded.
3. Self-containment — the scripts resolve their toolkit via ``_paths`` instead
   of assuming a parent repository layout.

Run from anywhere:

    python <SKILL_DIR>/scripts/verify_skill.py

Run repository release checks separately before distribution.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml


SKILL_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".venv", ".ipynb_checkpoints"}

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skill_bundle as sb  # noqa: E402

LOCK_NAME = sb.LOCK_NAME


def declared_files() -> list[str]:
    return list(sb.FILES)


TEMPLATE_KEYS = ("analysis", "intake", "scan", "samples", "bdt", "plot")

# Public skill packages must contain no event data or derived results.
BLOCKED_SUFFIXES = {
    ".csv", ".gz", ".gzip", ".h5", ".hdf5", ".ipynb", ".json", ".lhe",
    ".lhco", ".npy", ".npz", ".parquet", ".pdf", ".pkl", ".pickle",
    ".png", ".jpg", ".jpeg", ".root", ".pt", ".pth", ".onnx", ".zip",
    ".tar", ".tgz", ".bin", ".dat",
}
ALLOWED_TEXT_SUFFIXES = {"", ".md", ".py", ".txt", ".yaml", ".yml"}
# Machine/user path patterns that must not leak into a public skill.
PORTABLE_MARKERS = (
    r"/[Uu]sers/",
    r"/[Hh]ome/",
    r"[A-Za-z]:\\[Uu]sers",
    r"[A-Za-z]:\\[Pp]ython_projects",
    r"[A-Za-z]:\\[Hh]ome",
)


def iter_files():
    for path in SKILL_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def fail(message: str, failures: list[str]) -> None:
    failures.append(message)
    print(f"FAIL: {message}")


def check_structure(failures: list[str]) -> None:
    for relative in declared_files():
        if not (SKILL_ROOT / relative).is_file():
            fail(f"missing required file: {relative}", failures)

    skill_md = SKILL_ROOT / "SKILL.md"
    if skill_md.is_file():
        text = skill_md.read_text(encoding="utf-8")
        frontmatter = text.split("---")[1] if text.startswith("---") else ""
        for line in ("name:", "description:"):
            if line not in frontmatter:
                fail(f"SKILL.md frontmatter missing '{line.strip(':')}'", failures)

    template_path = SKILL_ROOT / "assets" / "TEMPLATE.yaml"
    if template_path.is_file():
        try:
            template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
            for key in TEMPLATE_KEYS:
                if key not in template:
                    fail(f"TEMPLATE.yaml missing key: {key}", failures)
        except Exception as exc:  # noqa: BLE001
            fail(f"cannot parse TEMPLATE.yaml: {exc}", failures)


def check_privacy(failures: list[str]) -> None:
    for path in iter_files():
        relative = path.relative_to(SKILL_ROOT)
        if relative.as_posix() == LOCK_NAME:
            continue  # the lock file is a manifest, not data
        suffix = path.suffix.lower()
        if suffix in BLOCKED_SUFFIXES:
            fail(f"blocked data/result artifact: {relative}", failures)
            continue
        if suffix in ALLOWED_TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for marker in PORTABLE_MARKERS:
                if re.search(marker, text):
                    fail(f"hard-coded machine/user path in {relative}", failures)
                    break


def check_self_containment(failures: list[str]) -> None:
    # The old design forwarded to a parent repo via parents[3].
    for path in (SKILL_ROOT / "scripts").glob("*.py"):
        if path.name == "verify_skill.py":
            continue  # this checker itself mentions the pattern in its source
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "parents[3]" in text:
            fail(f"{path.name} still reaches into a parent repo (parents[3])", failures)
    paths_py = SKILL_ROOT / "scripts" / "_paths.py"
    if paths_py.is_file():
        text = paths_py.read_text(encoding="utf-8", errors="ignore")
        if "SCRIPTS_DIR" not in text or "TEMPLATE_CARD" not in text:
            fail("scripts/_paths.py missing toolkit path constants", failures)


def check_bundle_integrity(failures: list[str]) -> None:
    for violation in sb.verify_from_lock(SKILL_ROOT):
        fail(f"bundle lock: {violation}", failures)


def main() -> int:
    failures: list[str] = []
    print("1/4 Structure")
    check_structure(failures)
    print("2/4 Privacy and portability")
    check_privacy(failures)
    print("3/4 Self-containment")
    check_self_containment(failures)
    print("4/4 Bundle integrity (content, not just presence)")
    check_bundle_integrity(failures)

    if failures:
        print(f"\nVERIFY FAILED: {len(set(failures))} issue(s)")
        return 1
    print("\nSKILL VERIFIED: CLEAN, PORTABLE, SELF-CONTAINED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
