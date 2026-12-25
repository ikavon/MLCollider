#!/usr/bin/env python3
"""One-command privacy, structure, and portability check for MLCollider."""

from __future__ import annotations

import argparse
import json
import re
import sys
import subprocess
from pathlib import Path

import yaml


PROJECT = Path(__file__).resolve().parent.parent
from bundle import SKILL, bundle

SCRIPTS = SKILL / "scripts"
SKIP_DIRS = {".venv", ".git", "__pycache__", ".ipynb_checkpoints"}
REQUIRED = [
    ".gitignore", ".gitattributes", "README.md", "LICENSE", "install.sh",
    "AGENTS.md", "REPRODUCIBILITY.md", "tools/verify_workflow.py",
    "tools/build_release.py", "tools/bundle.py",
    "docs/installation.md", "docs/quickstart.md", "docs/user-manual.md",
    "docs/acceptance.md", "docs/build.md", "docs/prompts.md",
] + ["skills/ml-collider/" + name for name in (*bundle.FILES, bundle.LOCK_NAME)]
SECTION_HEADINGS = [
    "Section 1 - Inputs, BDT training, scores, and variables",
    "Section 2 - Event yields, significance, and BDT-cut optimization",
    "Section 3 - Requested parameter-space result",
]

ALLOWED_JSON_NAMES = {bundle.LOCK_NAME}

# Public source packages must not contain event data or derived results.
BLOCKED_SUFFIXES = {
    ".csv", ".gz", ".h5", ".hdf5", ".ipynb", ".json", ".lhe", ".lhco",
    ".npy", ".npz", ".parquet", ".pdf", ".pkl", ".png", ".root",
}
ALLOWED_TEXT_SUFFIXES = {
    "", ".command", ".md", ".py", ".txt", ".yaml", ".yml",
}
# Private terms are local input. Never embed them in this distribution.
RISK_PATTERNS = {
    "personal path": re.compile(r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/(?:home|Users)/)(?!you/)[^/\\\s]+"),
    "local drive path": re.compile(r"(?i)(?<![?\w])[a-z]:[\\/]+[^/\\\s]+[\\/]"),
    "email address": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    "possible credential": re.compile(
        r"-----BEGIN (?:\w+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-)[\w-]{20,}"
        r"|(?i:\b(?:api_key|access_token|password|secret_key)\s*[:=]\s*['\"]?[\w./+=-]{12,})"),
    "non-English text (review)": re.compile(r"[\u3400-\u9fff]"),
}


def read_markers(path):
    if path is None:
        return ()
    path = path.expanduser().resolve()
    if path == PROJECT or PROJECT in path.parents:
        raise ValueError("Keep the private marker list outside the checkout.")
    terms = tuple(line.strip().casefold() for line in path.read_text(encoding="utf-8-sig").splitlines()
                  if line.strip() and not line.lstrip().startswith("#"))
    if not terms:
        raise ValueError("The supplied marker file contains no terms.")
    return terms


def release_findings(path, markers):
    rel = path.relative_to(PROJECT).as_posix()
    if path.is_symlink() or any((PROJECT / parent).is_symlink() for parent in path.relative_to(PROJECT).parents):
        yield "symbolic link"
        return
    if (rel.startswith("analysis_cards/")
            or rel.startswith("docs/examples/") and path.suffix == ".txt"
            or rel.startswith("examples/")):
        yield "study material pending publication review"
    if path.name.lower().startswith(".env") or path.suffix.lower() in {".key", ".pem", ".pfx", ".p12"}:
        yield "possible credential file"
        return
    if (rel.startswith(("inputs/", "results/", "outputs/"))
            or {"split_cache", "output", "intake", ".quickstart", ".ml-collider-access"} & set(Path(rel).parts)):
        yield "local research workspace"
    if path.suffix.lower() not in ALLOWED_TEXT_SUFFIXES | {".json", ".sh", ".ps1", ".toml", ".gitignore", ".gitattributes"}:
        yield "unreviewed file type"
        return
    if path.stat().st_size > 2_000_000:
        yield "oversize file requiring review"
        return
    try:
        content = rel + "\n" + path.read_text(encoding="utf-8")
    except UnicodeError:
        yield "non-UTF-8 content"
        return
    if "\0" in content:
        yield "binary content"
    for reason, pattern in RISK_PATTERNS.items():
        if pattern.search(content):
            yield reason
    folded = content.casefold()
    if any(term in folded for term in markers):
        yield "private marker"


def check_release_git(items, initial):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(PROJECT), *args],
                                       stderr=subprocess.DEVNULL).strip()
    try:
        if git("rev-parse", "--show-prefix") or git("status", "--porcelain", "-z"):
            items.append("release requires a clean standalone Git checkout")
        if any(row.startswith(b"160000 ") for row in git("ls-files", "--stage", "-z").split(b"\0")):
            items.append("submodule payload requires separate review")
        if initial and (git("rev-parse", "--is-shallow-repository") != b"false"
                        or git("rev-list", "--all", "--count") != b"1"
                        or len(git("rev-list", "--parents", "-n", "1", "HEAD").split()) != 1):
            items.append("initial publication requires one root commit and no other reachable history")
    except (OSError, subprocess.CalledProcessError):
        items.append("unable to verify Git release state")


#: Directories skipped when falling back to a filesystem scan: workspace
#: data and artifacts are never release candidates anyway
DATA_DIRS = {"inputs", "output", "outputs", "split_cache", "intake", "replay",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", "node_modules"}


def releasable_files():
    """The release set: files that would actually go into a release.

    The check used to rglob the whole tree, so the event files under
    inputs plus all run artifacts were counted as "privacy violations":
    independent runs reported thousands of items, burying the only real problem
    (one missing REQUIRED file) under hundreds of lines of noise and making
    readers think a run itself had failed. Version control now decides: whatever
    git does not ignore is exactly what is meant to go public.
    """

    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT), "ls-files", "--cached", "--others",
             "--exclude-standard", "-z"],
            capture_output=True, check=True, text=True, encoding="utf-8")
        names = [line for line in result.stdout.split("\0") if line]
        paths = [PROJECT / name for name in names]
        return [path for path in paths if path.is_file() or path.is_symlink()], "git"
    except Exception:
        paths = []
        for path in PROJECT.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(PROJECT)
            if any(part in SKIP_DIRS or part in DATA_DIRS for part in relative.parts):
                continue
            if relative.parts and relative.parts[0].endswith("_dryrun"):
                continue
            paths.append(path)
        return paths, "filesystem"


def add_failure(message: str, failures: list[str]) -> None:
    failures.append(message)
    print(f"FAIL: {message}")


def check_hygiene(items: list[str], strict=False, markers=()):
    """What must not appear in the release set: blocked data suffixes and
    private markers. The strict release gate treats every finding as blocking.

    A "dirty workspace" and an "invalid run" are two different things. They
    used to be mixed into the same failures list, where one number served as
    both hygiene indicator and acceptance verdict; when both FAILed,
    nobody could read what had actually broken.
    """
    paths, source = releasable_files()
    for path in paths:
        relative = path.relative_to(PROJECT)
        suffix = path.suffix.lower()
        if suffix in BLOCKED_SUFFIXES and path.name not in ALLOWED_JSON_NAMES:
            items.append(f"blocked data/result artifact: {relative}")
        if strict:
            if relative.as_posix() not in REQUIRED and not (
                    relative.parent == Path("tests") and path.match("test_*.py")):
                items.append(f"undeclared release file: {relative}")
            for reason in release_findings(path, markers):
                items.append(f"{reason}: {relative}")
    if strict:
        listed = {path.relative_to(PROJECT).as_posix() for path in paths}
        for name in sorted(set(REQUIRED) - listed):
            items.append(f"required file outside release set: {name}")
    if strict and source != "git":
        items.append("release requires Git file enumeration")
    return len(paths), source


# Reviewed test identities. Update explicitly when moving or renaming tests.
REVIEWED_TESTS = {
    "test_environment.EnvironmentTests": (
        "test_empty_interpreter",
        "test_study_constraints",
        "test_feature_selection",
        "test_reference_deviation_is_explicit",
    ),
    "test_inventory.Inventory": (
        "test_missing_lock",
        "test_unlisted_and_missing",
        "test_modified",
        "test_link_detection",
    ),
    "test_p0.Study": (
        "test_defaults",
        "test_extension",
        "test_joint",
        "test_inventory_conflict",
        "test_invalid_extensions",
        "test_scoring_order",
    ),
    "test_p05.Isolation": (
        "test_cache",
        "test_nonlocal",
        "test_event_objects",
        "test_stale_confirmation",
        "test_target",
        "test_joint_conflict",
        "test_hash_groups",
        "test_distinct_and_repeated_groups",
        "test_joint_stable_and_repeat",
        "test_cli_metrics",
        "test_reviewed_bytes_and_targets",
    ),
    "test_product.Product": (
        "test_review",
        "test_review_errors",
        "test_legacy_review",
        "test_new_workspace_draft",
        "test_installed_path_preflight",
        "test_file_check_does_not_recommend_calling_python",
        "test_failed_upgrade",
    ),
    "test_release_readiness.GenericTests": (
        "test_generic_lhco_never_uses_profile",
        "test_unknown_fields",
        "test_duplicate_keys",
        "test_custom_features",
        "test_fixture",
    ),
    "test_release_readiness.ReleaseTests": (
        "test_scanner",
        "test_study_artifacts_and_paths",
        "test_initial_guard",
        "test_skill_only_install_and_study",
        "test_shared_discovery",
        "test_install",
    ),
    "test_reproducibility.SplitTests": (
        "test_replay_and_single_train_shuffle",
        "test_reject_changed_input",
        "test_reject_changed_order",
        "test_reject_changed_seed",
        "test_reject_tampered_membership",
        "test_group_isolation",
        "test_mixed_stratum_group_fails",
        "test_duplicate_source_fails",
        "test_small_stratum_no_fallback",
        "test_legacy_split_rejected",
        "test_forbidden_explicit_feature",
        "test_unknown_training_settings_rejected",
    ),
    "test_reproducibility.IntegrationTests": (
        "test_clean_kernel_replay_and_validation_only_cut",
    ),
    "test_study_definition.Definition": (
        "test_fitted_parameters_and_origins",
        "test_support_files",
        "test_missing_or_external_dependency",
        "test_physics_extensions",
        "test_reject_nonfinite_scale",
    ),
    "test_study_hooks.StudyHooks": (
        "test_frozen_decisions",
        "test_missing_secondary_stops_before_evaluation",
        "test_explicit_class_mapping",
        "test_invalid_identity",
        "test_invalid_direction",
    ),
}


def check_test_inventory(failures):
    import unittest

    def ids(suite):
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                yield from ids(test)
            else:
                yield test.id()

    loader = unittest.TestLoader()
    discovered = set(ids(loader.discover(str(PROJECT / "tests"))))
    required = {group + "." + method for group, methods in REVIEWED_TESTS.items()
                for method in methods}
    if loader.errors or required - discovered:
        add_failure(f"Test discovery errors: {len(loader.errors)}, "
                    f"missing tests: {sorted(required - discovered)}", failures)


def check_structure(failures: list[str]) -> None:
    for relative in REQUIRED:
        if not (PROJECT / relative).is_file():
            add_failure(f"missing required file: {relative}", failures)

    try:
        template = yaml.safe_load(
            (SKILL / "assets" / "TEMPLATE.yaml").read_text(encoding="utf-8")
        )
        for key in ("analysis", "intake", "scan", "samples", "bdt", "plot"):
            if key not in template:
                add_failure(f"analysis-card template missing key: {key}", failures)
    except Exception as exc:
        add_failure(f"cannot parse analysis-card template: {exc}", failures)

    builder = (SCRIPTS / "build_notebook.py").read_text(encoding="utf-8")
    for heading in SECTION_HEADINGS:
        if heading not in builder:
            add_failure(f"notebook template missing heading: {heading}", failures)
    if (PROJECT / "LICENSE").read_bytes() != (SKILL / "LICENSE").read_bytes():
        add_failure("Skill license differs from repository", failures)
    for violation in bundle.verify_from_lock(SKILL):
        add_failure(f"skill bundle: {violation}", failures)


def check_portability(failures: list[str]) -> None:
    path_pattern = re.compile("/" + r"Users/[^/\s\"']+")
    scan_paths = [
        PROJECT / "README.md",
        PROJECT / "AGENTS.md",
        PROJECT / "tools", PROJECT / "tests", PROJECT / "docs",
        PROJECT / "REPRODUCIBILITY.md",
        PROJECT / "skills",
    ]
    for root in scan_paths:
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix not in {
                ".py", ".yaml", ".yml", ".md"
            }:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if path_pattern.search(text):
                add_failure(f"hard-coded user path: {path.relative_to(PROJECT)}", failures)

    notebook_dirs = list(PROJECT.glob("*/output"))
    for notebook in (
        nb
        for d in notebook_dirs
        if d.is_dir()
        for nb in d.glob("*_SECTION123.ipynb")
    ):
        try:
            raw = json.loads(notebook.read_text(encoding="utf-8"))
            source = "\n".join(
                "".join(cell.get("source", [])) for cell in raw.get("cells", [])
            )
            for heading in SECTION_HEADINGS:
                if heading not in source:
                    add_failure(f"{notebook.name} missing {heading}", failures)
            if any(
                output.get("output_type") == "error"
                for cell in raw.get("cells", [])
                for output in cell.get("outputs", [])
            ):
                add_failure(f"{notebook.name} contains execution errors", failures)
        except Exception as exc:
            add_failure(f"cannot inspect {notebook.name}: {exc}", failures)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Fail on hygiene or an unclean Git checkout")
    parser.add_argument("--initial", action="store_true", help="Also require a fresh single-commit Git history")
    parser.add_argument("--markers", type=Path, help="External UTF-8 file of private terms, one per line")
    args = parser.parse_args()
    if ((args.initial or args.markers) and not args.release):
        parser.error("Use --initial or --markers with --release and the public check only.")
    try:
        markers = read_markers(args.markers)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    hygiene: list[str] = []
    print("1/3 Release-set hygiene", "(strict)" if args.release else "(advisory)")
    counted, source = check_hygiene(hygiene, args.release, markers)
    if args.release:
        check_release_git(hygiene, args.initial)

        if not markers:
            print("No external private terms supplied. Only built-in patterns checked.")
    print(f"    release set: {counted} file(s), listed by {source}")
    failures: list[str] = []
    print("2/3 Required workflow structure and bundle integrity")
    check_structure(failures)
    if args.release:
        check_test_inventory(failures)
    print("3/3 Portable paths and notebook contract")
    check_portability(failures)

    tally = {}
    for message in set(hygiene):
        key = message.split(":")[0]
        tally[key] = tally.get(key, 0) + 1
    if hygiene and args.release:
        print("RELEASE BLOCKED")
        for item in sorted(set(hygiene)):
            print(" -", item.split(":")[0] if markers else item)
        return 1
    if hygiene:
        print(f"\nHYGIENE (advisory): {len(set(hygiene))} item(s) in the release set  "
              + "; ".join(f"{key} x{value}" for key, value in sorted(tally.items())))
        print("    these are publication-hygiene questions, not a verdict on the "
              "run; exclude the content from the release set.")
    else:
        print("\nHYGIENE: release set contains no flagged items in the selected checks")

    for item in sorted(set(hygiene)):
        print(f"HYGIENE: {item}")
    if failures:
        print(f"\nVERIFICATION FAILED: {len(set(failures))} structural issue(s)")
        print(f"    ({len(set(hygiene))} distinct hygiene advisories; they do not "
              "affect the exit code)")
        return 1
    print("\nRELEASE CHECK PASSED" if args.release else "\nWORKFLOW STRUCTURE VERIFIED")
    print("structure, bundle integrity and portability passed; hygiene advisories "
          "above; no physics was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
