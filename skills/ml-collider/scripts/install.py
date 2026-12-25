"""Install the MLCollider Skill. Only --venv installs dependencies."""
import argparse
import subprocess
import sys
from pathlib import Path
import shutil
import tempfile
import uuid

import skill_bundle as bundle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT


def destinations(target):
    home = Path.home()
    paths = {"codex": home / ".agents/skills",
             "claude": home / ".claude/skills", "pi": home / ".pi/agent/skills",
             "shared": home / ".agents/skills"}
    if target == "all":
        return list(dict.fromkeys(paths.values()))
    if target != "auto":
        return [paths[target]]
    found = [k for k in ("codex", "claude", "pi")
             if shutil.which(k) or (home / ("." + k)).is_dir()
             or (k == "codex" and paths[k].parent.is_dir())]
    if not found:
        found.append("shared")
    return list(dict.fromkeys(paths[k] for k in found))


def install(base, force=False, check=False):
    src = SOURCE
    dst = base.expanduser().resolve() / "ml-collider"
    if src == dst or src in dst.parents or dst in src.parents or dst.is_symlink():
        raise ValueError("Refusing a linked or overlapping installation")
    if check:
        lock = dst / bundle.LOCK_NAME
        if (not lock.is_file() or bundle.sha256(lock) != bundle.sha256(src / bundle.LOCK_NAME)
                or bundle.verify_from_lock(dst)):
            raise ValueError(f"Missing, modified or outdated installation at {dst}")
        print("Verified", dst)
        return
    if dst.exists() and not force:
        print("Already present. Use --check or --force to upgrade:", dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "ml-collider"
        for rel in [*bundle.FILES, bundle.LOCK_NAME]:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, stage / rel)
        if bundle.verify_from_lock(stage):
            raise ValueError("Staged copy failed verification")
        backup = None
        if dst.exists():
            if not (dst / bundle.LOCK_NAME).is_file():
                raise ValueError("Refusing to replace an unrecognized installation")
            backup = dst.parent.parent / ("ml-collider-backup-" + uuid.uuid4().hex)
            dst.rename(backup)
            print("Backup:", backup)
        try:
            stage.rename(dst)
        except OSError:
            if backup is not None and not dst.exists():
                backup.rename(dst)
            raise
    print("Installed", dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", choices=["auto", "all", "shared", "codex", "claude", "pi"], default="auto")
    group.add_argument("--skills-dir", type=Path, help="Explicit parent directory for ml-collider")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Back up a previous installation before upgrade")
    mode.add_argument("--check", action="store_true", help="Verify installed Skill files only")
    mode.add_argument("--skill-only", action="store_true", help="Copy only (default)")
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--venv", type=Path, help="Create a new persistent environment and install core dependencies")
    runtime.add_argument("--python", type=Path, help="Check an existing interpreter without installing packages")
    parser.add_argument("--with-demo", action="store_true", help="Run the installed demo in the current workspace")
    args = parser.parse_args()
    if (args.skill_only or args.check) and (args.venv or args.python or args.with_demo):
        parser.error("Use runtime options separately from --skill-only or --check")
    problems = bundle.verify_from_lock(SOURCE)
    if problems:
        parser.error("Source bundle failed verification: " + str(problems))
    try:
        bases = [args.skills_dir] if args.skills_dir else destinations(args.target)
        targets = [base.expanduser().resolve() / "ml-collider" for base in bases]
        if sys.platform == "win32":
            longest = max([*bundle.FILES], key=len)
            for target in targets:
                if len(str(target / longest)) + 14 >= 260:
                    parser.error("Windows staging path may be too long. Choose a shorter --skills-dir.")
        python = Path(sys.executable)
        if args.venv:
            env = args.venv.expanduser().resolve()
            if env.exists() or any(t == env or t in env.parents for t in [ROOT, *targets]):
                parser.error("Choose a new persistent environment outside the toolkit and installation")
            subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
            python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            subprocess.run([str(python), "-m", "pip", "install", "-r", str(SOURCE / "requirements.txt")], check=True)
            subprocess.run([str(python), "-m", "pip", "check"], check=True)
        elif args.python:
            python = args.python.expanduser().absolute()
        if args.python or args.venv or args.with_demo:
            subprocess.run([str(python), str(SOURCE / "scripts/check_environment.py")], check=True)
        for base, target in zip(bases, targets):
            install(base, args.force, args.check)
            if args.check:
                continue
            install(base, check=True)
            if not (args.venv or args.python or args.with_demo):
                continue
            prefix = "& " if sys.platform == "win32" else ""
            print("MLCollider Skill", target)
            print(f'{prefix}"{python}" "{target / "scripts/verify_skill.py"}"')
            print(f'{prefix}"{python}" "{target / "scripts/check_environment.py"}"')
            if args.with_demo:
                subprocess.run([str(python), str(target / "scripts/demo.py")], check=True)
        if not (args.venv or args.python or args.with_demo):
            print("Skill files verified. Use your analysis environment's Python to run "
                  "scripts/check_environment.py in the installed Skill.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
