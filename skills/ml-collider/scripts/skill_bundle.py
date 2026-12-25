"""Runtime file inventory and read-only integrity verification."""
import hashlib
import json
import stat

LOCK_NAME = "BUNDLE.lock.json"
FILES = (
    "LICENSE",
    "SKILL.md",
    "agents/openai.yaml",
    "assets/TEMPLATE.yaml",
    "references/intake_contract.md",
    "references/linear_model_theory.md",
    "references/mg5_intake.md",
    "references/prompts.md",
    "references/reproducibility.md",
    "references/studies.md",
    "requirements-optional.txt",
    "requirements.txt",
    "scripts/_paths.py",
    "scripts/build_notebook.py",
    "scripts/check_environment.py",
    "scripts/crossx.py",
    "scripts/demo.py",
    "scripts/event_features.py",
    "scripts/install.py",
    "scripts/new_study.py",
    "scripts/prepare_inputs.py",
    "scripts/reproduce.py",
    "scripts/reproducibility.py",
    "scripts/run_analysis.py",
    "scripts/skill_bundle.py",
    "scripts/verify_skill.py",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linked(path):
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def inventory(root):
    """Reject links before traversal. Only interpreter bytecode is ephemeral."""
    if linked(root):
        raise ValueError("linked Skill root")
    found = set()

    def visit(folder):
        for path in folder.iterdir():
            name = path.relative_to(root).as_posix()
            if linked(path):
                raise ValueError(f"linked path {name}")
            if path.is_dir():
                visit(path)
            elif not path.is_file():
                raise ValueError(f"invalid file {name}")
            elif path.parent.name != "__pycache__" or path.suffix != ".pyc":
                found.add(name)

    visit(root)
    missing = set(FILES) - found
    extra = found - set(FILES) - {LOCK_NAME}
    if missing or extra:
        raise ValueError(f"missing {sorted(missing)}, undeclared {sorted(extra)}")
    return {"version": 2, "entries": [
        {"path": name, "sha256": sha256(root / name)} for name in FILES
    ]}


def lock_bytes(root):
    return (json.dumps(inventory(root), indent=2) + "\n").encode()


def verify_from_lock(root):
    try:
        expected = lock_bytes(root)
        if (root / LOCK_NAME).read_bytes() != expected:
            return ["Skill content or lock differs from the expected inventory"]
    except (ValueError, OSError) as error:
        return [str(error)]
    return []
