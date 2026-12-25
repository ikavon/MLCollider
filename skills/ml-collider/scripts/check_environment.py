"""Read-only dependency and import checks. No study code is executed."""
import argparse
import contextlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"pyyaml": "yaml", "scikit-learn": "sklearn"}
EXTRAS = {"root": ("uproot", "awkward"), "shap": ("shap",), "dnn": ("torch",)}


def study_requirements(items):
    from packaging.requirements import Requirement
    if not isinstance(items, list) or any(not isinstance(s, str) for s in items):
        raise ValueError("Extension requires must be a list of distribution requirements")
    for item in items:
        req = Requirement(item)
        if req.url or req.extras or req.marker:
            raise ValueError("Use distribution names with optional version constraints only")
    return items


def probe(item, reference=False, imports=False):
    from packaging.requirements import Requirement
    req = Requirement(item)
    result = dict(requirement=item, status="ok")
    try:
        version = result["installed"] = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        return dict(result, status="missing")
    if not req.specifier.contains(version, prereleases=True):
        result["status"] = "different" if reference else "incompatible"
    if imports:
        name = req.name.lower()
        try:
            importlib.import_module(MODULES.get(name, name))
        except Exception as exc:
            result.update(status="import_failed", detail=str(exc))
    return result


def features(card):
    extras = set()
    if any(s.get("format") in ("root", "delphes_root") for s in card.get("samples", [])):
        extras.add("root")
    if any(c.get("name") == "dnn" and c.get("enabled", True)
           for c in card.get("classifiers", {}).get("list", [])):
        extras.add("dnn")
    return extras


def requirements(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        if item:
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Read requirements without executing study code")
    parser.add_argument("--extra", choices=EXTRAS, action="append", default=[])
    parser.add_argument("--reference", action="store_true", help="Fail on different core pins")
    args = parser.parse_args()
    rows, errors = [], []
    report = dict(python=sys.version.split()[0], executable=sys.executable, prefix=sys.prefix,
                  base_prefix=sys.base_prefix, checks=rows, errors=errors)
    if sys.version_info < (3, 9):
        errors.append("Python 3.9 or newer required")
    try:
        from packaging.requirements import Requirement
        for item in requirements(ROOT / "requirements.txt"):
            rows.append(probe(item, reference="==" in item, imports=True))
        card = {}
        if args.config:
            import yaml
            card = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        selected = features(card) | set(args.extra)
        optional = {Requirement(s).name: s for s in requirements(ROOT / "requirements-optional.txt")}
        for feature in sorted(selected):
            for name in EXTRAS[feature]:
                rows.append(probe(optional.get(name, name), imports=True))
        for spec in card.get("extensions", []):
            for item in study_requirements(spec.get("requires", [])):
                rows.append(probe(item))
    except Exception as exc:
        errors.append(f"{exc}. Check the interpreter, requirements.txt and optional study card.")
    for row in rows:
        if row["status"] != "ok" and (args.reference or row["status"] != "different"):
            errors.append(f"{row['requirement']} {row['status']}")
    report["different_pins"] = [r["requirement"] for r in rows if r["status"] == "different"]
    return report


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = main()
    print(json.dumps(result, indent=2))
    sys.exit(1 if result["errors"] else 0)
