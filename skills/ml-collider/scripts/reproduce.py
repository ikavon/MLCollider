"""Private run packages. Only load trusted local Python and joblib files."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

from reproducibility import file_hash


def extension_files(root, spec):
    """Validate the explicit file inventory before executing trusted source."""
    root = root.resolve()
    if "requires" in spec:
        from check_environment import probe, study_requirements
        for item in study_requirements(spec["requires"]):
            status = probe(item)
            if status["status"] != "ok":
                raise ValueError(f"Unsatisfied study dependency: {status}")
    deps = spec.get("dependencies", {})
    tests = spec.get("tests", [])
    if not isinstance(deps, dict) or not isinstance(tests, list):
        raise ValueError("Expected a dependencies mapping and a tests list")
    import keyword
    if any(not isinstance(k, str) or not k.isidentifier() or k.startswith("_")
           or keyword.iskeyword(k) or k == "compute" for k in deps):
        raise ValueError("Invalid dependency alias")
    files = {}
    for name in [spec["source"], *deps.values(), *tests]:
        if not isinstance(name, str):
            raise ValueError("Expected a relative Python filename")
        rel = Path(name)
        path = (root / rel).resolve()
        if (rel.anchor or ".." in rel.parts or rel.suffix != ".py" or not path.is_file()
                or path != root / rel or not path.is_relative_to(root)):
            raise ValueError(f"Expected study-local Python source: {name}")
        files[name] = path
    return files


def load_compute(files, spec):
    from types import ModuleType
    namespace = {"__file__": str(files[spec["source"]]), "__name__": spec["name"]}
    for alias, name in spec.get("dependencies", {}).items():
        helper = ModuleType(alias)
        helper.__file__ = str(files[name])
        exec(compile(files[name].read_bytes(), str(files[name]), "exec"), vars(helper))
        namespace[alias] = helper
    path = files[spec["source"]]
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    return namespace.get("compute")


def model_definition(model_fields, card, name, fitted):
    """Read constructor values from the actual estimator, including pipelines."""
    import inspect
    import math
    transforms = {}
    model = fitted
    if hasattr(fitted, "steps"):
        for key, transform in fitted.steps[:-1]:
            transforms[key] = dict(algorithm=type(transform).__name__, params=transform.get_params())
        model = fitted.steps[-1][1]
    if hasattr(model, "get_params"):
        params = model.get_params(deep=False)
    else:
        params = {k: getattr(model, k) for k in inspect.signature(type(model)).parameters}
    params = {k: str(v) if isinstance(v, float) and not math.isfinite(v) else v
              for k, v in params.items()}
    cfg = card.get("classifiers", {}).get("list", [])
    index = next((i for i, entry in enumerate(cfg) if entry["name"] == name), None)
    explicit = cfg[index].get("params", {}) if index is not None else {}
    sources = {}
    for key in params:
        field = "random_seed" if key == "random_state" else key
        local = field if key == "random_state" and explicit.get(key) is None else key
        if local in explicit and (key not in ("random_state", "n_jobs") or explicit[local] is not None):
            source = f"/classifiers/list/{index}/params/{local}"
        elif field in card["bdt"] and (not cfg or field in ("random_seed", "n_jobs", "early_stopping_rounds")):
            source = f"/bdt/{field}"
        elif name == "dnn" and key == "n_features":
            source = "feature count"
        else:
            if key in model_fields[name] or key == "random_state":
                source = f"scripts/run_analysis.py::_make_{name}"
            else:
                source = f"{type(model).__module__}.{type(model).__name__} default"
        sources[key] = source
    return dict(algorithm=type(model).__name__, params=params, sources=sources, transforms=transforms)


def preparation_identity(card, output):
    """Bind only event preparation callbacks to the shared split cache."""
    import hashlib
    specs = [e for e in card.get("extensions", []) if e["kind"] in ("reader", "feature", "selection")]
    if not specs:
        return None
    root = output / "inputs" / card["analysis"]["name"]
    files = {name: file_hash(path) for spec in specs
             for name, path in extension_files(root, spec).items()}
    env = json.loads((output / "environment.json").read_text())
    payload = [specs, files, env["python"], env["packages"]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def resolved_settings(run, card):
    from copy import deepcopy
    settings = deepcopy(card)
    settings["split"] = run.split_settings(card)
    defaults = {
        "classifiers": dict(default="xgboost", list=[]),
        "feature_engineering": dict(custom_features=[]),
        "selection": dict(feature_cuts=[], w_tag={}),
        "bdt": dict(random_seed=42, n_jobs=1, max_events_per_file=None,
                    include_features=None, exclude_features=[], score_plot_log_y=True),
        "cut_optimization": run.CUT_DEFAULTS,
        "normalization": dict(events_per_fb_ab=1000.0, luminosity_unit="ab^-1"),
        "plot": dict(kind="reach", y_scale="linear"),
    }
    for block, values in defaults.items():
        settings[block] = {**values, **settings.get(block, {})}
    settings["selection"]["w_tag"] = {
        "enabled": False, "jet_mass_min_GeV": 65., "jet_mass_max_GeV": 95., "min_candidates": 2,
        **settings["selection"]["w_tag"],
    }
    for sample in settings["samples"]:
        sample.setdefault("normalization_factor", 1.0)
    for entry in settings["classifiers"]["list"]:
        entry.setdefault("enabled", True)
        entry.setdefault("params", {})
    settings.setdefault("extensions", [])
    sources = {}

    def record(value, original, path):
        if isinstance(value, dict) and value:
            for key, child in value.items():
                part = str(key).replace("~", "~0").replace("/", "~1")
                record(child, original.get(key, missing) if isinstance(original, dict) else missing,
                       f"{path}/{part}")
        elif isinstance(value, list) and value:
            for i, child in enumerate(value):
                record(child, original[i] if isinstance(original, list) else missing, f"{path}/{i}")
        else:
            sources[path] = "core" if original is missing else "card"

    missing = object()
    record(settings, card, "")
    return settings, sources


def write_definition(run, card, output, stage, states, decisions):
    """Human-readable, sealed record. No Python deserialization needed to inspect it."""
    settings, sources = resolved_settings(run, card)
    extensions = []
    root = output / "inputs" / card["analysis"]["name"]
    for spec in settings["extensions"]:
        files = extension_files(root, spec)
        extensions.append(dict(name=spec["name"], kind=spec["kind"],
                               files={name: file_hash(p) for name, p in files.items()}))
    points = []
    for point, state in states.items():
        models = {}
        for cr in state["classifiers"]:
            model = cr["model"]
            info = model_definition(run.MODEL_FIELDS, card, cr["name"], model)
            info["signal_index"] = cr["signal_index"]
            info["validation_auc"] = cr["validation_auc"]
            if cr["name"] == "xgboost":
                booster = model.get_booster()
                end = getattr(model, "best_iteration", booster.num_boosted_rounds() - 1) + 1
                info["iteration_range"] = [0, end]
                (output / f"{card['scan']['parameter']}_{point}" / "frozen_booster.json").write_text(
                    booster.save_config(), encoding="utf8")
            models[cr["name"]] = info
        factors = {}
        if stage != "bdt":
            for i, sample in enumerate(settings["samples"]):
                name = sample["name"]
                factors[name] = {k: run.at_point(sample[k], point, k)
                                 for k in ("cross_section_fb", "branching_factor", "normalization_factor")}
                factors[name]["source"] = f"/samples/{i}"
                if name in state["normalization"]:
                    factors[name]["normalization_factor"] = state["normalization"][name]
                    factors[name]["normalization_source"] = next(
                        e["source"] for e in settings["extensions"] if e.get("sample") == name)
        points.append(dict(point=point, factors=factors, features=state["features"], primary=state["primary"]["name"],
                           normalization=state["normalization"], models=models))
    doc = dict(schema=1, stage=stage, settings=settings, sources=sources, extensions=extensions,
               points=points, decisions=decisions, signal_class=1, metric="unweighted ROC AUC",
               split="reproducibility.prepare_splits", optimization="run_analysis._optimize" if stage != "bdt" else None,
               environment="environment.json", inputs="inputs.json")
    (output / "resolved.json").write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf8")





DEVELOP_ONLY = (
    "Validation-only freeze. The test set remains unopened by this run. "
    "Replay and notebooks are disabled. For final evaluation, explicitly run "
    "run_analysis.py --stage full with the approved card in the original workspace. "
    "This trains and freezes again in a new directory. Preserve the access history."
)


def file_matches(path, digest):
    path = Path(path)
    return path.is_file() and file_hash(path) == digest


def snapshot(run, card, output, stage):
    """Capture runnable sources before sealing the model state."""
    scripts = output / "scripts"
    scripts.mkdir()
    for name in ("_paths", "build_notebook", "run_analysis", "reproducibility",
                 "skill_bundle", "event_features", "reproduce", "check_environment"):
        shutil.copy2(Path(__file__).with_name(name + ".py"), scripts)
    for name in ("requirements.txt", "requirements-optional.txt"):
        src = Path(__file__).resolve().parents[1] / name
        if src.is_file():
            shutil.copy2(src, output)
    config = output / "analysis_cards/study.yaml"
    config.parent.mkdir()
    if (output / "analysis_card_used.yaml").exists():
        shutil.copy2(output / "analysis_card_used.yaml", config)
    else:
        import yaml
        config.write_text(yaml.safe_dump(card), encoding="utf8")
    for ext in run.extensions(card):
        for name, path in ext.files.items():
            target = output / "inputs" / card["analysis"]["name"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if not (output / "environment.json").exists():
        run.record_environment(output, card, run.PROJECT)
    inputs = {}
    for sample in card["samples"]:
        for point in card["scan"]["points"]:
            for name in run.sample_paths(sample, point):
                # An absolute path stays absolute even inside the original workspace.
                key = Path(name).expanduser().as_posix()
                inputs[key] = file_hash(run.resolve_input(name))
    (output / "inputs.json").write_text(json.dumps(inputs, indent=2))
    (output / "README.md").write_text(
        "Private package containing event data. Only run trusted packages.\n"
        "Use the recorded Python environment and keep the original freeze.sha256 separately.\n"
        "Review environment.json and environment.lock.txt for the original interpreter and installed versions.\n"
        "Run python scripts/check_environment.py --config analysis_cards/study.yaml in the restored environment.\n"
        "Inspect resolved.json for parameter sources and fitted algorithms.\n"
        "Run python scripts/reproduce.py verify --digest SAVED_SHA256 with your retained digest.\n"
        "Retrain preserves the recorded stage. Restore inputs.json paths with identical bytes.\n"
        "Relative paths start here. Absolute paths require the original location.\n"
        "Keep the original expected_environment file separately if configured. Restore it "
        "using the path and SHA-256 in environment.json. Diagnostics alone cannot guarantee retraining.\n"
        + (DEVELOP_ONLY if stage == "develop" else
           "Replay scores frozen test data without raw inputs. Notebook rebuild requires "
           "the same restored files as retraining. Repeated test access is logged.") + "\n")
    if stage == "develop":
        return
    import build_notebook
    previous = build_notebook.WORKSPACE
    try:
        build_notebook.WORKSPACE = output
        build_notebook.build_notebook(config, output / "study.ipynb",
                                      stage, portable=True)
    finally:
        build_notebook.WORKSPACE = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "replay", "retrain", "notebook"])
    parser.add_argument("--digest", help="Externally retained SHA-256 of freeze.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ["ML_COLLIDER_PROJECT"] = str(root)
    import run_analysis as run
    digest = args.digest or (root / "freeze.sha256").read_text().strip()
    doc = run.verify_freeze(root, digest)
    print("Verified freeze", digest)
    stage = doc["stage"]
    if stage == "develop" and args.action in {"replay", "notebook"}:
        parser.error(DEVELOP_ONLY)
    env = json.loads((root / "environment.json").read_text())
    reference = env.get("expected_environment")
    if args.action == "verify":
        from importlib.metadata import distributions
        import platform
        installed = {d.metadata["Name"].lower():d.version for d in distributions() if d.metadata.get("Name")}
        matches = (platform.python_version() == env["python"] and env["packages"] == installed
                   and platform.platform() == env["platform"])
        inputs = json.loads((root / "inputs.json").read_text())
        available = all(file_matches(path, digest) for path, digest in inputs.items())
        print("Recorded Python/platform/packages match:", matches)
        print("Retraining input bytes available:", available)
        print("Environment reference bytes available:",
              file_matches(reference["path"], reference["sha256"]) if reference else "not required")
        return
    os.environ["ML_COLLIDER_ACTION"] = args.action
    # Keep retraining and replay linked to copied access records within the package.
    os.environ.setdefault("ML_COLLIDER_ACCESS_DIR", str(root / ".ml-collider-access"))
    if args.action == "replay":
        out = Path(tempfile.mkdtemp(prefix="replay-", dir=root))
        results = run.evaluate(root, digest, out)
        if doc["stage"] != "bdt":
            run.run_full(run.load_card(root / "analysis_cards/study.yaml"), results, out)
        run.report_complete(root, results)
        print(out)
        return
    for path, expected in json.loads((root / "inputs.json").read_text()).items():
        if not file_matches(path, expected):
            raise ValueError(f"Input mismatch: {path}")
    if reference and not file_matches(reference["path"], reference["sha256"]):
        raise ValueError(f"Environment reference missing or changed: {reference['path']}")
    script = "run_analysis" if args.action == "retrain" else "build_notebook"
    cmd = [sys.executable, f"scripts/{script}.py", "--config", "analysis_cards/study.yaml", "--stage", stage]
    subprocess.run(cmd + (["--execute"] if args.action == "notebook" else []), check=True)


if __name__ == "__main__":
    main()
