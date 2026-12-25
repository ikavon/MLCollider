#!/usr/bin/env python3
"""Config-driven collider final-state BDT, cut, yield, and reach workflow."""

from __future__ import annotations

import argparse
import ast
import operator
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import reproduce
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from event_features import load_event_file
from reproducibility import file_hash, split_settings, prepare_splits, record_environment

KNOWN_REPRODUCIBILITY_KEYS = {"parity_profile", "expected_environment"}
_PROFILE_CONTEXTS: dict[tuple[str, str], dict] = {}


def validate_reproducibility_keys(card: dict) -> None:
    """Reject unknown reproducibility subkeys outright.

    Previously only the *values* of parity_profile were checked; a misspelled
    key name (parity_profiles, expected_envrionment) silently fell back to the
    generic protocol -- the hardest flavour of "adding a field is not changing
    the computation" to trace, and it masquerades as an implementation
    difference in two-run comparisons.
    """
    block = card.get("reproducibility", {})
    if not isinstance(block, dict):
        raise ValueError("reproducibility must be a mapping")
    unknown = sorted(set(block) - KNOWN_REPRODUCIBILITY_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown reproducibility key(s): {unknown}; known keys are "
            f"{sorted(KNOWN_REPRODUCIBILITY_KEYS)}"
        )


def get_parity_profile(card: dict) -> str:
    """Return the profile declared by the card; unregistered ones are
    rejected outright, never silently ignored or substituted.

    A card that declares the ``parity_profile`` key but leaves it empty is a
    hard error: there is no default profile to fall back to. A card with no
    ``parity_profile`` key at all uses the generic template protocol (a
    separate, explicitly generic runner), not a parity profile.
    """
    block = card.get("reproducibility") or {}
    profile = str(block.get("parity_profile") or "")
    if "parity_profile" in block:
        if not Path(__file__).with_name("profiles.py").is_file():
            raise ValueError("This installation only supports generic study cards")
        import profiles
    if "parity_profile" in block and not profile:
        raise ValueError(
            "reproducibility.parity_profile is declared but empty; a profile "
            f"run must name a registered profile {list(profiles.KNOWN_PROFILES)} "
            "— there is no default profile and no silent substitution"
        )
    if profile and not profiles.is_known_profile(profile):
        raise ValueError(
            f"Unknown reproducibility.parity_profile {profile!r}; registered "
            f"profiles are {list(profiles.KNOWN_PROFILES)} — profiles are never "
            "silently ignored or substituted"
        )
    return profile


def profile_behaviors(card: dict) -> dict:
    """Behavior switches for a profile run.

    A profile must be declared: there is no silent fall-back to any legacy
    semantics. The generic template protocol does not call this function.
    """
    import profiles
    profile = get_parity_profile(card)
    if not profile:
        raise ValueError(
            "profile_behaviors requires a declared reproducibility.parity_profile; "
            f"registered profiles are {list(profiles.KNOWN_PROFILES)} — there is "
            "no default profile"
        )
    return profiles.profile_behaviors(profile)


def ensure_profile_context(card: dict, workspace: Path, output: Path) -> dict:
    """Build (once per run directory) the normalization context and persist
    the derived production cross-section table and provenance audits."""
    import parity

    key = (card["analysis"]["name"], str(Path(output).resolve()))
    if key not in _PROFILE_CONTEXTS:
        context = parity.build_normalization_context(card, workspace, output)
        prompt = (card.get("coupling", {}) or {}).get("prompt_file")
        if prompt:
            prompt_path = (workspace / prompt).resolve()
            if prompt_path.is_file():
                shutil.copy2(prompt_path, output / "prompt_protocol_copy.txt")
        _PROFILE_CONTEXTS[key] = context
    return _PROFILE_CONTEXTS[key]

from _paths import workspace_for_config, workspace_root


PROJECT = workspace_root()


def set_workspace(config_path: Path) -> Path:
    """Pin the workspace root from an analysis-card path and return it."""
    global PROJECT
    PROJECT = workspace_for_config(config_path)
    return PROJECT
SUPPORTED_FORMATS = {"lhco", "lhe", "delphes_root", "root", "csv", "parquet"}
SUPPORTED_SIGNIFICANCE = {
    "s_over_sqrt_s_plus_b",
    "s_over_sqrt_b",
    "asimov",
}
AUTO_EXCLUDED = {
    "nbkg", "process", "split", "group_id", "run_id",
    "class",
    "label",
    "target",
    "sample",
    "role",
    "source_file",
    "source_event",
    "event",
    "event_id",
    "weight",
    "event_weight",
    "lhe_weight",
    "cross_section",
}

CLASSIFIER_REGISTRY: dict[str, str] = {
    "xgboost": "XGBClassifier",
    "random_forest": "RandomForestClassifier",
    "adaboost": "AdaBoostClassifier",
    "gradient_boosting": "GradientBoostingClassifier",
    "logistic_regression": "LogisticRegression",
}


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key, deep=True)
            if name in seen:
                raise ValueError(f"Duplicate YAML key {name!r} on line {key.start_mark.line + 1}")
            seen.add(name)
        return super().construct_mapping(node, deep)


def load_card(path: Path) -> dict:
    with path.open("rt", encoding="utf-8") as handle:
        card = yaml.load(handle, Loader=UniqueKeyLoader)
    if not isinstance(card, dict):
        raise ValueError("Analysis card must contain a YAML mapping")
    return card


def point_key(point: Any) -> str:
    return str(point)


def at_point(value: Any, point: Any, field: str) -> Any:
    """Resolve a scalar or a scan-point mapping."""
    if isinstance(value, dict):
        for key in (point, point_key(point)):
            if key in value:
                return value[key]
        raise KeyError(f"{field} has no value for scan point {point}")
    return value


def as_file_list(value: Any) -> list[str]:
    if isinstance(value, (str, Path)):
        return [str(value)]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise TypeError(f"File entry must be a path or list of paths, got {value!r}")


def resolve_input(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT / path
    return path.resolve()


# Dynamic maps (scan points and curve labels) have user-defined keys.
_GENERIC_BLOCKS = {
    "analysis": "name description physics_model collision_energy_TeV level",
    "intake": "mode source_root inventory confirmation_hashes confirmed_by confirmation_note confirmations",
    "scan": "parameter points x_label",
    "classifiers": "default list native_contributions",
    "event_yields": "signal_formula_latex background_formula_latex notes",
    "selection": "w_tag feature_cuts",
    "feature_engineering": "custom_features",
    "cut_optimization": "pass_condition zero_background_policy mode objective target_sigma min max step",
    "significance": "formula targets",
    "plot": "kind title y_label y_scale y_min y_max curve_labels x_scale x_min x_max",
}


def _fields(block, path, allowed):
    if not isinstance(block, dict):
        raise ValueError(f"{path} must be a mapping")
    unknown = set(block) - set(allowed.split())
    if unknown:
        raise ValueError(f"Unknown {path} fields: {sorted(map(str, unknown))}")


def _rows(rows, path, allowed):
    if not isinstance(rows, list):
        raise ValueError(f"{path} must be a list")
    for index, row in enumerate(rows):
        _fields(row, f"{path}[{index}]", allowed)
    return rows


CUT_DEFAULTS = dict(min=0.05, max=0.95, step=0.01, target_sigma=5, mode="common",
                    pass_condition=">", zero_background_policy="exclude",
                    objective="minimize_required_luminosity")


def validate_generic_fields(card):
    _fields(card, "card", " ".join(_GENERIC_BLOCKS) +
            " samples bdt split normalization reproducibility extensions")
    for key, fields in _GENERIC_BLOCKS.items():
        _fields(card.get(key, {}), key, fields)
    for key in ("bdt", "split", "normalization"):
        if not isinstance(card.get(key, {}), dict):
            raise ValueError(f"{key} must be a mapping")
    _fields(card.get("intake", {}).get("confirmations", {}), "intake.confirmations",
            "file_roles_confirmed training_settings_confirmed normalization_confirmed formulas_confirmed")
    _rows(card.get("samples", []), "samples",
          "name role format files cross_section_fb cross_section_stage cross_section_source "
          "branching_factor branching_factor_source normalization_factor normalization_factor_source stratum")
    selection = card.get("selection", {})
    tag = selection.get("w_tag", {})
    _fields(tag, "selection.w_tag", "enabled jet_mass_min_GeV jet_mass_max_GeV min_candidates")
    if not isinstance(tag.get("enabled", False), bool):
        raise ValueError("selection.w_tag.enabled must be Boolean")
    for cut in _rows(selection.get("feature_cuts", []), "selection.feature_cuts", "feature min max"):
        if not cut.get("feature") or all(cut.get(k) is None for k in ("min", "max")):
            raise ValueError("Each feature cut needs a feature and at least one bound")
    native = card.get("classifiers", {}).get("native_contributions", False)
    if not isinstance(native, bool):
        raise ValueError("native_contributions must be Boolean")
    declared = set()
    for cfg in _rows(card.get("classifiers", {}).get("list", []),
                     "classifiers.list", "name enabled params"):
        if not isinstance(cfg.get("enabled", True), bool):
            raise ValueError("Classifier enabled must be Boolean")
        _validate_parameters(cfg.get("name"), cfg.get("params", {}))
        if cfg["name"] in declared:
            raise ValueError(f"Duplicate classifier {cfg['name']}")
        declared.add(cfg["name"])
    bdt = card.get("bdt", {})
    for key in ("include_features", "exclude_features"):
        names = bdt.get(key, [])
        if key == "include_features" and names is None:
            continue
        if (not isinstance(names, list) or any(not isinstance(k, str) for k in names)
                or len(set(names)) != len(names) or (key in bdt and key == "include_features" and not names)):
            raise ValueError(f"Invalid bdt.{key} feature list")
    if set(bdt.get("include_features") or []) & set(bdt.get("exclude_features", [])):
        raise ValueError("Overlapping include_features and exclude_features")
    for entry in _rows(card.get("feature_engineering", {}).get("custom_features", []),
                       "feature_engineering.custom_features", "name expr"):
        _custom_expression(entry, card)


def confirmation_hashes(card, workspace=None):
    """Calculate review identities. Never grant approval or edit a card."""
    import hashlib
    root = Path(workspace or PROJECT)
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    roles, training, rates = [], [], []
    for sample in card["samples"]:
        sources = []
        for point in card["scan"]["points"]:
            paths = as_file_list(at_point(sample["files"], point, "files"))
            sources.append([point, [file_hash(root / Path(path).expanduser()) for path in paths]])
        roles.append([sample["name"], sample["role"], sample["format"], sources])
        training.append([sample["name"], sample.get("stratum")])
        rates.append({k:v for k,v in sample.items() if k not in ("files", "stratum")})
    event, norm, inference = [], [], []
    for spec in card.get("extensions", []):
        files = reproduce.extension_files(root / "inputs" / card["analysis"]["name"], spec)
        group = {"normalization":norm, "inference":inference}.get(spec["kind"], event)
        group.append([spec, {name:file_hash(path) for name,path in files.items()}])
    analysis = {k:v for k,v in card["analysis"].items() if k not in ("description","name")}
    bdt = {k:v for k,v in card["bdt"].items() if k != "score_plot_log_y"}
    split = {k:v for k,v in split_settings(card).items() if k not in ("cache_dir","reuse_saved_split")}
    return dict(
        file_roles_confirmed=digest([card["intake"]["mode"], analysis, card["scan"]["parameter"], roles]),
        training_settings_confirmed=digest([training, bdt, split, event, card.get("classifiers"),
                                            card.get("selection"), card.get("feature_engineering")]),
        normalization_confirmed=digest([rates, card.get("normalization"), norm]),
        formulas_confirmed=digest([card.get("event_yields"), card.get("significance"),
                                   card.get("cut_optimization"), inference, card.get("plot", {}).get("kind")]))


def validate_card(card: dict, stage: str) -> dict:
    return _inspect_card(card, stage, require_approval=True)


def _inspect_card(card, stage, *, require_approval):
    validate_reproducibility_keys(card)
    if get_parity_profile(card):
        import parity

        return parity.validate_card(card, stage)
    errors: list[str] = []
    warnings: list[str] = []
    validate_generic_fields(card)
    for field, value in (("analysis.name", card.get("analysis", {}).get("name")),
                         ("scan.parameter", card.get("scan", {}).get("parameter"))):
        if not isinstance(value, str) or value in {"", ".", ".."} or Path(value).name != value or any(c in value for c in "/\\:"):
            raise ValueError(f"Expected a simple path component for {field}")
    if "extensions" in card:
        list(extensions(card))
    split_settings(card)
    for key in ("analysis", "intake", "scan", "samples", "selection", "bdt"):
        if key not in card:
            errors.append(f"Missing top-level field: {key}")
    if errors:
        raise ValueError("\n".join(errors))

    intake = card.get("intake", {})
    confirmations = intake.get("confirmations", {})
    required_confirmations = [
        "file_roles_confirmed",
        "training_settings_confirmed",
    ]
    if stage == "full":
        required_confirmations += [
            "normalization_confirmed",
            "formulas_confirmed",
        ]
    if require_approval:
        for field in required_confirmations:
            if confirmations.get(field) is not True:
                errors.append(
                    f"STOP: intake.confirmations.{field} must be true after explicit "
                    "user review"
                )
        if intake.get("confirmed_by") in (None, "", "not_confirmed"):
            errors.append("STOP: intake.confirmed_by must identify who confirmed the card")
        if not intake.get("confirmation_note"):
            errors.append("STOP: intake.confirmation_note must record what was reviewed")
    if intake.get("mode") not in {"mg5", "standalone"}:
        errors.append("intake.mode must be mg5 or standalone")
    physics_model = str(card.get("analysis", {}).get("physics_model", ""))
    if not physics_model or "fill with user" in physics_model.lower() or physics_model.startswith("State the model,"):
        errors.append("analysis.physics_model must be explicitly provided by the user")
    energy = card.get("analysis", {}).get("collision_energy_TeV")
    if isinstance(energy, bool) or not isinstance(energy, (float, int)) or not math.isfinite(energy) or energy <= 0:
        errors.append("analysis.collision_energy_TeV is required")

    scan = card["scan"]
    points = scan.get("points")
    if not isinstance(points, list) or not points:
        errors.append("scan.points must be a non-empty list")
        points = []
    if any(isinstance(p, (dict, list, bool)) or p is None for p in points):
        raise ValueError("Scan points must be scalar values")
    if any(any(c in str(p) for c in "/\\:") for p in points):
        raise ValueError("Invalid scan point")
    if len(set(points)) != len(points) or len({str(p) for p in points}) != len(points):
        raise ValueError("Duplicate scan points")
    samples = card["samples"]
    if not isinstance(samples, list) or not samples:
        errors.append("samples must be a non-empty list")
        samples = []
    names = [sample.get("name") for sample in samples]
    if None in names or len(set(names)) != len(names):
        errors.append("Every sample needs a unique name")
    roles = [sample.get("role") for sample in samples]
    if "signal" not in roles or "background" not in roles:
        errors.append("At least one signal and one background sample are required")
    if any(role not in {"signal", "background"} for role in roles):
        errors.append("sample.role must be signal or background")

    unique_paths: dict[Path, set[str]] = {}
    file_rows = []
    for sample in samples:
        fmt = str(sample.get("format", "")).lower()
        if fmt not in SUPPORTED_FORMATS:
            errors.append(
                f"{sample.get('name')}: format must be one of {sorted(SUPPORTED_FORMATS)}"
            )
        for point in points:
            try:
                files = as_file_list(
                    at_point(sample.get("files"), point, f"{sample.get('name')}.files")
                )
            except (KeyError, TypeError) as exc:
                errors.append(str(exc))
                continue
            for path_text in files:
                path = resolve_input(path_text)
                if not path.is_file():
                    errors.append(f"Input not found: {path}")
                else:
                    unique_paths.setdefault(path, set()).add(sample.get("role", ""))
                    file_rows.append(
                        {
                            "sample": sample.get("name"),
                            "role": sample.get("role"),
                            "point": point,
                            "format": fmt,
                            "path": str(path),
                            "size_bytes": path.stat().st_size,
                            "sha256": file_hash(path),
                            "role_confirmed": confirmations.get(
                                "file_roles_confirmed", False
                            ),
                            "input_mode": intake.get("mode"),
                        }
                    )
        if stage == "full":
            if sample.get("cross_section_fb") is None:
                errors.append(f"{sample.get('name')}: cross_section_fb is required")
            if sample.get("branching_factor") is None:
                errors.append(f"{sample.get('name')}: branching_factor is required")
            if not sample.get("cross_section_source"):
                errors.append(
                    f"{sample.get('name')}: cross_section_source is required"
                )
            xsec_stage = sample.get("cross_section_stage")
            if xsec_stage not in {"before_decay", "after_decay"}:
                errors.append(
                    f"{sample.get('name')}: cross_section_stage must be "
                    "before_decay or after_decay"
                )
            if xsec_stage == "after_decay":
                values = sample.get("branching_factor")
                check_values = values.values() if isinstance(values, dict) else [values]
                if any(value is not None and float(value) != 1.0 for value in check_values):
                    errors.append(
                        f"{sample.get('name')}: after_decay cross section already "
                        "contains decay factors, so branching_factor must be 1.0"
                    )
            if xsec_stage == "before_decay" and not sample.get(
                "branching_factor_source"
            ):
                errors.append(
                    f"{sample.get('name')}: branching_factor_source is required "
                    "for a before_decay cross section"
                )
            for point in points:
                try:
                    xs = at_point(
                        sample.get("cross_section_fb"),
                        point,
                        f"{sample.get('name')}.cross_section_fb",
                    )
                    if xs is None or isinstance(xs, bool) or not math.isfinite(float(xs)) or float(xs) < 0:
                        errors.append(
                            f"{sample.get('name')}: invalid cross section at {point}"
                        )
                    source = at_point(
                        sample.get("cross_section_source"),
                        point,
                        f"{sample.get('name')}.cross_section_source",
                    )
                    if not source:
                        errors.append(
                            f"{sample.get('name')}: missing cross-section source at {point}"
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(str(exc))
                try:
                    branching = at_point(
                        sample.get("branching_factor"),
                        point,
                        f"{sample.get('name')}.branching_factor",
                    )
                    if branching is None or isinstance(branching, bool) or not 0 <= float(branching) <= 1:
                        errors.append(
                            f"{sample.get('name')}: invalid branching factor at {point}"
                        )
                    if sample.get("cross_section_stage") == "before_decay":
                        branching_source = at_point(
                            sample.get("branching_factor_source"),
                            point,
                            f"{sample.get('name')}.branching_factor_source",
                        )
                        if not branching_source:
                            errors.append(
                                f"{sample.get('name')}: missing branching-factor "
                                f"source at {point}"
                            )
                    extra = at_point(
                        sample.get("normalization_factor", 1.0),
                        point,
                        f"{sample.get('name')}.normalization_factor",
                    )
                    if extra is None or isinstance(extra, bool) or not math.isfinite(float(extra)) or float(extra) < 0:
                        errors.append(
                            f"{sample.get('name')}: invalid normalization factor at {point}"
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(str(exc))

    if "inventory" in intake:
        inventory = intake["inventory"]
        _rows(inventory, "intake.inventory", "sha256 format")
        observed = {(row["sha256"], row["format"]) for row in file_rows}
        expected = {(row.get("sha256"), row.get("format")) for row in inventory}
        if not expected or expected != observed or len(expected) != len(inventory):
            errors.append("Inventory conflict: review file hashes and formats and reconfirm roles")
    for path, path_roles in unique_paths.items():
        if len(path_roles) > 1:
            errors.append(
                f"Label leakage: the same file is both signal and background: {path}"
            )
    wtag = card.get("selection", {}).get("w_tag", {})
    if wtag.get("enabled") and any(
        str(sample.get("format", "")).lower()
        not in {"lhco", "delphes_root", "root"}
        for sample in samples
    ):
        errors.append(
            "W-tag is supported only for reconstructed LHCO or Delphes ROOT samples"
        )

    bdt = card["bdt"]
    supported_bdt = {"random_seed", "n_estimators", "max_depth", "learning_rate", "subsample",
                     "colsample_bytree", "min_child_weight", "reg_lambda", "scale_pos_weight",
                     "n_jobs", "tree_method", "early_stopping_rounds", "max_events_per_file",
                     "include_features", "exclude_features", "score_plot_log_y"}
    if set(bdt) - supported_bdt:
        errors.append(f"Unsupported bdt fields (not silently ignored): {sorted(set(bdt)-supported_bdt)}")
    if set(card.get("selection", {})) - {"w_tag", "feature_cuts"}:
        errors.append("selection supports w_tag and feature_cuts only; natural-language requirements need implemented cuts")
    supported_normalization = {"cross_section_unit", "luminosity_unit", "events_per_fb_ab"}
    if set(card.get("normalization", {})) - supported_normalization:
        errors.append("This luminosity-reach runner cannot apply extra normalization fields; put explicit per-process factors in samples or implement a physics extension")
    cut_cfg = {**CUT_DEFAULTS, **card.get("cut_optimization", {})}
    if cut_cfg.get("pass_condition", ">") not in {">", ">="}:
        errors.append("cut_optimization.pass_condition must be > or >=")
    if cut_cfg.get("zero_background_policy", "exclude") != "exclude":
        errors.append("Only zero_background_policy: exclude is supported")
    objectives = {spec["name"] for spec in card.get("extensions", []) if "optimize" in spec}
    if objectives:
        if cut_cfg["mode"] != "per_point" or cut_cfg["objective"] not in objectives:
            errors.append("Declare a primary validation objective and use per_point mode")
    elif cut_cfg.get("objective", "minimize_required_luminosity") != "minimize_required_luminosity":
        errors.append("This generic runner supports minimize_required_luminosity; a coupling solver requires an explicit physics extension")
    lo, hi, step = [float(cut_cfg[k]) for k in ("min", "max", "step")]
    if not np.isfinite([lo, hi, step]).all() or not 0 <= lo <= hi <= 1 or step <= 0:
        errors.append("Cut grid must be finite: 0 <= min <= max <= 1, step > 0")
    elif not np.isclose((hi-lo)/step, round((hi-lo)/step), atol=1e-9, rtol=0):
        errors.append("Cut max must lie on the min + integer*step grid")
    if stage == "full":
        if card.get("normalization", {}).get("luminosity_unit", "ab^-1") != "ab^-1":
            errors.append("Expected luminosity_unit ab^-1")
        if card.get("normalization", {}).get("events_per_fb_ab", 1000) != 1000:
            errors.append("Expected 1000 events per fb times ab^-1")
        for key in ("signal_formula_latex", "background_formula_latex"):
            value = str(card.get("event_yields", {}).get(key, ""))
            if (
                not value
                or "fill with user" in value.lower()
                or value.lower().startswith("provide ")
            ):
                errors.append(f"event_yields.{key} must be the user's exact formula")
        targets = card.get("significance", {}).get("targets")
        if (not isinstance(targets, list) or not targets
                or any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0
                       for t in [cut_cfg["target_sigma"], *targets])
                or len(set(targets)) != len(targets)):
            errors.append("target_sigma and distinct significance.targets must be finite positive numbers")
        formula = card.get("significance", {}).get("formula")
        if formula not in SUPPORTED_SIGNIFICANCE:
            errors.append(
                f"Unsupported significance formula {formula!r}; "
                f"use one of {sorted(SUPPORTED_SIGNIFICANCE)}"
            )
        if card.get("normalization", {}).get("cross_section_unit") != "fb":
            errors.append("This runner currently requires cross_section_unit: fb")
        try:
            if not np.isfinite(np.asarray(points, dtype=float)).all():
                errors.append("Scan points must be finite")
        except (TypeError, ValueError):
            errors.append("full-stage final plotting requires numeric scan.points")
        cut_mode = card.get("cut_optimization", {}).get("mode", "common")
        if cut_mode not in {"common", "per_point"}:
            errors.append("cut_optimization.mode must be common or per_point")
        plot = card.get("plot", {})
        if plot.get("kind") == "inference" and not objectives:
            errors.append("Inference plot requires a validation objective")
        if plot.get("kind", "reach") not in {"reach", "cross_section", "inference"}:
            errors.append("plot.kind must be reach or cross_section")
        for key in ("title", "y_label"):
            value = str(plot.get(key, ""))
            if not value or "fill with user" in value.lower():
                errors.append(f"plot.{key} must be explicitly supplied")
        x_label = str(scan.get("x_label", ""))
        if not x_label or "fill with user" in x_label.lower():
            errors.append("scan.x_label must be explicitly supplied")
    if errors:
        raise ValueError("Analysis card validation failed:\n- " + "\n- ".join(errors))
    if not require_approval:
        return {"files": file_rows, "warnings": warnings}
    bound = intake.get("confirmation_hashes", {})
    current = confirmation_hashes(card)
    if not isinstance(bound, dict) or set(bound) - set(current):
        raise ValueError("Invalid intake.confirmation_hashes")
    stale = [key for key in required_confirmations if bound.get(key) != current[key]]
    if stale:
        raise ValueError(f"Missing or stale confirmation: {stale}. Review and reconfirm affected domains.")
    return {"files": file_rows, "warnings": warnings}


def input_audit(card: dict, validation: dict) -> pd.DataFrame:
    """Return the exact user-confirmed event-file/role mapping."""
    return pd.DataFrame(validation["files"]).sort_values(
        ["role", "sample", "point", "path"]
    )


def quantity_audit(card: dict, stage: str) -> pd.DataFrame:
    """Audit every physics quantity needed beyond the classifier efficiency."""
    if get_parity_profile(card):
        import parity

        return parity.quantity_audit(card, stage, PROJECT)
    rows = []

    def add(quantity, value, source, status, scope="analysis"):
        rows.append(
            {
                "scope": scope,
                "quantity": quantity,
                "value": value,
                "source_or_provenance": source,
                "status": status,
            }
        )

    add(
        "N_S formula",
        card.get("event_yields", {}).get("signal_formula_latex"),
        "user analysis card",
        "KNOWN" if card.get("event_yields", {}).get("signal_formula_latex") else "MISSING",
    )
    add(
        "N_B formula",
        card.get("event_yields", {}).get("background_formula_latex"),
        "user analysis card",
        "KNOWN" if card.get("event_yields", {}).get("background_formula_latex") else "MISSING",
    )
    add(
        "significance formula",
        card.get("significance", {}).get("formula"),
        "user analysis card",
        "KNOWN" if card.get("significance", {}).get("formula") else "MISSING",
    )
    add(
        "luminosity conversion",
        card.get("normalization", {}).get("events_per_fb_ab", 1000.0),
        "analysis card" if "events_per_fb_ab" in card.get("normalization", {}) else "core fb to ab^-1",
        "KNOWN",
    )
    for sample in card.get("samples", []):
        scope = sample.get("name", "unnamed")
        for quantity, key, source_key in (
            ("cross section [fb]", "cross_section_fb", "cross_section_source"),
            ("cross-section stage", "cross_section_stage", "cross_section_source"),
            ("branching factor", "branching_factor", "branching_factor_source"),
            ("normalization factor", "normalization_factor", "normalization_factor_source"),
        ):
            value = sample.get(key)
            source = sample.get(source_key)
            if key == "normalization_factor":
                ext = next((e for e in card.get("extensions", []) if e.get("sample") == scope), None)
                if ext:
                    add(quantity, ext["name"], ext["source"], "KNOWN", scope)
                    continue
            if key == "normalization_factor" and value in (None, 1, 1.0):
                value = 1.0
                source = source or "identity factor explicitly/defaulted to 1"
            status = "KNOWN" if value is not None and source else "MISSING"
            if key == "branching_factor" and sample.get("cross_section_stage") == "after_decay":
                source = source or "included in after-decay cross section"
                values = value.values() if isinstance(value, dict) else [value]
                status = (
                    "KNOWN"
                    if all(item is not None and float(item) == 1.0 for item in values)
                    else "CONFLICT"
                )
            add(quantity, value, source, status, scope)
    for spec in card.get("extensions", []):
        if spec["kind"] == "inference":
            add(spec["kind"] + " [" + spec["unit"] + "]", spec["params"], spec["source"],
                "KNOWN", spec.get("sample", spec["name"]))
    frame = pd.DataFrame(rows)
    if stage == "full" and (frame["status"] != "KNOWN").any():
        missing = frame.loc[frame["status"] != "KNOWN", ["scope", "quantity", "status"]]
        raise ValueError(
            "Section 2 quantity audit failed; ask the user instead of guessing:\n"
            + missing.to_string(index=False)
        )
    return frame


def sample_paths(sample: dict, point: Any) -> list[str]:
    """Keep approved path semantics until the workspace is known."""
    return as_file_list(at_point(sample["files"], point, f"{sample['name']}.files"))


def sample_files(sample: dict, point: Any) -> list[Path]:
    return [resolve_input(path) for path in sample_paths(sample, point)]


def extensions(card):
    import inspect
    from types import SimpleNamespace
    root = (PROJECT / "inputs" / card["analysis"]["name"]).resolve()
    if root != PROJECT.resolve() / "inputs" / card["analysis"]["name"]:
        raise ValueError("Invalid study directory")
    blocked = {str(k).casefold() for k in AUTO_EXCLUDED}
    blocked.update(str(k).casefold() for k in card.get("bdt", {}).get("exclude_features", []))
    seen = set()
    scaled = set()
    has_reader = False
    entries = card.get("extensions", [])
    if not isinstance(entries, list):
        raise ValueError("extensions must be a list")
    for spec in entries:
        fields = {"name", "source", "inputs", "params", "unit", "kind"}
        if isinstance(spec, dict) and spec.get("kind") == "normalization":
            fields.add("sample")
        if not isinstance(spec, dict) or not fields <= set(spec) <= fields | {"dependencies", "tests", "optimize", "requires"}:
            raise ValueError(f"Required extension fields: {sorted(fields)}")
        name, inputs = spec["name"], spec["inputs"]
        if (not isinstance(name, str) or not name.isidentifier() or name.startswith("_")
                or name in seen or name.casefold() in blocked or spec["kind"] not in ("reader", "feature", "selection", "normalization", "inference")
                or not isinstance(spec["unit"], str) or not spec["unit"].strip()
                or not isinstance(inputs, list) or not inputs
                or any(not isinstance(k, str) or k.startswith("_") or k.casefold() in blocked
                       or k == split_settings(card)["group_by"] for k in inputs)
                or len(set(inputs)) != len(inputs) or not isinstance(spec["params"], dict)):
            raise ValueError(f"Invalid extension {name}")
        if spec["kind"] == "reader":
            if (has_reader or inputs != ["path"] or card["bdt"].get("max_events_per_file") is not None
                    or card["selection"].get("w_tag", {}).get("enabled")):
                raise ValueError("Use one complete reader without built-in object cuts or event limits")
            has_reader = True
        if "optimize" in spec:
            opts = spec["optimize"]
            if (spec["kind"] != "inference" or not isinstance(opts, dict)
                    or set(opts) != {"direction", "relative_tolerance", "grid"}
                    or opts["direction"] not in ("min", "max")
                    or type(opts["relative_tolerance"]) not in (int, float)
                    or not 0 <= opts["relative_tolerance"] < 1):
                raise ValueError("Invalid validation objective")
            grid = opts["grid"]
            if (not isinstance(grid, list) or not grid
                    or any(type(v) not in (int,float) or not 0 <= v <= 1 for v in grid)
                    or sorted(set(grid)) != grid):
                raise ValueError("Expected increasing unique cuts in [0,1]")
        if spec["kind"] == "selection" and spec["unit"] != "1":
            raise ValueError("Selection requires dimensionless unit '1'")
        try:
            json.dumps(spec["params"], allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("Extension params must be finite JSON values") from exc
        if spec["kind"] == "normalization":
            sample = next((r for r in card["samples"] if r["name"] == spec["sample"]), None)
            if (not sample or spec["sample"] in scaled or spec["unit"] != "1"
                    or sample.get("normalization_factor", 1) != 1
                    or set(inputs) - {"point", "cross_section_fb", "branching_factor"}):
                raise ValueError(f"Invalid or conflicting normalization for {spec['sample']}")
            scaled.add(spec["sample"])
        if spec["kind"] == "inference" and set(inputs) - {
                "point", "signal_events_per_ab", "background_events_per_ab", "selected_bdt_cut"}:
            raise ValueError("Inference requires frozen aggregate inputs")
        if spec["kind"] == "inference" and name.endswith(("_unit", "_status", "_cut")):
            raise ValueError("Reserved inference column suffix")
        seen.add(name)
        files = reproduce.extension_files(root, spec)
        fn = reproduce.load_compute(files, spec)
        if not callable(fn) or len(inspect.signature(fn).parameters) != 2:
            raise ValueError("Expected compute(data, params)")
        inspect.signature(fn).bind(None, None)
        yield SimpleNamespace(spec=spec, files=files, path=files[spec["source"]], compute=fn)


def scalar_extension(spec, compute, values):
    import copy
    from numbers import Real
    data = {k: values[k] for k in spec["inputs"]}
    result = compute(data, copy.deepcopy(spec["params"]))
    if result is None and spec["kind"] == "inference":
        return float("nan")
    if isinstance(result, bool) or not isinstance(result, Real) or not math.isfinite(result):
        raise ValueError(f"{spec['name']} must return a finite scalar")
    return float(result)


def normalization_scales(card, point, registered):
    factors = {}
    for ext in registered:
        if ext.spec["kind"] != "normalization":
            continue
        name = ext.spec["sample"]
        sample = sample_spec(card, name)
        values = {k: float(at_point(sample[k], point, k)) for k in ("cross_section_fb", "branching_factor")}
        factor = scalar_extension(ext.spec, ext.compute, dict(values, point=point))
        if factor < 0:
            raise ValueError("Negative normalization scale")
        factors[name] = factor
    return factors


def apply_extensions(frame, card, references=None):
    import copy
    for ext in extensions(card):
        spec = ext.spec
        if spec["kind"] not in ("feature", "selection"):
            continue
        name = spec["name"]
        if name in frame or set(spec["inputs"]) - set(frame):
            raise ValueError(f"Collision or missing dependency for {name}")
        data = frame[spec["inputs"]].reset_index(drop=True)

        def compute(batch):
            batch = batch.reset_index(drop=True)
            expected = batch.index.copy()
            result = ext.compute(batch, copy.deepcopy(spec["params"]))
            if not isinstance(result, pd.Series) or not expected.equals(result.index) or result.isna().any():
                raise ValueError(f"Missing or misaligned output {name}")
            return result

        def check(batch, expected, positions=slice(None)):
            actual = compute(batch).to_numpy()[positions]
            if spec["kind"] == "feature" and expected.dtype.kind == "f":
                # Scale-free relative tolerance. Do not mask small values near zero.
                same = np.allclose(actual, expected, rtol=8*np.finfo(expected.dtype).eps, atol=0)
            else:
                same = actual.dtype.kind == expected.dtype.kind and np.array_equal(actual, expected)
            if not same:
                raise ValueError(f"Nonlocal event extension: {name}")

        values = compute(data)
        # Probe every row with different neighbours and order. No source keys are exposed.
        if len(data) > 1:
            order = np.random.RandomState(17).permutation(len(data))
            for ids in [order, *np.array_split(order, 2)]:
                check(data.iloc[ids], values.to_numpy()[ids])
            for i in (0, len(data)-1):
                altered = data.copy()
                altered.iloc[i] = data.iloc[-1-i]
                mask = np.arange(len(data)) != i
                check(altered, values.to_numpy()[mask], mask)
        if references is not None and len(data):
            # Keep only declared inputs and compare both directions before any fit.
            current = (data.iloc[:64].copy(), values.iloc[:64].to_numpy(copy=True))
            first = references.setdefault(name, current)
            if first is not current:
                for (anchors, expected), (context, _) in ((first, current), (current, first)):
                    ids = np.unique([0, len(anchors)//2, len(anchors)-1])
                    mixed = pd.concat([anchors.iloc[ids], context], ignore_index=True)
                    check(mixed, expected[ids], slice(0, len(ids)))
        if spec["kind"] == "selection":
            if values.dtype != bool:
                raise ValueError("Selection must be boolean")
            frame = frame.loc[values.to_numpy()].copy()
        else:
            if values.dtype.kind not in "ifu" or not np.isfinite(values).all():
                raise ValueError("Feature must be finite numeric")
            frame[name] = values.to_numpy()
    return frame


def load_point_events(card: dict, point: Any) -> tuple[pd.DataFrame, list[dict]]:
    selection = card.get("selection", {})
    wtag = selection.get("w_tag", {})
    w_window = (
        float(wtag.get("jet_mass_min_GeV", 65.0)),
        float(wtag.get("jet_mass_max_GeV", 95.0)),
    )
    max_events = card["bdt"].get("max_events_per_file")
    max_events = int(max_events) if max_events is not None else None
    reader = next((ext for ext in extensions(card) if ext.spec["kind"] == "reader"), None)
    frames = []
    counts = []
    references = {}
    for sample in card["samples"]:
        sample_frames = []
        before = 0
        for path in sample_files(sample, point):
            if reader is None:
                frame = load_event_file(path, sample["format"], max_events=max_events, w_mass_window=w_window)
                before += len(frame)
            else:
                import copy
                frame, generated = reader.compute({"path": path}, copy.deepcopy(reader.spec["params"]))
                if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
                        or "_source_event" not in frame or type(generated) is not int or generated <= 0
                        or any(k != "_source_event" and (k.startswith("_") or k.casefold() in AUTO_EXCLUDED)
                               for k in frame.columns)):
                    raise ValueError("Reader must return a feature table, event identity and generated count")
                ids = frame["_source_event"]
                if (ids.dtype.kind not in "iu" or ids.isna().any() or not ids.is_unique
                        or not ids.is_monotonic_increasing or not ids.between(0, generated-1).all()):
                    raise ValueError("Invalid reader event identity")
                before += generated
            frame["source_file"] = str(path)
            frame["_source_sha256"] = file_hash(path)
            frame["_event_key"] = frame["_source_sha256"] + ":" + frame["_source_event"].astype(str)
            sample_frames.append(frame)
        sample_frame = pd.concat(sample_frames, ignore_index=True)
        sample_frame = apply_extensions(sample_frame, card, references)
        if wtag.get("enabled"):
            sample_frame = sample_frame[
                sample_frame["_w_candidates"]
                >= int(wtag.get("min_candidates", 2))
            ].copy()
        for cut in selection.get("feature_cuts", []):
            feature = cut["feature"]
            if feature not in sample_frame:
                raise KeyError(
                    f"Selection feature {feature!r} does not exist for {sample['name']}"
                )
            if cut.get("min") is not None:
                sample_frame = sample_frame[
                    sample_frame[feature] >= float(cut["min"])
                ]
            if cut.get("max") is not None:
                sample_frame = sample_frame[
                    sample_frame[feature] <= float(cut["max"])
                ]
        after = len(sample_frame)
        if after < 2:
            raise ValueError(
                f"{sample['name']} at {point}: only {after} events after preselection"
            )
        if "stratum" in sample:
            if type(sample["stratum"]) is not int or "nbkg" in sample_frame:
                raise ValueError("Expected an unambiguous integer stratum")
            sample_frame["nbkg"] = sample["stratum"]
        sample_frame["class"] = 1 if sample["role"] == "signal" else 0
        sample_frame["sample"] = sample["name"]
        sample_frame["role"] = sample["role"]
        frames.append(sample_frame)
        counts.append(
            {
                "point": point,
                "sample": sample["name"],
                "role": sample["role"],
                "before_preselection": before,
                "after_preselection": after,
                "preselection_efficiency": after / before,
            }
        )
    return pd.concat(frames, ignore_index=True), counts


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {fn: getattr(np, fn) for fn in
              ("abs", "sqrt", "log", "log10", "exp", "sin", "cos", "tan",
               "sinh", "cosh", "tanh", "arctan2", "hypot")}


def _custom_expression(entry, card, events=None):
    name, expr = entry.get("name"), entry.get("expr")
    reserved = AUTO_EXCLUDED | {card.get("split", {}).get("group_by")}
    reserved.update(card.get("bdt", {}).get("exclude_features", []))
    blocked = {str(k).casefold() for k in reserved if k is not None}

    def check(key):
        if (not isinstance(key, str) or not key.isidentifier()
                or key.startswith("_") or key.casefold() in blocked):
            raise ValueError(f"Invalid or reserved custom feature identifier: {key!r}")

    check(name)
    if events is not None and name in events:
        raise ValueError(f"Custom feature cannot overwrite {name!r}")
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"Missing expression for {name}")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression for {name}: {expr}") from exc

    def visit(node):
        if isinstance(node, ast.Name):
            check(node.id)
            if events is None:
                return None
            if node.id not in events or not pd.api.types.is_numeric_dtype(events[node.id]):
                raise ValueError(f"Unknown or nonnumeric input {node.id!r} for {name}")
            return events[node.id].astype(float)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, (ast.BinOp, ast.UnaryOp)) and type(node.op) in _OPS:
            fn = _OPS[type(node.op)]
            args = [node.operand] if isinstance(node, ast.UnaryOp) else [node.left, node.right]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in _FUNCTIONS and not node.keywords):
            fn = _FUNCTIONS[node.func.id]
            args = node.args
            if len(args) != fn.nin:
                raise ValueError(f"Wrong argument count for {node.func.id}")
        else:
            raise ValueError(f"Unsupported expression for {name}: {expr}")
        values = [visit(arg) for arg in args]
        return fn(*values) if events is not None else None

    return visit(tree.body)


def compute_custom_features(events: pd.DataFrame, card: dict) -> pd.DataFrame:
    custom = card.get("feature_engineering", {}).get("custom_features", [])
    if not custom:
        return events
    result = events.copy()
    for entry in custom:
        values = _custom_expression(entry, card, result)
        if not isinstance(values, pd.Series) or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Expected a finite numeric column for {entry['name']}")
        result[entry["name"]] = values
    return result


def choose_features(events: pd.DataFrame, bdt: dict) -> list[str]:
    numeric = list(events.select_dtypes(include=[np.number]).columns)
    include = bdt.get("include_features")
    if include:
        features = list(include)
        missing = [feature for feature in features if feature not in numeric]
        if missing:
            raise ValueError(f"Requested BDT features are absent/non-numeric: {missing}")
    else:
        user_excluded = set(bdt.get("exclude_features", []))
        features = [
            column
            for column in numeric
            if column.casefold() not in AUTO_EXCLUDED
            and column not in user_excluded
            and not column.startswith("_")
        ]
    if not features:
        raise ValueError("No numeric BDT features remain after exclusions")
    forbidden = [f for f in features if f.casefold() in AUTO_EXCLUDED or f.startswith("_")]
    if forbidden:
        raise ValueError(f"Metadata/labels/weights cannot be training features: {forbidden}")
    values = events[features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [
            column
            for column in features
            if not np.isfinite(events[column].to_numpy(dtype=float)).all()
        ]
        raise ValueError(f"Non-finite BDT feature values found in: {bad}")
    return features


def effective_training_settings(card: dict) -> dict:
    """Return XGBoost-specific settings (used for backward-compatible single runs)."""
    bdt = card["bdt"]
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_estimators": int(bdt.get("n_estimators", 350)),
        "max_depth": int(bdt.get("max_depth", 3)),
        "learning_rate": float(bdt.get("learning_rate", 0.05)),
        "subsample": float(bdt.get("subsample", 0.8)),
        "colsample_bytree": float(bdt.get("colsample_bytree", 0.9)),
        "min_child_weight": float(bdt.get("min_child_weight", 2)),
        "reg_lambda": float(bdt.get("reg_lambda", 1.0)),
        "scale_pos_weight": float(bdt.get("scale_pos_weight", 1.0)),
        "random_state": int(bdt.get("random_seed", 42)),
        "n_jobs": int(bdt.get("n_jobs", 1)),
        "tree_method": str(bdt.get("tree_method", "hist")),
        "early_stopping_rounds": bdt.get("early_stopping_rounds"),
    }


def _resolve_seed(params: dict, card: dict | None = None) -> int:
    """Pull random_state/random_seed from params, card, or default."""
    for key in ("random_state", "random_seed"):
        val = params.get(key)
        if val is not None:
            return int(val)
    if card is not None:
        val = card.get("bdt", {}).get("random_seed")
        if val is not None:
            return int(val)
    return 42


def _resolve_njobs(params: dict, card: dict | None = None) -> int:
    if params.get("n_jobs") is not None:
        return int(params["n_jobs"])
    if card is not None:
        val = card.get("bdt", {}).get("n_jobs")
        if val is not None:
            return int(val)
    return 1


def _make_xgboost(params: dict, card: dict | None = None) -> XGBClassifier:
    _validate_parameters("xgboost", params)
    if params.get("objective") == "multi:softprob":
        options = {k:v for k,v in params.items() if k not in ("random_seed", "signal_index")}
        options.update(random_state=_resolve_seed(params, card), n_jobs=_resolve_njobs(params,card))
        return XGBClassifier(**options)
    if params.get("objective", "binary:logistic") != "binary:logistic":
        raise ValueError("Generic binary classifier requires objective=binary:logistic; other objectives need an explicit extension")
    seed = _resolve_seed(params, card)
    return XGBClassifier(
        n_estimators=int(params.get("n_estimators", 350)),
        max_depth=int(params.get("max_depth", 3)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.9)),
        min_child_weight=float(params.get("min_child_weight", 2)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        scale_pos_weight=float(params.get("scale_pos_weight", 1.0)),
        random_state=seed,
        n_jobs=_resolve_njobs(params, card),
        objective="binary:logistic",
        eval_metric=params.get("eval_metric", "logloss"),
        tree_method=str(params.get("tree_method", "hist")),
        early_stopping_rounds=params.get("early_stopping_rounds", (card or {}).get("bdt", {}).get("early_stopping_rounds")),
    )


def _make_random_forest(params: dict, card: dict | None = None) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=int(params.get("max_depth", 5)),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        random_state=_resolve_seed(params, card),
        n_jobs=_resolve_njobs(params, card),
    )


def _make_adaboost(params: dict, card: dict | None = None) -> AdaBoostClassifier:
    return AdaBoostClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        learning_rate=float(params.get("learning_rate", 0.1)),
        random_state=_resolve_seed(params, card),
    )


def _make_gradient_boosting(params: dict, card: dict | None = None) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 3)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.8)),
        random_state=_resolve_seed(params, card),
    )


def _require_torch() -> Any:
    """Import PyTorch lazily; the DNN classifier is the only torch consumer."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "The 'dnn' classifier requires PyTorch, which is not installed. "
            "Install torch (or remove 'dnn' from classifiers.list; it is "
            "disabled by default)."
        ) from exc
    return torch


class DNNClassifier:
    """PyTorch DNN with sklearn-compatible interface for binary classification."""

    def __init__(
        self,
        n_features: int = 1,
        n_units_1: int = 128,
        n_units_2: int = 64,
        learning_rate: float = 0.001,
        dropout: float = 0.2,
        epochs: int = 50,
        batch_size: int = 64,
        random_state: int = 42,
    ):
        self.n_features = n_features
        self.n_units_1 = n_units_1
        self.n_units_2 = n_units_2
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        torch = _require_torch()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_ = None
        self._importances = None

    def fit(self, X, y):
        torch = _require_torch()
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        n_features = X.shape[1] if hasattr(X, "shape") else self.n_features
        self.n_features = n_features
        self.model_ = nn.Sequential(
            nn.Linear(n_features, self.n_units_1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.n_units_1, self.n_units_2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.n_units_2, 1),
            nn.Sigmoid(),
        ).to(self.device)
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.learning_rate
        )
        X_t = torch.tensor(
            X.values if hasattr(X, "values") else X, dtype=torch.float32
        )
        y_t = torch.tensor(
            y.values if hasattr(y, "values") else y, dtype=torch.float32
        )
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )
        self.model_.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx).squeeze(), by)
                loss.backward()
                optimizer.step()
        self.model_.eval()
        # Proxy feature importance: L1 norm of first-layer weights
        w = self.model_[0].weight.data.cpu().numpy()
        self._importances = np.abs(w).sum(axis=0)
        return self

    def predict_proba(self, X):
        torch = _require_torch()
        self.model_.eval()
        with torch.no_grad():
            X_t = torch.tensor(
                X.values if hasattr(X, "values") else X, dtype=torch.float32
            ).to(self.device)
            scores = self.model_(X_t).cpu().numpy().flatten()
        return np.column_stack([1 - scores, scores])

    @property
    def feature_importances_(self):
        return self._importances

    def save_model(self, path: str) -> None:
        _require_torch().save(self.model_.state_dict(), path)


def _make_dnn(params: dict, card: dict | None = None) -> DNNClassifier:
    return DNNClassifier(
        n_units_1=int(params.get("n_units_1", 128)),
        n_units_2=int(params.get("n_units_2", 64)),
        learning_rate=float(params.get("learning_rate", 0.001)),
        dropout=float(params.get("dropout", 0.2)),
        epochs=int(params.get("epochs", 50)),
        batch_size=int(params.get("batch_size", 64)),
        random_state=_resolve_seed(params, card),
    )


def _make_logistic_regression(params: dict, card: dict | None = None) -> Pipeline:
    """Logistic regression wrapped in a StandardScaler pipeline.

    Linear models are scale-sensitive, so collider kinematic features are
    standardized before fitting. The coefficient magnitudes of the scaled model
    are then comparable across features and serve as feature importance.
    """
    lr = LogisticRegression(
        class_weight=params.get("class_weight"),
        penalty=params.get("penalty", "l2"),
        C=float(params.get("C", 1.0)),
        solver=params.get("solver", "lbfgs"),
        max_iter=int(params.get("max_iter", 1000)),
        random_state=_resolve_seed(params, card),
        n_jobs=_resolve_njobs(params, card),
    )
    return Pipeline([("scaler", StandardScaler()), ("logistic_regression", lr)])


_CLASSIFIER_MAKERS: dict[str, callable] = {
    "xgboost": _make_xgboost,
    "random_forest": _make_random_forest,
    "adaboost": _make_adaboost,
    "gradient_boosting": _make_gradient_boosting,
    "dnn": _make_dnn,
    "logistic_regression": _make_logistic_regression,
}


def make_model(card: dict, y_train: pd.Series) -> XGBClassifier:
    """Backward-compatible: train XGBoost with 'bdt' section settings."""
    del y_train
    return _make_xgboost(effective_training_settings(card), card)


MODEL_FIELDS = {
    "xgboost": {"signal_index", "num_class", "n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree",
           "min_child_weight", "reg_lambda", "scale_pos_weight", "random_state", "random_seed",
           "n_jobs", "objective", "eval_metric", "tree_method", "early_stopping_rounds"},
    "random_forest": {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "n_jobs"},
    "adaboost": {"n_estimators", "learning_rate"},
    "gradient_boosting": {"n_estimators", "max_depth", "learning_rate", "subsample"},
    "logistic_regression": {"penalty", "C", "solver", "max_iter", "class_weight", "n_jobs"},
    "dnn": {"n_units_1", "n_units_2", "learning_rate", "dropout", "epochs", "batch_size"},
}


def _validate_parameters(name, params):
    if not isinstance(params, dict) or not isinstance(name, str) or name not in _CLASSIFIER_MAKERS:
        raise ValueError(f"Unknown classifier or invalid params: {name!r}")
    if "random_state" in params and "random_seed" in params:
        raise ValueError("Use one classifier seed setting")
    if name == "xgboost":
        if params.get("objective") == "multi:softprob":
            if params.get("num_class") != 2 or type(params.get("signal_index")) is not int or params["signal_index"] not in (0,1):
                raise ValueError("Two-class softprob requires num_class=2 and signal_index")
        elif "signal_index" in params or "num_class" in params:
            raise ValueError("Unsupported class index options without two-class softprob")
    common = {"random_state", "random_seed"}
    if set(params) - (MODEL_FIELDS[name] | common):
        raise ValueError(f"Unsupported {name} parameters: {sorted(set(params)-(MODEL_FIELDS[name] | common))}")


def make_classifier(name: str, params: dict, card: dict | None = None):
    _validate_parameters(name, params)
    maker = _CLASSIFIER_MAKERS.get(name)
    if maker is None:
        raise ValueError(
            f"Unknown classifier {name!r}; available: {sorted(_CLASSIFIER_MAKERS)}"
        )
    return maker(params, card)


def _save_model(model, path: Path) -> None:
    """Persist a trained classifier.

    XGBoost and the DNN expose ``save_model``; plain sklearn estimators and the
    StandardScaler pipeline do not, so those are serialized with joblib.
    """
    if isinstance(model, XGBClassifier):
        model.save_model(str(path.with_suffix(".json")))
    elif hasattr(model, "save_model"):
        model.save_model(str(path))
    else:
        joblib.dump(model, str(path))


def _get_importance(model, features: list[str], name: str) -> pd.Series:
    """Extract feature importance for a trained classifier.

    Tree-based models expose ``feature_importances_``. Linear models use the
    absolute standardized coefficient magnitudes (``|coef_|``), which are
    comparable across features once the StandardScaler pipeline is applied.
    """
    if name == "logistic_regression":
        est = (
            model.named_steps.get("logistic_regression")
            if hasattr(model, "named_steps")
            else model
        )
        return pd.Series(
            np.abs(np.ravel(est.coef_)), index=features
        ).sort_values()
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=features).sort_values()
    return pd.Series(0.0, index=features)


def compute_shap(
    model, test: pd.DataFrame, features: list[str], name: str
) -> tuple[np.ndarray | None, pd.DataFrame | None]:
    """Compute SHAP values for a trained model. Returns (shap_values, test_sample).

    Uses TreeExplainer for sklearn models (RF, GBDT). XGBoost SHAP is skipped
    due to a known SHAP↔XGBoost 3.x model-format incompatibility; the built-in
    XGBoost feature_importances_ is used instead.
    """
    if name not in ("random_forest", "gradient_boosting"):
        return None, None
    try:
        import shap
    except ImportError:
        return None, None
    n_sample = min(200, len(test))
    sample = test.sample(n_sample, random_state=42)
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(sample[features])
        if isinstance(sv, list):
            # sklearn multi-class returns a list of per-class (n_samples, n_features) arrays
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            # some shap versions return (n_samples, n_features, n_classes) for
            # tree classifiers; binary → keep the positive-class slice
            sv = sv[..., -1]
        return sv, sample
    except Exception:
        return None, None


def shap_summary_plot(
    shap_values: np.ndarray,
    test_sample: pd.DataFrame,
    features: list[str],
    path: Path,
    name: str,
) -> None:
    """SHAP summary plot: feature importance with direction."""
    import shap as _shap

    n_display = min(15, len(features))
    fig, ax = plt.subplots(figsize=(8, max(4, n_display * 0.35)))
    _shap.summary_plot(
        shap_values,
        test_sample[features],
        feature_names=features,
        show=False,
        max_display=n_display,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"  SHAP summary plot saved: {path}")


def _scores(model, matrix, index):
    if getattr(model, "objective", None) != "multi:softprob":
        return model.predict_proba(matrix)[:, 1]
    end = getattr(model, "best_iteration", model.get_booster().num_boosted_rounds()-1)+1
    x = np.ascontiguousarray(matrix.to_numpy(dtype=np.float64))
    return model.predict_proba(x, iteration_range=(0, end))[:, index].astype(np.float64)


def train_classifier(
    name: str,
    params: dict,
    train: pd.DataFrame,
    features: list[str],
    card: dict | None = None,
    validation: pd.DataFrame | None = None,
) -> dict:
    """Train one classifier and return metrics."""
    model = make_classifier(name, params, card)
    if validation is None:
        raise ValueError("An independent validation set is required")
    index = params.get("signal_index", 1)
    if name == "xgboost" and params.get("objective") == "multi:softprob":
        def arrays(frame):
            labels = frame["class"] if index else 1 - frame["class"]
            return np.ascontiguousarray(frame[features],dtype=np.float64), labels.to_numpy(dtype=np.int64)
        model.fit(*arrays(train), eval_set=[arrays(validation)], verbose=False)
    elif name == "xgboost":
        model.fit(train[features], train["class"],
                  eval_set=[(validation[features], validation["class"])], verbose=False)
    else:
        model.fit(train[features], train["class"])
    validation_scores = _scores(model, validation[features], index)
    validation_auc = float(roc_auc_score(validation["class"], validation_scores))
    return dict(name=name, model=model, signal_index=index, validation_scores=validation_scores,
                validation_auc=validation_auc)


def _evaluate_classifier(cr, test, features):
    model, name = cr["model"], cr["name"]
    scores = _scores(model, test[features], cr["signal_index"])
    cr.update(scores=scores, auc=float(roc_auc_score(test["class"], scores)),
              accuracy=float(accuracy_score(test["class"], scores >= 0.5)),
              importance=_get_importance(model, features, name))
    cr["shap_values"], cr["shap_sample"] = compute_shap(model, test, features, name)


def plot_scores(test: pd.DataFrame, point: Any, auc: float, path: Path, card: dict):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    bins = np.linspace(0.0, 1.0, 51)
    histogram_rows = []
    for label, name, color in [
        (0, "Background", "#2563eb"),
        (1, "Signal", "#dc2626"),
    ]:
        values = test.loc[test["class"] == label, "bdt_score"]
        counts, _ = np.histogram(values, bins=bins)
        for left, right, count in zip(bins[:-1], bins[1:], counts):
            histogram_rows.append({"class": label, "name": name, "left": left, "right": right,
                "count": int(count), "fraction": count/len(values), "density": count/len(values)/(right-left)})
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.2,
            color=color,
            label=f"{name} (n={len(values)})",
        )
    if card["bdt"].get("score_plot_log_y", True):
        ax.set_yscale("log")
    ax.set(
        xlabel="BDT signal score",
        ylabel="Normalized test-event density",
        title=f"{card['scan']['parameter']}={point}, held-out test set",
        xlim=(0.0, 1.0),
    )
    ax.text(0.04, 0.94, f"AUC = {auc:.4f}", transform=ax.transAxes, va="top")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    pd.DataFrame(histogram_rows).to_csv(path.with_suffix(".csv"), index=False)
    plt.close(fig)


def plot_roc(y_test: pd.Series, scores: np.ndarray, auc: float, path: Path):
    fpr, tpr, thresholds = roc_curve(y_test, scores)
    pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds}).to_csv(path.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(fpr, tpr, linewidth=2, label=f"BDT (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="0.5")
    ax.set(
        xlabel="Background efficiency",
        ylabel="Signal efficiency",
        title="ROC on held-out test set",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def train_point(card: dict, point: Any, output: Path) -> dict:
    if get_parity_profile(card):
        import flow

        context = ensure_profile_context(card, PROJECT, output)
        return flow.train_and_scan(card, point, output, context, PROJECT)
    if card["scan"]["points"] != [point]:
        raise ValueError("Use run_scan for coupled points")
    return run_scan(card, output, "full")[point]


def enabled_classifiers(card):
    # ---- Determine and run enabled classifiers ----
    classifiers_cfg = card.get("classifiers", {}).get("list", [])
    if not classifiers_cfg:
        # Backward compatible: single XGBoost run
        classifiers_cfg = [
            {"name": "xgboost", "enabled": True, "params": effective_training_settings(card)}
        ]
    enabled = [c for c in classifiers_cfg if c.get("enabled", True)]
    if not enabled:
        raise ValueError("At least one classifier must be enabled")
    if card.get("classifiers", {}).get("native_contributions") and not any(c["name"] == "xgboost" for c in enabled):
        raise ValueError("native_contributions requires XGBoost")

    return enabled


def review_settings(card, declarations=None, endpoint="full"):
    """Inspect a draft. No approvals are granted and no estimators are fitted."""
    if get_parity_profile(card):
        raise ValueError("Effective review requires a generic study")
    if endpoint not in ("bdt", "full"):
        raise ValueError("Choose a bdt or full endpoint")
    audit = _inspect_card(card, endpoint, require_approval=False)
    models = {}
    for cfg in enabled_classifiers(card):
        name = cfg["name"]
        if name in models:
            raise ValueError(f"Ambiguous duplicate model {name}")
        models[name] = reproduce.model_definition(
            MODEL_FIELDS, card, name, make_classifier(name, cfg.get("params", {}), card))
    settings, resolved = reproduce.resolved_settings(sys.modules[__name__], card)
    settings["intake"] = {k:v for k,v in card["intake"].items()
                          if k not in ("confirmation_hashes", "confirmations", "confirmed_by", "confirmation_note")}
    sources = {}
    values = {}

    def visit(value, path):
        if isinstance(value, dict) and value:
            for key, item in value.items():
                part = str(key).replace("~", "~0").replace("/", "~1")
                visit(item, f"{path}/{part}")
        else:
            sources[path] = "program" if resolved.get(path) == "core" else "unknown"
            values[path] = value
            if isinstance(value, list):
                for i, item in enumerate(value):
                    visit(item, f"{path}/{i}")

    visit(settings, "")
    if declarations is not None and not isinstance(declarations, dict):
        raise ValueError("Expected a mapping of card paths to declarations")
    conflicts = []
    for path, entry in (declarations or {}).items():
        if (path not in sources or not isinstance(entry, dict) or set(entry) != {"value", "source"}
                or entry["source"] not in ("user", "card", "template", "agent", "unknown")):
            raise ValueError(f"Invalid declaration {path}")
        value = entry["value"]
        if value is None or (isinstance(value, str) and
                (not value.strip() or value.strip().startswith(("<", "{{", "replace_with_")))):
            continue
        actual = values[path]
        if json.dumps(actual, sort_keys=True) != json.dumps(value, sort_keys=True):
            conflicts.append(f"{path}: requested {value!r}, draft {actual!r}")
        else:
            sources[path] = entry["source"]
    if conflicts:
        raise ValueError("Resolve conflicts before approval: " + " | ".join(conflicts))
    for model in models.values():
        model["origins"] = {k: sources.get(v, "unknown" if v.startswith("/") else "program")
                            for k,v in model["sources"].items()}
    return dict(endpoint=endpoint, files=audit["files"], warnings=audit["warnings"],
                settings=settings, origins=sources, models=models,
                confirmation_hashes=confirmation_hashes(card),
                pending="Explicit human approval of applicable domains. No training in review.",
                isolation="Validation selects models and cuts. Freeze before test access.",
                after_run=["counts", "realized fractions", "effective threads", "chosen cuts"])


def training_plan(card):
    return {cfg["name"]: reproduce.model_definition(
        MODEL_FIELDS, card, cfg["name"], make_classifier(cfg["name"], cfg.get("params", {}), card)
    )["params"] for cfg in enabled_classifiers(card)}


def _prepare_point(card, point, output):
    events, count_rows = load_point_events(card, point)
    events = compute_custom_features(events, card)
    features = choose_features(events, card["bdt"])
    split_cfg = split_settings(card)
    if split_cfg["group_by"] in features:
        raise ValueError("group_by identifier must be excluded from features")
    point_output = output / f"{card['scan']['parameter']}_{point}"
    point_output.mkdir()
    cache_root = resolve_input(split_cfg["cache_dir"]) if split_cfg["cache_dir"] else PROJECT / card["analysis"]["name"] / "split_cache"
    preparation = reproduce.preparation_identity(card, output)
    frames, split_audit = prepare_splits(events, features, card,
        cache_root / f"{card['scan']['parameter']}_{point}.json", point_output,
        preparation=preparation)
    train, validation, test = (frames[k] for k in ("train", "validation", "test"))
    return dict(events=events, count_rows=count_rows, features=features,
                split_audit=split_audit, **frames)


def check_shared_roles(states, group):
    for column in ("_event_key", group):
        if not column:
            continue
        seen = {}
        for point, state in states.items():
            for role in ("train", "validation", "test"):
                for key in state[role][column].unique():
                    if seen.setdefault(key, role) != role:
                        raise ValueError(f"Shared {column} crosses splits at point {point}. "
                                         "Review stable_hash_v1 and use a new cache.")


def _develop(card, *, events, count_rows, features, split_audit, train, validation, test):
    stratify_kind = split_settings(card)["stratify_by"]

    enabled = enabled_classifiers(card)
    clf_results = []
    for cfg in enabled:
        cr = train_classifier(
            cfg["name"], cfg.get("params", {}), train, features, card, validation
        )
        clf_results.append(cr)
    # Primary selection uses a declared model or validation AUC, never test AUC.
    default_name = card.get("classifiers", {}).get("default", "xgboost")
    best = max(clf_results, key=lambda r: r["validation_auc"])
    primary = best if default_name == "best_validation" else next(
        (r for r in clf_results if r["name"] == default_name), None)
    if primary is None:
        raise ValueError(f"Primary classifier {default_name!r} is not enabled")

    validation["bdt_score"] = primary["validation_scores"]
    return dict(events=events, count_rows=count_rows, train=train, validation=validation,
                test=test, features=features, split_audit=split_audit, classifiers=clf_results,
                primary=primary, best=best)


def _native_contributions(cr, test, features, output):
    """Exact XGBoost margin contributions on the same range as final prediction."""
    model = cr["model"]
    booster = model.get_booster()
    end = getattr(model, "best_iteration", booster.num_boosted_rounds() - 1) + 1
    matrix = xgboost.DMatrix(test[features].to_numpy(dtype=np.float64), feature_names=features)
    options = dict(strict_shape=True, iteration_range=(0, end))
    group = cr["signal_index"] if model.objective == "multi:softprob" else 0
    terms = booster.predict(matrix, pred_contribs=True, **options)[:, group, :].astype(float)
    margin = booster.predict(matrix, output_margin=True, **options)[:, group]
    if terms.shape != (len(test), len(features)+1):
        raise ValueError("Unexpected contribution shape")
    residual = float(np.max(np.abs(terms.sum(axis=1) - margin)))
    if not np.isfinite(residual) or residual > 1e-3:
        raise ValueError(f"Margin additivity failed: {residual}")
    frame = pd.DataFrame(terms, columns=features + ["bias"], index=test["_event_key"])
    frame.to_csv(output / "native_contributions.csv")
    frame[features].abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_csv(
        output / "native_ranking.csv", index_label="feature")
    (output / "native_audit.json").write_text(json.dumps(dict(
        group=group, iteration_range=[0, end], max_absolute_residual=residual, rows=len(test))))


def _report_point(card, point, output, state):
    events, count_rows = state["events"], state["count_rows"]
    train, validation, test = state["train"], state["validation"], state["test"]
    features, split_audit = state["features"], state["split_audit"]
    primary, best = state["primary"], state["best"]
    clf_results = state["classifiers"]
    stratify_kind = split_settings(card)["stratify_by"]
    point_output = output / f"{card['scan']['parameter']}_{point}"
    point_output.mkdir(exist_ok=True)
    for cr in clf_results:
        _evaluate_classifier(cr, test, features)
        if cr["name"] == "xgboost" and card.get("classifiers", {}).get("native_contributions"):
            _native_contributions(cr, test, features, point_output)
    test["bdt_score"] = primary["scores"]
    auc = primary["auc"]
    accuracy = primary["accuracy"]
    model = primary["model"]

    try:
        events.to_parquet(point_output / "event_features.parquet", index=False)
        feature_table_name = "event_features.parquet"
    except ImportError:
        events.to_csv(point_output / "event_features.csv", index=False)
        feature_table_name = "event_features.csv"
    test[
        [
            "class",
            "sample",
            "role",
            "source_file",
            "_source_event",
            "bdt_score",
        ]
    ].to_csv(point_output / "bdt_test_predictions.csv", index=False)
    prediction_columns = ["_event_key", "class", "sample", "role", "source_file", "_source_event"]
    for cr in clf_results:
        for split_name, frame, score_key in (("validation", validation, "validation_scores"), ("test", test, "scores")):
            table = frame[prediction_columns].copy()
            table["bdt_score"] = cr[score_key]
            table.to_csv(point_output / f"{cr['name']}_{split_name}_predictions.csv", index=False)
        config = cr["model"].get_params() if hasattr(cr["model"], "get_params") else vars(cr["model"])
        (point_output / f"{cr['name']}_parameters.json").write_text(json.dumps(config, indent=2, default=str))
        if cr["name"] == "xgboost":
            (point_output / "xgboost_booster_config.json").write_text(cr["model"].get_booster().save_config())
        _save_model(cr["model"], point_output / f"model_{cr['name']}.pt")
    validation[prediction_columns + ["bdt_score"]].to_csv(point_output / "bdt_validation_predictions.csv", index=False)
    model_path = point_output / f"model_{primary['name']}.pt"
    _save_model(model, model_path)
    # Also save as bdt_model.json for backward compatibility
    if primary["name"] != "dnn":
        _save_model(model, point_output / "bdt_model.json")
    plot_scores(
        test,
        point,
        auc,
        point_output / "bdt_score_distribution_log.png",
        card,
    )
    plot_roc(test["class"], primary["scores"], auc, point_output / "roc_curve.png")
    importance = primary["importance"]
    importance.rename("classifier_importance").to_csv(
        point_output / "feature_importance.csv"
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    importance.tail(20).plot.barh(ax=ax, color="#7c3aed")
    ax.set(
        xlabel=f"{primary['name']} feature importance",
        title=f"Top features, {card['scan']['parameter']}={point}",
    )
    fig.tight_layout()
    fig.savefig(point_output / "feature_importance.png", dpi=190)
    plt.close(fig)

    # ---- Save per-classifier comparison plots ----
    classifier_comparison_plot(clf_results, point, point_output)

    # ---- Save SHAP summary plots for each classifier ----
    for cr in clf_results:
        sv = cr.get("shap_values")
        ss = cr.get("shap_sample")
        if sv is not None and ss is not None:
            shap_summary_plot(
                sv, ss, features,
                point_output / f"shap_summary_{cr['name']}.png",
                cr["name"],
            )

    test_counts = test.groupby(["sample", "role"]).size().rename("test_events")
    count_frame = pd.DataFrame(count_rows).set_index(["sample", "role"])
    count_frame = count_frame.join(test_counts, how="left").reset_index()
    count_frame.to_csv(point_output / "sample_counts.csv", index=False)
    metadata = {
        "scan_point": point,
        "n_events_after_preselection": len(events),
        "feature_table": feature_table_name,
        "n_features": len(features),
        "features": features,
        "split": split_settings(card),
        "split_audit": split_audit,
        "validation_auc": primary["validation_auc"],
        "validation_signal": int((validation["class"] == 1).sum()),
        "validation_background": int((validation["class"] == 0).sum()),
        "random_seed": int(card["bdt"].get("random_seed", 42)),
        "effective_training_settings": training_plan(card),
        "split_stratification": stratify_kind,
        "train_signal": int((train["class"] == 1).sum()),
        "train_background": int((train["class"] == 0).sum()),
        "test_signal": int((test["class"] == 1).sum()),
        "test_background": int((test["class"] == 0).sum()),
        "roc_auc": auc,
        "accuracy_at_0p5": accuracy,
        "primary_classifier": primary["name"],
        "best_classifier": best["name"],
        "classifiers": [{"name": cr["name"], "auc": cr["auc"], "validation_auc": cr["validation_auc"], "accuracy": cr["accuracy"]} for cr in clf_results],
        "warning": (
            "Held-out sample-level classifier metrics. Physical yields require "
            "cross sections, branching factors, efficiencies, and luminosity."
        ),
    }
    (point_output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {
        "point": point,
        "test": test,
        "validation": validation,
        "counts": count_frame,
        "features": features,
        "auc": auc,
        "accuracy": accuracy,
        "point_output": point_output,
        "best_classifier": best["name"],
        "primary_classifier": primary["name"],
        "classifiers": [
            {"name": cr["name"], "auc": cr["auc"], "validation_auc": cr["validation_auc"], "accuracy": cr["accuracy"]}
            for cr in clf_results
        ],
        "summary": {
            "scan_point": point,
            "events_after_preselection": len(events),
            "train_signal": metadata["train_signal"],
            "train_background": metadata["train_background"],
            "test_signal": metadata["test_signal"],
            "validation_signal": metadata["validation_signal"],
            "validation_background": metadata["validation_background"],
            "validation_auc": primary["validation_auc"],
            "test_background": metadata["test_background"],
            "roc_auc": auc,
            "accuracy_at_0p5": accuracy,
            "primary_classifier": primary["name"],
            "best_classifier": best["name"],
        },
    }


def sample_spec(card: dict, name: str) -> dict:
    return next(sample for sample in card["samples"] if sample["name"] == name)


def preselection_efficiency(result: dict, sample_name: str) -> float:
    row = result["counts"].loc[result["counts"]["sample"] == sample_name]
    if len(row) != 1:
        raise ValueError(f"Expected one count row for sample {sample_name}")
    return float(row.iloc[0]["preselection_efficiency"])


def significance_per_sqrt_ab(s: float, b: float, formula: str) -> float:
    if not np.isfinite([s, b]).all() or s <= 0 or b <= 0:
        return 0.0
    if formula == "s_over_sqrt_s_plus_b":
        return s / math.sqrt(s + b)
    if formula == "s_over_sqrt_b":
        return s / math.sqrt(b) if b > 0 else float("inf")
    if formula == "asimov":
        if b <= 0:
            return math.sqrt(2.0 * s)
        value = 2.0 * ((s + b) * math.log1p(s / b) - s)
        return math.sqrt(max(value, 0.0))
    raise ValueError(f"Unsupported significance formula: {formula}")


def required_luminosity(s: float, b: float, target: float, formula: str) -> float:
    z_one = significance_per_sqrt_ab(s, b, formula)
    if z_one == 0:
        return float("inf")
    if math.isinf(z_one):
        return 0.0
    return (target / z_one) ** 2


def rate_at_cut(
    card: dict, result: dict, point: Any, cut: float, split: str = "test"
) -> tuple[float, float, list[dict]]:
    factor = float(card["normalization"].get("events_per_fb_ab", 1000.0))
    signal_rate = 0.0
    background_rate = 0.0
    rows = []
    for sample in card["samples"]:
        sample_test = result[split][result[split]["sample"] == sample["name"]]
        scores = sample_test["bdt_score"]
        mask = scores > cut if card["cut_optimization"].get("pass_condition", ">") == ">" else scores >= cut
        passed = int(mask.sum()) if np.isfinite(cut) else 0
        total = len(sample_test)
        bdt_eff = passed / total if total and np.isfinite(cut) else float("nan")
        pre_eff = preselection_efficiency(result, sample["name"])
        total_eff = pre_eff * bdt_eff
        xs = float(
            at_point(
                sample["cross_section_fb"],
                point,
                f"{sample['name']}.cross_section_fb",
            )
        )
        branching = float(
            at_point(
                sample["branching_factor"],
                point,
                f"{sample['name']}.branching_factor",
            )
        )
        extra = float(
            at_point(
                sample.get("normalization_factor", 1.0),
                point,
                f"{sample['name']}.normalization_factor",
            )
        )
        extra = result.get("normalization", {}).get(sample["name"], extra)
        cross_section_source = at_point(
            sample["cross_section_source"],
            point,
            f"{sample['name']}.cross_section_source",
        )
        branching_source_value = sample.get(
            "branching_factor_source",
            "included in after-decay cross section",
        )
        branching_source = (
            at_point(
                branching_source_value,
                point,
                f"{sample['name']}.branching_factor_source",
            )
            if isinstance(branching_source_value, dict)
            else branching_source_value
        )
        rate = xs * branching * extra * total_eff * factor
        if sample["role"] == "signal":
            signal_rate += rate
        else:
            background_rate += rate
        rows.append(
            {
                "scan_point": point,
                "sample": sample["name"],
                "role": sample["role"],
                "cut": cut,
                "evaluation_split": split,
                "kept": passed,
                "total": total,
                "bdt_efficiency": bdt_eff,
                "preselection_efficiency": pre_eff,
                "total_efficiency": total_eff,
                "cross_section_fb": xs,
                "cross_section_stage": sample["cross_section_stage"],
                "cross_section_source": cross_section_source,
                "branching_factor": branching,
                "branching_factor_source": branching_source,
                "normalization_factor": extra,
                "luminosity_conversion_events_per_fb_ab": factor,
                "numeric_substitution_per_ab": (
                    f"{xs:.12g} fb × {branching:.12g} × {extra:.12g} × "
                    f"{pre_eff:.12g} × {bdt_eff:.12g} × {factor:.12g} "
                    f"= {rate:.12g} events/ab^-1"
                ),
                "events_per_ab": rate,
            }
        )
    return signal_rate, background_rate, rows


def _validation_objectives(card, results, objectives):
    """Give each objective aggregate validation rates only. Freeze all winners together."""
    rows, winners = [], {}
    for point, result in results.items():
        rates = {}
        for ext in objectives:
            spec = ext.spec
            opt = spec["optimize"]
            candidates = []
            for cut in opt["grid"]:
                if cut not in rates:
                    rates[cut] = rate_at_cut(card, result, point, cut, split="validation")[:2]
                signal, background = rates[cut]
                data = dict(signal_events_per_ab=signal, background_events_per_ab=background,
                            selected_bdt_cut=cut, point=point)
                value = (scalar_extension(spec, ext.compute, data)
                         if background > 0 and np.isfinite([signal, background]).all() else float("nan"))
                candidates.append(dict(scan_point=point, cut=cut, objective=spec["name"], unit=spec["unit"],
                                       signal=signal, background=background, value=value,
                                       evaluation_split="validation"))
            finite = [row["value"] for row in candidates if math.isfinite(row["value"])]
            if not finite:
                raise ValueError(f"No finite validation objective for {spec['name']} at {point}")
            best = (min if opt["direction"] == "min" else max)(finite)
            width = opt["relative_tolerance"]
            limit = best + abs(best)*width if opt["direction"] == "min" else best - abs(best)*width
            for row in candidates:
                row["in_band"] = row["value"] <= limit if opt["direction"] == "min" else row["value"] >= limit
            chosen = min(row["cut"] for row in candidates if row["in_band"])
            for row in candidates:
                row["selected"] = row["cut"] == chosen
            if spec["name"] == card["cut_optimization"]["objective"]:
                winners[point] = chosen
            rows.extend(candidates)
    return winners, None, pd.DataFrame(rows)


def _winners(decision, point):
    if not decision or "objective" not in decision[2]:
        return {}
    scan = decision[2]
    selected = scan.loc[scan.selected & (scan.scan_point == point)]
    return dict(zip(selected.objective, selected.cut))


def _optimize(card, results):
    objectives = [e for e in extensions(card) if "optimize" in e.spec]
    if objectives:
        return _validation_objectives(card, results, objectives)
    cut_cfg = {**CUT_DEFAULTS, **card["cut_optimization"]}
    cut_mode = cut_cfg.get("mode", "common")
    cuts = np.arange(
        float(cut_cfg.get("min", 0.05)),
        float(cut_cfg.get("max", 0.95)) + 0.5 * float(cut_cfg.get("step", 0.01)),
        float(cut_cfg.get("step", 0.01)),
    )
    formula = card["significance"]["formula"]
    optimize_target = float(cut_cfg.get("target_sigma", 5))
    scan_rows = []
    selected_cuts: dict[Any, float] = {}
    if cut_mode == "common":
        for cut in cuts:
            lumis = []
            for point, result in results.items():
                s, b, _ = rate_at_cut(card, result, point, float(cut), split="validation")
                lumis.append(required_luminosity(s, b, optimize_target, formula))
            finite = np.asarray(lumis, dtype=float)
            mean_lumi = (
                float(np.mean(finite[np.isfinite(finite)]))
                if np.isfinite(finite).all()
                else float("inf")
            )
            scan_rows.append(
                {
                    "scan_point": "all",
                    "cut": float(cut),
                    "required_luminosity": mean_lumi,
                }
            )
        cut_scan = pd.DataFrame(scan_rows)
        finite = np.isfinite(cut_scan["required_luminosity"])
        common_cut = float(
            cut_scan.loc[
                cut_scan.loc[finite, "required_luminosity"].idxmin(), "cut"
            ]
        ) if finite.any() else float("nan")
        selected_cuts = {point: common_cut for point in results}
    else:
        common_cut = None
        for point, result in results.items():
            point_rows = []
            for cut in cuts:
                s, b, _ = rate_at_cut(card, result, point, float(cut), split="validation")
                point_rows.append(
                    {
                        "scan_point": point,
                        "cut": float(cut),
                        "required_luminosity": required_luminosity(
                            s, b, optimize_target, formula
                        ),
                    }
                )
            point_scan = pd.DataFrame(point_rows)
            finite = np.isfinite(point_scan["required_luminosity"])
            selected_cuts[point] = float(
                point_scan.loc[
                    point_scan.loc[finite, "required_luminosity"].idxmin(), "cut"
                ]
            ) if finite.any() else float("nan")
            scan_rows.extend(point_rows)
        cut_scan = pd.DataFrame(scan_rows)
    cut_scan["evaluation_split"] = "validation"
    return selected_cuts, common_cut, cut_scan


def verify_freeze(output, digest):
    path = output / "freeze.json"
    if not path.is_file() or file_hash(path) != digest:
        raise ValueError("Missing or altered freeze")
    doc = json.loads(path.read_text())
    required = {"resolved.json", "environment.json", "state.joblib", "inputs.json", "scripts/run_analysis.py", "analysis_cards/study.yaml"}
    if (not doc.get("points") or not required.issubset(doc.get("files", {}))
            or doc.get("stage") not in {"develop", "bdt", "full"}
            or [p["point"] for p in doc["points"]] != doc["card"]["scan"]["points"]
            or any(not p.get("features") or not p.get("primary") or "cut" not in p for p in doc["points"])):
        raise ValueError("Incomplete freeze")
    for name, expected in doc["files"].items():
        if not (output / name).resolve().is_relative_to(output.resolve()) or not (output / name).is_file() or file_hash(output / name) != expected:
            raise ValueError(f"Invalid frozen artifact {name}")
    return doc


def run_scan(card, output, stage):
    if stage not in {"bdt", "full", "develop"} or get_parity_profile(card):
        raise ValueError("Expected generic scan stage")
    if (output / "freeze.json").exists() or (output / "state.joblib").exists():
        raise FileExistsError("A frozen run requires a new directory")
    full = stage != "bdt"
    validate_card(card, "full" if full else "bdt")
    reproduce.snapshot(sys.modules[__name__], card, output, stage)
    if load_card(output / "analysis_cards/study.yaml") != card:
        raise ValueError("Authored card changed before development")
    registered = list(extensions(card))
    scales = {p: normalization_scales(card, p, registered) if full else {} for p in card["scan"]["points"]}
    if full:
        quantity_audit(card, "full")
    prepared = {p: _prepare_point(card, p, output) for p in scales}
    if len(prepared) > 1:
        check_shared_roles(prepared, split_settings(card)["group_by"])
    states = {p: dict(_develop(card, **prepared[p]), normalization=factors) for p, factors in scales.items()}
    validation = {p: dict(validation=r["validation"], normalization=r["normalization"], counts=pd.DataFrame(r["count_rows"]))
                  for p, r in states.items()}
    decision = _optimize(card, validation) if full else None
    if (decision and card["cut_optimization"].get("mode", "common") == "common"
            and not np.isfinite(decision[1])):
        decision[2].to_csv(output / "validation_cut_scan.csv", index=False)
        raise ValueError("Unresolved common cut")
    expected = json.loads((output / "inputs.json").read_text())
    for key, sha in expected.items():
        if file_hash(PROJECT / key) != sha:
            raise ValueError(f"Input changed during development: {key}")
    for ext in registered:
        for name, path in ext.files.items():
            saved = output / "inputs" / card["analysis"]["name"] / name
            if file_hash(saved) != file_hash(path):
                raise ValueError(f"Extension changed during development: {name}")
    if file_hash(Path(__file__)) != file_hash(output / "scripts/run_analysis.py"):
        raise ValueError("Runner changed during development")
    joblib.dump((card, states, decision), output / "state.joblib")
    points = []
    for point, state in states.items():
        primary = state["primary"]
        points.append(dict(point=point, cuts=_winners(decision, point), features=state["features"], primary=primary["name"],
                           best_iteration=getattr(primary["model"], "best_iteration", None),
                           cut=decision[0][point] if full and np.isfinite(decision[0][point]) else None))
    reproduce.write_definition(sys.modules[__name__], card, output, stage, states, points)
    files = {f.relative_to(output).as_posix(): file_hash(f) for f in output.rglob("*") if f.is_file()}
    doc = dict(points=points, files=files, stage=stage, split=split_settings(card),
               parameters={str(p): {cr["name"]: cr["model"].get_params()
                           for cr in state["classifiers"] if hasattr(cr["model"], "get_params")}
                           for p, state in states.items()},
               training=training_plan(card), card=card,
               sources={name: file_hash(path) for e in registered for name, path in e.files.items()},
               runner=file_hash(Path(__file__)))
    temp = output / "freeze.tmp"
    temp.write_text(json.dumps(doc, indent=2, default=str), encoding="utf8")
    digest = file_hash(temp)
    temp.rename(output / "freeze.json")
    (output / "freeze.sha256").write_text(digest)
    if stage == "develop":
        verify_freeze(output, digest)
        return {}
    return evaluate(output, digest, output)


def record_access(output, digest, doc, status, action, attempt):
    """Record known test contacts. A local history can never certify a fresh holdout."""
    import hashlib
    import os
    directory = Path(os.environ.get("ML_COLLIDER_ACCESS_DIR") or PROJECT / ".ml-collider-access")
    directory.mkdir(parents=True, exist_ok=True)
    keys = set()
    for filename in doc["files"]:
        if filename.endswith("/split_assignments.csv"):
            table = pd.read_csv(output / filename, usecols=["_event_key", "split"])
            keys.update(table.loc[table.split == "test", "_event_key"])
    if not keys:
        raise ValueError("Missing test membership")
    members = sorted(keys)
    identity = hashlib.sha256(json.dumps(members).encode()).hexdigest()
    index = directory / (identity + ".json")
    if not index.exists():
        index.write_text(json.dumps(members), encoding="utf8")
    ledger = directory / "access.jsonl"
    local = output / "access.jsonl"
    prior = set()
    if status == "attempt":
        for path in {local, ledger, PROJECT / "access.jsonl"}:
            if path.is_file():
                for line in path.read_text(encoding="utf8").splitlines():
                    row = json.loads(line)
                    if row["status"] == "attempt" and row.get("membership"):
                        prior.add(row["membership"])
    overlap = {}
    for other in prior:
        if len(other) != 64 or any(c not in "0123456789abcdef" for c in other):
            raise ValueError("Invalid ledger identity")
        path = directory / (other + ".json")
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != other:
                raise ValueError("Changed access membership")
            count = len(keys.intersection(json.loads(data)))
            if count:
                overlap[other] = count
    row = dict(time=datetime.now().isoformat(), digest=digest, status=status, stage=doc["stage"],
               action=action, attempt=attempt, membership=identity, inputs=doc["files"]["inputs.json"],
               unobserved_history="unknown")
    if status == "attempt":
        row["known_test_overlap"] = overlap
    for path in (local, ledger):
        with path.open("a", encoding="utf8") as stream:
            print(json.dumps(row), file=stream)


def report_complete(output, results):
    digest = (output / "freeze.sha256").read_text().strip()
    doc = verify_freeze(output, digest)
    action, attempt = next(iter(results.values()))["access"]
    record_access(output, digest, doc, "report_complete", action, attempt)


def evaluate(output, digest, destination):
    doc = verify_freeze(output, digest)
    if doc["stage"] == "develop":
        raise ValueError(reproduce.DEVELOP_ONLY)
    if file_hash(Path(__file__)) != doc["runner"]:
        raise ValueError("Runner changed")
    authored = load_card(output / "analysis_cards/study.yaml")
    if json.loads(json.dumps(authored)) != doc["card"]:
        raise ValueError("Frozen card mismatch")
    for name, expected in doc["sources"].items():
        path = PROJECT / "inputs" / authored["analysis"]["name"] / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Stale extension: {name}")
    import uuid
    import os
    attempt = uuid.uuid4().hex
    action = "replay" if destination != output else os.environ.get("ML_COLLIDER_ACTION", doc["stage"])
    def log(status):
        record_access(output, digest, doc, status, action, attempt)
    frozen_root = output / "inputs" / authored["analysis"]["name"]
    inference = []
    for spec in authored.get("extensions", []):
        if spec["kind"] == "inference":
            files = reproduce.extension_files(frozen_root.resolve(), spec)
            inference.append((spec, reproduce.load_compute(files, spec)))
    log("attempt")
    try:
        card, states, decision = joblib.load(output / "state.joblib")
        for point in doc["points"]:
            key = point["point"]
            state = states[key]
            cut = decision[0][key] if decision else None
            if (_winners(decision, key) != point["cuts"] or state["primary"]["name"] != point["primary"] or state["features"] != point["features"]
                    or (cut if cut is not None and np.isfinite(cut) else None) != point["cut"]):
                raise ValueError("Frozen state mismatch")
        results = {}
        for p, state in states.items():
            results[p] = _report_point(card, p, destination, state)
            results[p]["access"] = (action, attempt)
            results[p]["inference"] = inference
            results[p]["normalization"] = state["normalization"]
            results[p]["decision"] = decision
            results[p]["frozen_card"] = card
    except BaseException:
        log("failed")
        raise
    log("scoring_complete")
    return results


def run_full(card: dict, results: dict[Any, dict], output: Path) -> dict:
    if get_parity_profile(card):
        import flow

        context = ensure_profile_context(card, PROJECT, output)
        full = flow.finalize(card, results, output, context)
        # Presentation layer: lift metrics and score plots to the top-level
        # workspace results/ (non-contract, zero numeric changes).
        flow.surface_presentation(PROJECT, output, full, card)
        return full
    cut_cfg = {**CUT_DEFAULTS, **card["cut_optimization"]}
    cut_mode = cut_cfg.get("mode", "common")
    formula = card["significance"]["formula"]
    optimize_target = float(cut_cfg.get("target_sigma", 5))
    first = next(iter(results.values()))
    if "decision" in first:
        decision = first["decision"]
        if decision is None or any(r.get("decision") is not decision for r in results.values()):
            raise ValueError("A common full-scan freeze is required")
        if any(r["frozen_card"] != card for r in results.values()) or list(results) != card["scan"]["points"]:
            raise ValueError("Reporting request differs from frozen card")
        selected_cuts, common_cut, cut_scan = decision
    else:
        # Historical offline tables can be inspected without a trained model.
        decision = _optimize(card, results)
        selected_cuts, common_cut, cut_scan = decision
    cut_scan.to_csv(output / "validation_cut_scan.csv", index=False)
    cut_scan.to_csv(output / "common_cut_scan.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 4.7))
    custom = "objective" in cut_scan
    if custom:
        primary = cut_cfg["objective"]
        curves = cut_scan.loc[cut_scan.objective == primary]
        for point, group in curves.groupby("scan_point"):
            ax.plot(group.cut, group.value, label=str(point))
    elif cut_mode == "common":
        ax.plot(
            cut_scan["cut"],
            cut_scan["required_luminosity"],
            color="purple",
        )
        ax.axvline(
            common_cut,
            linestyle="--",
            color="black",
            label=f"best common cut = {common_cut:.2f}",
        )
    else:
        for point, group in cut_scan.groupby("scan_point", sort=False):
            ax.plot(group["cut"], group["required_luminosity"], label=str(point))
    ax.set(
        xlabel="BDT score cut",
        ylabel=f"{primary} [{curves.unit.iloc[0]}]" if custom else f"Required L for {optimize_target:g} sigma [ab$^{{-1}}$]",
        title=(
            "Common BDT-cut optimization"
            if cut_mode == "common"
            else "Per-point BDT-cut optimization"
        ),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "common_cut_scan.png", dpi=190)
    plt.close(fig)

    efficiency_rows = []
    objective_rows = []
    reach_rows = []
    inference = first.get("inference", [])
    targets = [float(value) for value in card["significance"]["targets"]]
    cut_summary_rows = []
    for point, result in results.items():
        selected_cut = selected_cuts[point]
        cut_summary_rows.append(
            {"scan_point": point, "selected_bdt_cut": selected_cut, **_winners(decision,point)}
        )
        s, b, rows = rate_at_cut(card, result, point, selected_cut)
        efficiency_rows.extend(rows)
        row = {
            "scan_point": point,
            "selected_bdt_cut": selected_cut,
            "signal_events_per_ab": s,
            "background_events_per_ab": b,
        }
        if cut_mode == "common":
            # Preserve the original output column for older notebooks.
            row["common_bdt_cut"] = selected_cut
        for target in targets:
            row[f"L_{target:g}sigma_ab-1"] = required_luminosity(
                s, b, target, formula
            )
        for spec, compute in inference:
            key = "inference_" + spec["name"]
            cut = _winners(decision, point).get(spec["name"], selected_cut)
            sig, bg, breakdown = rate_at_cut(card, result, point, cut) if cut != selected_cut else (s, b, rows)
            inputs = dict(point=point, selected_bdt_cut=cut, signal_events_per_ab=sig, background_events_per_ab=bg)
            row[key] = (scalar_extension(spec, compute, inputs)
                        if np.isfinite([sig, bg, cut]).all() else float("nan"))
            if "optimize" in spec:
                row[key + "_cut"] = cut
                objective_rows.extend(dict(item, objective=spec["name"]) for item in breakdown)
            row[key + "_unit"] = spec["unit"]
        reach_rows.append(row)
    efficiencies = pd.DataFrame(efficiency_rows)
    reach = pd.DataFrame(reach_rows).sort_values("scan_point")
    pd.DataFrame(cut_summary_rows).to_csv(
        output / "selected_bdt_cuts.csv", index=False
    )
    efficiencies.to_csv(output / "cut_efficiencies.csv", index=False)
    efficiencies.to_csv(output / "section2_yield_breakdown.csv", index=False)
    if objective_rows:
        pd.DataFrame(objective_rows).to_csv(output / "objective_yields.csv", index=False)
    reach.to_csv(output / "yields_and_reach.csv", index=False)

    plot = card["plot"]
    colors = ["red", "green", "royalblue", "darkorange", "purple"]
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.linewidth": 1.0,
        }
    ):
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        plot_kind = plot.get("kind", "reach")
        if plot_kind == "inference":
            ax.plot(reach["scan_point"], reach["inference_" + primary], marker="o", label=primary)
        elif plot_kind == "cross_section":
            xsec_rows = efficiencies.copy()
            xsec_rows["effective_cross_section_after_selection_fb"] = (
                xsec_rows["cross_section_fb"]
                * xsec_rows["branching_factor"]
                * xsec_rows["normalization_factor"]
                * xsec_rows["total_efficiency"]
            )
            for index, (role, group) in enumerate(
                xsec_rows.groupby("role", sort=False)
            ):
                curve = (
                    group.groupby("scan_point")[
                        "effective_cross_section_after_selection_fb"
                    ]
                    .sum()
                    .reset_index()
                )
                ax.plot(
                    curve["scan_point"],
                    curve["effective_cross_section_after_selection_fb"],
                    color=colors[index % len(colors)],
                    linewidth=1.5,
                    marker="o",
                    label=f"{role} after BDT",
                )
            xsec_rows.to_csv(output / "cross_section_plot_values.csv", index=False)
        else:
            for index, target in enumerate(targets):
                column = f"L_{target:g}sigma_ab-1"
                label = plot.get("curve_labels", {}).get(
                    f"{target:g}", f"{target:g} sigma"
                )
                ax.plot(
                    reach["scan_point"],
                    reach[column],
                    color=colors[index % len(colors)],
                    linewidth=1.5,
                    marker="o",
                    markersize=4.5,
                    label=label,
                )
        ax.set_xlabel(card["scan"]["x_label"], fontsize=16)
        ax.set_ylabel(plot["y_label"], fontsize=16)
        ax.set_title(plot["title"], fontsize=16, pad=5)
        if plot.get("y_scale", "linear") == "log":
            ax.set_yscale("log")
        if plot.get("y_min") is not None and plot.get("y_max") is not None:
            ax.set_ylim(float(plot["y_min"]), float(plot["y_max"]))
        if plot.get("x_scale") == "log":
            ax.set_xscale("log")
        if plot.get("x_min") is not None and plot.get("x_max") is not None:
            ax.set_xlim(float(plot["x_min"]), float(plot["x_max"]))
        ax.set_xticks(np.asarray(card["scan"]["points"], dtype=float))
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.legend(frameon=True, facecolor="white", edgecolor="0.45")
        fig.tight_layout()
        final_plot_file = (
            "final_cross_section_plot.png"
            if plot_kind == "cross_section"
            else "final_reach_plot.png"
        )
        fig.savefig(output / final_plot_file, dpi=240)
        plt.close(fig)
    return {
        "cut_mode": cut_mode,
        "common_cut": common_cut,
        "selected_cuts": {
            point_key(point): cut for point, cut in selected_cuts.items()
        },
        "formula": formula,
        "targets": targets,
        "plot_kind": plot.get("kind", "reach"),
        "final_plot_file": final_plot_file,
        "reach_records": reach.to_dict(orient="records"),
    }


def classifier_comparison_plot(
    clf_results: list[dict], point: Any, output: Path
) -> None:
    """Bar chart comparing AUC across classifiers for one scan point."""
    if len(clf_results) < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    names = [r["name"] for r in clf_results]
    aucs = [r["auc"] for r in clf_results]
    colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed"]
    bars = ax.bar(range(len(names)), aucs, color=colors[: len(names)], edgecolor="0.3")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("AUC")
    ax.set_title(f"Classifier comparison — {point}")
    ax.set_ylim(min(aucs) - 0.02, min(1.0, max(aucs) + 0.02))
    for bar, auc_val in zip(bars, aucs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{auc_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output / "classifier_comparison.png", dpi=190)
    plt.close(fig)
    print(f"  Comparison plot saved: {output / 'classifier_comparison.png'}")


def combined_score_plot(card: dict, results: dict[Any, dict], output: Path):
    n = len(results)
    columns = min(3, n)
    rows = int(math.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5.1 * columns, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(0.0, 1.0, 51)
    for ax, (point, result) in zip(axes, results.items()):
        test = result["test"]
        for label, name, color in [
            (0, "Background", "#2563eb"),
            (1, "Signal", "#dc2626"),
        ]:
            ax.hist(
                test.loc[test["class"] == label, "bdt_score"],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=color,
                label=name,
            )
        if card["bdt"].get("score_plot_log_y", True):
            ax.set_yscale("log")
        ax.set(
            xlabel="BDT signal score",
            ylabel="Normalized density",
            title=f"{card['scan']['parameter']}={point}, AUC={result['auc']:.4f}",
            xlim=(0, 1),
        )
        ax.legend()
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(
        f"{card['analysis']['name']} — held-out test samples", fontsize=15
    )
    fig.tight_layout()
    fig.savefig(output / "combined_bdt_scores.png", dpi=190)
    plt.close(fig)


def write_report(
    card: dict,
    output: Path,
    summaries: pd.DataFrame,
    full_result: dict | None,
):
    lines = [
        f"# Analysis report: {card['analysis']['name']}",
        "",
        card["analysis"].get("description", ""),
        "",
        "## BDT results",
        "",
        "| scan point | test signal | test background | AUC | accuracy@0.5 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in summaries.to_dict(orient="records"):
        lines.append(
            f"| {row['scan_point']} | {row['test_signal']} | "
            f"{row['test_background']} | {row['roc_auc']:.5f} | "
            f"{row['accuracy_at_0p5']:.5f} |"
        )
    lines.extend(
        [
            "",
            "All classifier metrics and score plots use held-out test events.",
            "They are sample-level metrics, not physical discovery claims.",
        ]
    )
    # Add classifier comparison if available
    comp_path = output / "classifier_comparison.csv"
    if comp_path.is_file():
        comp = pd.read_csv(comp_path)
        lines.extend(["", "## Classifier comparison", ""])
        for point, group in comp.groupby("scan_point"):
            lines.append(f"### Scan point {point}")
            lines.append("| classifier | AUC | accuracy | best |")
            lines.append("|---:|---:|---:|:---:|")
            for _, row in group.iterrows():
                lines.append(
                    f"| {row['classifier']} | {row['auc']:.5f} | "
                    f"{row['accuracy']:.5f} | {row['best']} |"
                )
            lines.append("")
    if full_result:
        if full_result["cut_mode"] == "common":
            cut_line = f"- Common BDT cut: `{full_result['common_cut']:.2f}`"
        else:
            cut_line = "- Per-point BDT cuts: `selected_bdt_cuts.csv`"
        lines.extend(
            [
                "",
                "## Cut, yields, and significance",
                "",
                cut_line,
                f"- Significance formula: `{full_result['formula']}`",
                "- Normalized rates and required luminosities: `yields_and_reach.csv`",
                f"- Final plot: `{full_result['final_plot_file']}`",
            ]
        )
    (output / "ANALYSIS_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def classifier_summary(result):
    return (f"validation_best={result['best_classifier']}, primary={result['primary_classifier']}, "
            f"primary_test_AUC={result['auc']:.5f}, primary_test_accuracy@0.5={result['accuracy']:.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a YAML-configured collider BDT and significance analysis"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--stage", choices=("validate", "bdt", "full", "develop", "review"), default="bdt"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional new output directory; it must not already exist",
    )
    parser.add_argument("--review-file", type=Path, help="Write a new private effective review JSON")
    parser.add_argument("--declarations", type=Path, help="Optional YAML of declared input origins")
    parser.add_argument("--endpoint", choices=("bdt", "full"))
    args = parser.parse_args()
    if (args.review_file and args.stage != "review") or ((args.declarations or args.endpoint) and not args.review_file):
        parser.error("Use --stage review --review-file PATH for effective settings")
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        parser.error(f"Config not found: {config_path}")
    set_workspace(config_path)
    card = load_card(config_path)
    if args.stage == "review":
        if args.review_file:
            declared = yaml.safe_load(args.declarations.read_text(encoding="utf8")) if args.declarations else None
            report = review_settings(card, declared, args.endpoint or "full")
            payload = json.dumps(report, indent=2, default=str, allow_nan=False)
            with args.review_file.open("x", encoding="utf8") as stream:
                stream.write(payload)
        print(json.dumps(confirmation_hashes(card), indent=2))
        return
    if args.stage == "develop" and get_parity_profile(card):
        parser.error("develop requires a generic card")
    validation = validate_card(card, "full" if args.stage == "develop" else args.stage)
    print(
        f"VALID: {card['analysis']['name']}; "
        f"{len(card['scan']['points'])} scan point(s); "
        f"{len(card['samples'])} process sample(s)"
    )
    print(f"Unique input files: {len({row['path'] for row in validation['files']})}")
    if args.stage == "validate":
        return

    study = card["analysis"]["name"]
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else PROJECT
        / study
        / "output"
        / f"{study}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    shutil.copy2(config_path, output / "analysis_card_used.yaml")
    input_audit(card, validation).to_csv(
        output / "section1_input_file_audit.csv", index=False
    )
    quantity_audit(card, args.stage).to_csv(
        output / "section2_quantity_audit.csv", index=False
    )

    record_environment(output, card, PROJECT)
    results: dict[Any, dict] = {}
    if get_parity_profile(card):
        import profiles
        context = ensure_profile_context(card, PROJECT, output)
        for point in card["scan"]["points"]:
            result = train_point(card, point, output)
            results[point] = result
            print(
                f"{card['scan']['parameter']}={point}: "
                f"test_AUC={result['test_auc']:.5f}, "
                f"sensitivity_cut={result['sensitivity_cut']:.4f}, "
                f"G_2sigma={result['G_limit']:.6g}"
            )
        full_result = (
            run_full(card, results, output) if args.stage == "full" else None
        )
        manifest = {
            "analysis_name": card["analysis"]["name"],
            "stage": args.stage,
            "parity_profile": get_parity_profile(card),
            "protocol_prompt": profiles.prompt_provenance(card, PROJECT),
            "confirmation_record": card["intake"],
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "project_root": str(PROJECT),
            "config": str(config_path),
            "output": str(output),
            "versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
            },
            "input_files": validation["files"],
            "full_result": full_result,
            "scientific_warning": (
                "Template-transfer production rates under the declared "
                "coupling model; see README and audits for provenance and "
                "interpretation limits."
            ),
        }
        (output / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        print(f"Outputs: {output}")
        return
    results = run_scan(card, output, args.stage)
    if args.stage == "develop":
        return
    for point, result in results.items():
        print(f"{card['scan']['parameter']}={point}: {classifier_summary(result)}")
    combined_score_plot(card, results, output)
    summaries = pd.DataFrame([result["summary"] for result in results.values()])
    summaries.to_csv(output / "bdt_summary.csv", index=False)

    # Save classifier comparison table
    comparison_rows = []
    for point, result in results.items():
        for clf in result.get("classifiers", []):
            comparison_rows.append({
                "scan_point": point,
                "classifier": clf["name"],
                "auc": clf["auc"],
                "accuracy": clf["accuracy"],
                "best": "yes" if clf["name"] == result.get("best_classifier", "") else "",
            })
    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(
            output / "classifier_comparison.csv", index=False
        )

    full_result = run_full(card, results, output) if args.stage == "full" else None
    write_report(card, output, summaries, full_result)
    manifest = {
        "analysis_name": card["analysis"]["name"],
        "stage": args.stage,
        "confirmation_record": card["intake"],
        "effective_training_settings": training_plan(card),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT),
        "config": str(config_path),
        "output": str(output),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "input_files": validation["files"],
        "bdt_summary": summaries.to_dict(orient="records"),
        "full_result": full_result,
        "scientific_warning": (
            "Interpret results only with the input level, normalization, "
            "selection, statistical formula, and systematic assumptions stated."
        ),
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report_complete(output, results)
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
