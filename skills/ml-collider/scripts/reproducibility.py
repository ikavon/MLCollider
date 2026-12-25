"""Shared, versioned data preparation and run provenance; no physics defaults."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROTOCOL_VERSION = "0.1.2"
SHA256_GROUP_STRATEGY = "sha256_event_group"
HASH_BUCKET_MODULUS = 10000


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_hash(frame):
    """Bind column order, dtype, row order and values (including labels)."""
    schema = json.dumps([(str(c), str(t)) for c, t in zip(frame.columns, frame.dtypes)])
    return hashlib.sha256(schema.encode() + pd.util.hash_pandas_object(
        frame, index=False).to_numpy().tobytes()).hexdigest()


def split_settings(card):
    if "test_fraction" in card.get("bdt", {}):
        raise ValueError("v0.1.2: move bdt.test_fraction to split.test_fraction and explicitly set all three fractions.")
    cfg = dict(train_fraction=0.6, validation_fraction=0.2, test_fraction=0.2,
               random_seed=42, stratify_by=["class"], group_by=None,
               reuse_saved_split=True, cache_dir=None, strategy="default")
    unknown = set(card.get("split", {})) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown split settings: {sorted(unknown)}")
    cfg.update(card.get("split", {}))
    if cfg["strategy"] not in KNOWN_SPLIT_STRATEGIES:
        raise ValueError(
            f"split.strategy must be one of {sorted(KNOWN_SPLIT_STRATEGIES)}; "
            "unknown strategies are never silently ignored"
        )
    if cfg["strategy"] == "stable_hash_v1" and cfg["stratify_by"]:
        raise ValueError("stable_hash_v1 requires explicit stratify_by: [] (approximate fractions)")
    if cfg["strategy"] == SHA256_GROUP_STRATEGY:
        if cfg["stratify_by"] != ["nbkg"] or cfg["group_by"] is not None:
            raise ValueError(
                "split.strategy=sha256_event_group keeps the same card shape as "
                "separate_signal_background (integer nbkg strata, no group_by); "
                f"got stratify_by={cfg['stratify_by']!r}, group_by={cfg['group_by']!r}"
            )
    if cfg["strategy"] == "separate_signal_background":
        if cfg["stratify_by"] != ["nbkg"]:
            raise ValueError(
                "split.strategy=separate_signal_background requires "
                "split.stratify_by: [nbkg] (background-only integer strata)"
            )
        if cfg["group_by"] is not None:
            raise ValueError(
                "separate_signal_background does not support group_by; the "
                "background strata are the integer nbkg process codes"
            )
    fractions = np.array([cfg[k] for k in ("train_fraction", "validation_fraction", "test_fraction")], dtype=float)
    if not np.isfinite(fractions).all() or (fractions <= 0).any() or not np.isclose(fractions.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("split fractions must be positive and sum to 1")
    if not isinstance(cfg["random_seed"], int) or not 0 <= cfg["random_seed"] < 2**32:
        raise ValueError("split.random_seed must be an integer in [0, 2**32)")
    if not isinstance(cfg["stratify_by"], list) or not all(isinstance(c, str) for c in cfg["stratify_by"]):
        raise ValueError("split.stratify_by must be a list of column names (or [] for no stratification)")
    if cfg["group_by"] is not None and not isinstance(cfg["group_by"], str):
        raise ValueError("split.group_by must be a column name or null")
    if not isinstance(cfg["reuse_saved_split"], bool):
        raise ValueError("split.reuse_saved_split must be Boolean")
    return cfg


KNOWN_SPLIT_STRATEGIES = {"default", "stable_hash_v1", "separate_signal_background",
                          SHA256_GROUP_STRATEGY}


def event_bucket(event_key: str, modulus: int = HASH_BUCKET_MODULUS) -> int:
    """Hash bucket id: set by event identity alone -- independent of load
    order, random seed, and platform.

    Takes the first 16 hex digits of the sha256 digest (64 bit) and reduces
    modulo the bucket count; the distribution is uniform enough over a 2^64
    domain. The hex prefix is used instead of an int conversion so that
    sha256().digest() and int bit-width handling agree exactly across
    Python versions.
    """
    import hashlib

    digest = hashlib.sha256(str(event_key).encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % int(modulus)


def _sha256_group_parts(events, cfg):
    """Hash membership strategy: within each nbkg stratum, carve
    train/validation/test by hash bucket.

    A seeded positional split decides membership through train_test_split
    calls, so "this machine has one event more (or fewer) entering the
    candidate set" is realized through random-sampling positions: a one-event
    difference amplifies into a few percent up to a fifth of rows being
    relabeled, then into tree-structure divergence. Hash membership cuts
    that amplification chain: which split an event belongs to depends only
    on what the event is -- other strata, other events, and load order
    cannot affect it.

    The cost is stated plainly: per-split fractions are approximate only
    (no longer sklearn's exact quotas), and the seed no longer decides
    membership (it only sets the row order of train and validation, which
    still feeds subsample).
    """
    modulus = HASH_BUCKET_MODULUS
    train_edge = int(round(cfg["train_fraction"] * modulus))
    validation_edge = int(round((cfg["train_fraction"] + cfg["validation_fraction"]) * modulus))
    if not 0 < train_edge < validation_edge < modulus:
        raise ValueError(
            f"split fractions cannot be mapped onto {modulus} hash buckets")

    nbkg = events["nbkg"].to_numpy(dtype=np.int64)
    keys = events["_event_key"].astype(str).to_numpy()
    buckets = np.array([event_bucket(key, modulus) for key in keys], dtype=np.int64)
    parts: dict[str, list] = {"train": [], "validation": [], "test": []}
    per_stratum: dict[str, dict[str, int]] = {}
    for code in sorted({int(value) for value in nbkg}):
        rows = np.flatnonzero(nbkg == code)
        chosen = {"train": [], "validation": [], "test": []}
        for position in rows:                     # row order: concatenation only, never membership
            if buckets[position] < train_edge:
                chosen["train"].append(position)
            elif buckets[position] < validation_edge:
                chosen["validation"].append(position)
            else:
                chosen["test"].append(position)
        if not chosen["train"] or not chosen["validation"] or not chosen["test"]:
            raise ValueError(
                f"hash split left nbkg={code} without one of the three splits; "
                "the stratum is too small for a hash-based membership rule")
        for name in parts:
            parts[name].extend(chosen[name])
        total = len(rows)
        per_stratum[str(code)] = {
            "n": total,
            **{name: len(chosen[name]) for name in parts},
            **{f"{name}_fraction": round(len(chosen[name]) / total, 6) for name in parts},
        }

    # Same concatenation convention as the positional strategy: signal strata
    # first, background strata by ascending integer code, each ordered by row
    # position in-bucket
    def _ordered(code: int, name: str) -> list:
        rows = [pos for pos in parts[name] if nbkg[pos] == code]
        return sorted(rows)

    signal_code = 0
    codes = sorted(int(value) for value in {int(v) for v in nbkg})
    frames = {name: np.concatenate([np.array(_ordered(code, name), dtype=np.int64)
                                    for code in codes]) if codes else
              np.array([], dtype=np.int64) for name in parts}
    for name in ("train", "validation"):
        frames[name] = pd.Series(frames[name]).sample(
            frac=1, random_state=cfg["random_seed"]).to_numpy()
    realized = {name: round(len(frames[name]) / len(events), 6) for name in frames}
    detail = {
        "strategy": SHA256_GROUP_STRATEGY,
        "hash": "sha256 hexdigest first 16 chars (64 bit) modulo bucket count",
        "bucket_modulus": modulus,
        "train_edge_bucket": train_edge,
        "validation_edge_bucket": validation_edge,
        "membership_depends_only_on": "_event_key (source file sha256 : event index)",
        "seed_role": "row order of train and validation only, never membership",
        "fractions_are_approximate": True,
        "realized_fractions": realized,
        "per_nbkg": per_stratum,
        "concatenation": "nbkg codes ascending (signal first), rows ascending; "
                         "then one positional shuffle on train and validation",
    }
    return frames, detail


def _separate_signal_background_parts(events, cfg):
    """two-stage unstratified signal split + integer-nbkg-stratified background split.

    Row order after concatenation is load-bearing: each split is
    [signal rows in train_test_split return order] followed by [background
    rows in train_test_split return order]. No np.sort/argsort/sorted may be
    applied before the single positional shuffle, because sample() permutes
    positions, not values, and XGBoost subsample then realizes a different
    training set. Validation gets exactly one positional shuffle; test keeps
    the concatenation order untouched.
    """
    seed = cfg["random_seed"]
    stage1_test = cfg["validation_fraction"] + cfg["test_fraction"]
    stage2_test = cfg["test_fraction"] / (
        cfg["validation_fraction"] + cfg["test_fraction"]
    )
    nbkg = events["nbkg"].to_numpy(dtype=np.int64)
    signal_positions = np.flatnonzero(nbkg == 0)
    background_positions = np.flatnonzero(nbkg > 0)
    if signal_positions.size == 0 or background_positions.size == 0:
        raise ValueError("separate_signal_background requires both signal and background rows")
    background_strata = nbkg[background_positions]
    sorted_strata = sorted(set(int(value) for value in background_strata))
    try:
        sig_train, sig_rest = train_test_split(
            signal_positions, test_size=stage1_test, random_state=seed
        )
        sig_val, sig_test = train_test_split(
            sig_rest, test_size=stage2_test, random_state=seed
        )
        bkg_train, bkg_rest = train_test_split(
            background_positions, test_size=stage1_test, random_state=seed,
            stratify=background_strata,
        )
        bkg_val, bkg_test = train_test_split(
            bkg_rest, test_size=stage2_test, random_state=seed,
            stratify=nbkg[bkg_rest],
        )
    except ValueError as exc:
        raise ValueError(
            f"separate_signal_background split failed; no fallback: {exc}"
        ) from exc
    parts = {
        "train": np.concatenate([sig_train, bkg_train]),
        "validation": np.concatenate([sig_val, bkg_val]),
        "test": np.concatenate([sig_test, bkg_test]),
    }
    for name in ("train", "validation"):
        parts[name] = pd.Series(parts[name]).sample(
            frac=1, random_state=seed
        ).to_numpy()
    detail = {
        "strategy": "separate_signal_background",
        "stage1_test_size": stage1_test,
        "stage2_test_size": stage2_test,
        "signal_stratified": False,
        "background_stratified_by": "nbkg (int64)",
        "background_sorted_strata": sorted_strata,
        "nbkg_mapping": {str(value): int((background_strata == value).sum())
                         for value in sorted_strata},
        "concatenation": "signal-then-background, train_test_split return order",
        "positional_shuffle": ["train", "validation"],
    }
    return parts, detail


def prepare_splits(events, features, card, cache_file, output, *, preparation=None):
    """Two-stage split of selected events/groups; exactly one final train shuffle.

    Membership splitting and model-input ordering are separate operations.
    No classifier may shuffle the prepared rows again.
    """
    cfg = split_settings(card)
    fields = cfg["stratify_by"] + ([cfg["group_by"]] if cfg["group_by"] else [])
    for c in fields:
        if c not in events or events[c].isna().any():
            raise ValueError(f"Missing/null split column: {c}")
    if events["_event_key"].duplicated().any():
        raise ValueError("Duplicate physical source rows: repeated input file/content or event ID. Resolve duplicates before splitting.")
    columns = list(dict.fromkeys(["_event_key", "class", "sample"] + fields + features))
    identity = {"version": PROTOCOL_VERSION, "settings": {k: v for k, v in cfg.items()
                if k not in ("cache_dir", "reuse_saved_split")},
                "dataset_hash": frame_hash(events[columns])}
    if preparation:
        identity["preparation"] = preparation
    cache_file, output = Path(cache_file), Path(output)
    strategy_detail = None
    if cfg["reuse_saved_split"] and cache_file.exists():
        saved = json.loads(cache_file.read_text())
        if saved.get("identity") != identity:
            raise ValueError(f"Saved split does not match input/features/order/labels/settings: {cache_file}. Use a new cache_dir for an intentional new protocol; no automatic replacement.")
    else:
        saved = None
    # Derive the expected ordered assignment even on a cache hit.
    if cfg["strategy"] == "stable_hash_v1":
        if cfg["stratify_by"]:
            raise ValueError("stable_hash_v1 requires explicit stratify_by: [] (approximate fractions)")
        key = cfg["group_by"] or "_event_key"
        buckets = events[key].map(event_bucket).to_numpy() / HASH_BUCKET_MODULUS
        lo = cfg["train_fraction"]
        hi = lo + cfg["validation_fraction"]
        parts = dict(train=np.flatnonzero(buckets < lo),
                     validation=np.flatnonzero((buckets >= lo) & (buckets < hi)),
                     test=np.flatnonzero(buckets >= hi))
        for name, ids in parts.items():
            parts[name] = ids[np.argsort(events["_event_key"].to_numpy()[ids])]
        parts["train"] = np.random.RandomState(cfg["random_seed"]).permutation(parts["train"])
        strategy_detail = dict(strategy=cfg["strategy"], key=key, modulus=HASH_BUCKET_MODULUS)
    elif cfg["strategy"] == SHA256_GROUP_STRATEGY:
        parts, strategy_detail = _sha256_group_parts(events, cfg)
    elif cfg["strategy"] == "separate_signal_background":
        parts, strategy_detail = _separate_signal_background_parts(events, cfg)
    else:
        units = events
        if cfg["group_by"]:
            grouped = events.groupby(cfg["group_by"], sort=False)
            if fields[:-1] and (grouped[cfg["stratify_by"]].nunique() > 1).any().any():
                raise ValueError("A group spans multiple strata. Choose group-level strata or stratify_by: []; no silent fallback.")
            units = events.drop_duplicates(cfg["group_by"])
        strata = (units[cfg["stratify_by"]].astype(str).agg(lambda row: json.dumps(row.tolist()), axis=1)
                  if cfg["stratify_by"] else None)
        ids = np.arange(len(units))
        try:
            train, rest = train_test_split(ids, test_size=1-cfg["train_fraction"],
                random_state=cfg["random_seed"], stratify=strata)
            val, test = train_test_split(rest, test_size=cfg["test_fraction"]/(cfg["validation_fraction"]+cfg["test_fraction"]),
                random_state=cfg["random_seed"], stratify=None if strata is None else strata.iloc[rest])
        except ValueError as exc:
            raise ValueError(f"Insufficient events/groups for requested stratification; no fallback: {exc}") from exc
        parts = {}
        for name, selected in zip(("train", "validation", "test"), (train, val, test)):
            if cfg["group_by"]:
                selected = np.flatnonzero(events[cfg["group_by"]].isin(units.iloc[selected][cfg["group_by"]]))
            parts[name] = np.sort(selected)
        parts["train"] = pd.Series(parts["train"]).sample(frac=1, random_state=cfg["random_seed"]).to_numpy()
    if saved is not None:
        expected = {name: ids.tolist() for name, ids in parts.items()}
        cached = saved.get("indices")
        if (not isinstance(cached, dict) or any(not isinstance(v, list) for v in cached.values())
                or sorted(i for ids in cached.values() for i in ids if type(i) is int) != list(range(len(events)))):
            raise ValueError("Saved split indices must cover each event exactly once")
        if (json.dumps(saved.get("indices"), sort_keys=True) != json.dumps(expected, sort_keys=True)
                or saved.get("strategy_detail") != strategy_detail):
            raise ValueError("Saved split membership, order or strategy detail changed")
    if set(parts) != {"train", "validation", "test"}:
        raise ValueError("Invalid saved split names")
    all_indices = np.concatenate(list(parts.values()))
    if not np.array_equal(np.sort(all_indices), np.arange(len(events))):
        raise ValueError("Split indices must cover each event exactly once")
    frames = {k: events.iloc[v].copy() for k, v in parts.items()}
    for k, frame in frames.items():
        if set(frame["class"].unique()) != {0, 1}:
            raise ValueError(f"{k} lacks a class; more independent events/groups are required")
        if set(frame["sample"]) != set(events["sample"]):
            raise ValueError(f"{k} lacks a process; use stratify_by: [class, sample] or provide more events")
    if cfg["group_by"]:
        seen = set()
        for frame in frames.values():
            groups = set(frame[cfg["group_by"]])
            if seen & groups:
                raise ValueError("Event group leaks across splits")
            seen |= groups
    saved = {"identity": identity, "indices": {k: v.tolist() for k, v in parts.items()}}
    if strategy_detail is not None:
        saved["strategy_detail"] = strategy_detail
    if cfg["reuse_saved_split"] and not cache_file.exists():
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("x") as stream:
            json.dump(saved, stream, indent=2)
    (output / "split_assignments.json").write_text(json.dumps(saved, indent=2))
    rows = []
    for name, frame in frames.items():
        table = frame[["_event_key", "source_file", "_source_event", "class", "sample"]].copy()
        table["split"] = name
        table["input_position"] = np.arange(len(frame))
        rows.append(table)
    pd.concat(rows).to_csv(output / "split_assignments.csv", index=False)
    audit = {**identity, "ordered_matrices": {k: frame_hash(v[features + ["class"]]) for k, v in frames.items()},
             "group_fractions_are_approximate": bool(cfg["group_by"]) or cfg["strategy"] == "stable_hash_v1",
             "counts": {k: v.groupby(["sample", "class"]).size().to_dict() for k, v in frames.items()}}
    if strategy_detail is not None:
        audit["strategy_detail"] = strategy_detail
    if strategy_detail is not None and cfg["strategy"] != "stable_hash_v1":
        per_nbkg = {}
        for name, frame in frames.items():
            per_nbkg[name] = {str(int(code)): int(count)
                              for code, count in frame["nbkg"].value_counts().sort_index().items()}
        audit["nbkg_counts"] = per_nbkg
    audit["counts"] = {k: {str(group): n for group, n in v.items()} for k, v in audit["counts"].items()}
    (output / "split_audit.json").write_text(json.dumps(audit, indent=2))
    return frames, audit


def record_environment(output, card, workspace):
    from threadpoolctl import threadpool_info
    packages = {d.metadata["Name"].lower(): d.version for d in distributions() if d.metadata.get("Name")}
    env = {"python": platform.python_version(), "executable": sys.executable,
           "platform": platform.platform(), "machine": platform.machine(), "packages": packages,
           "prefix": sys.prefix, "base_prefix": sys.base_prefix,
           "processor": platform.processor(), "loaded_thread_pools": threadpool_info(),
           "study_requires": {e["name"]: e["requires"] for e in card.get("extensions", []) if "requires" in e},
           "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")},
           "cpu_count_os": os.cpu_count()}
    bdt = card.get("bdt", {}) or {}
    try:
        declared = int(bdt.get("n_jobs"))
    except (TypeError, ValueError):
        declared = None
    cpu = os.cpu_count()
    env["parallelism"] = {
        "declared_n_jobs": bdt.get("n_jobs"),
        "os_cpu_count": cpu,
        "effective_n_jobs_estimate": min(declared, cpu) if declared and cpu else declared,
        "declared_exceeds_cpu": bool(declared and cpu and declared > cpu),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "note": "The estimate uses the smaller of declared jobs and logical CPU count "
                "when both are available. Actual library threads may differ. "
                "Thread invariance requires a separate comparison.",
    }
    expected = card.get("reproducibility", {}).get("expected_environment")
    if expected:
        path = Path(expected)
        raw = (Path(workspace) / path).read_bytes()
        reference = json.loads(raw)
        env["expected_environment"] = {
            "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()
        }
        # This explicit mode requires the same Python and installed dependency set.
        if any(reference.get(k) != env[k] for k in ("python", "packages", "machine", "platform", "thread_environment")):
            raise ValueError("Environment differs from expected_environment; do not claim exact replay")
    output = Path(output)
    (output/"environment.json").write_text(json.dumps(env, indent=2))
    (output/"environment.lock.txt").write_text("\n".join(f"{k}=={v}" for k, v in sorted(packages.items()))+"\n")
    # Hash the actual scripts in the Skill or frozen snapshot.
    local = Path(__file__).parent
    hashes = {f"scripts/{path.name}": file_hash(path)
              for path in sorted(local.glob("*.py"))}
    (output/"code_hashes.json").write_text(json.dumps(hashes, indent=2))
    return env
