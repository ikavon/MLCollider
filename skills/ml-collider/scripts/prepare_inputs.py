#!/usr/bin/env python3
"""Inventory MG5 or standalone collider inputs without guessing physics roles."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

from _paths import workspace_root, TEMPLATE_CARD
from reproducibility import file_hash

EVENT_SUFFIXES = (
    ".lhco",
    ".lhco.gz",
    ".lhe",
    ".lhe.gz",
    ".root",
    ".csv",
    ".parquet",
)


def read_banner(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")

    def first(pattern: str):
        match = re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
        return match.group(1).strip() if match else None

    xsec = first(r"Integrated weight\s*\(pb\)\s*:\s*([0-9.eE+-]+)")
    events = first(r"Number of Events\s*:\s*([0-9]+)")
    ebeam1 = first(r"^\s*([0-9.eE+-]+)\s*=\s*ebeam1\b")
    ebeam2 = first(r"^\s*([0-9.eE+-]+)\s*=\s*ebeam2\b")
    event_norm = first(r"^\s*(\w+)\s*=\s*event_norm\b")
    commands = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith(("generate ", "add process ", "decay "))
    ]
    return {
        "banner": str(path.resolve()),
        "integrated_weight_pb": float(xsec) if xsec else None,
        "number_of_events": int(events) if events else None,
        "ebeam1_GeV": float(ebeam1) if ebeam1 else None,
        "ebeam2_GeV": float(ebeam2) if ebeam2 else None,
        "event_norm": event_norm,
        "process_and_decay_commands": " | ".join(commands),
    }


def root_cross_check(path: Path) -> dict:
    try:
        import awkward as ak
        import numpy as np
        import uproot

        tree = uproot.open(path)["Delphes"]
        result = {"root_entries": int(tree.num_entries)}
        for branch, key in (
            ("Event.CrossSection", "root_EventCrossSection_diagnostic"),
            ("Event.Weight", "root_EventWeight_diagnostic"),
        ):
            if branch in tree:
                values = ak.to_numpy(ak.flatten(tree[branch].array(entry_stop=50)))
                result[key] = float(np.median(values)) if len(values) else None
        return result
    except Exception as exc:
        return {"root_check_error": f"{type(exc).__name__}: {exc}"}


def guessed_role(path: Path) -> str:
    lower = str(path).lower()
    if any(token in lower for token in ("background", "bkg", "-bac", "_bac")):
        return "background?"
    if any(token in lower for token in ("signal", "-sig", "_sig", "scan-")):
        return "signal?"
    return "unknown"


def scan_point(path: Path):
    match = re.search(r"(?:run_)?m[_-]?([0-9]+)\s*gev", str(path), re.I)
    return int(match.group(1)) if match else "shared"


def scan_point_from_run(run_name: str, number_of_events):
    """Interpret a ``<value>_<nevents>`` run name as a scan point.

    Only accepted when the trailing number equals the banner event count,
    which distinguishes a mass scan run such as ``1000_100000`` from a
    plain event-count run name such as ``300000``.
    """
    match = re.fullmatch(r"([0-9]+)_([0-9]+)", run_name)
    if (
        match
        and number_of_events is not None
        and int(match.group(2)) == int(number_of_events)
    ):
        return int(match.group(1))
    return "shared"


EVENT_FILE_PATTERNS = ("*.root", "*.lhco", "*.lhco.gz", "*.lhe", "*.lhe.gz")


def _event_file_format(path: Path) -> str:
    lower = path.name.lower()
    if lower.endswith((".lhco", ".lhco.gz")):
        return "lhco"
    if lower.endswith((".lhe", ".lhe.gz")):
        return "lhe"
    if lower.endswith(".root"):
        return "delphes_root"
    return path.suffix.lower().lstrip(".")


def count_events_actual(path: Path, fmt: str) -> int | None:
    """Count events using the same reader semantics as the analysis loader.

    For LHCO this is event_features.iter_lhco_events, so the intake count and
    the N_generated denominator of the run cannot silently diverge.
    """
    if fmt != "lhco":
        return None
    from event_features import iter_lhco_events

    return sum(1 for _ in iter_lhco_events(path))


def find_event_file(run_dir: Path) -> Path | None:
    """Locate the final event file for a run directory.

    MG5 layouts vary: the file usually sits inside the run directory, but
    some productions leave the final LHCO next to the run directory (in the
    ``Events/`` folder) under the run name.
    """
    for pattern in EVENT_FILE_PATTERNS:
        hits = sorted(run_dir.glob(pattern))
        if hits:
            return hits[0]
    for pattern in EVENT_FILE_PATTERNS:
        for hit in sorted(run_dir.parent.glob(pattern)):
            if hit.name.split(".")[0] == run_dir.name:
                return hit
    return None


def discover_mg5(root: Path) -> list[dict]:
    rows = []
    for banner in sorted(root.rglob("*_banner.txt")):
        run_dir = banner.parent
        event_file = find_event_file(run_dir)
        if event_file is None:
            # Orphan banner (e.g. an aborted run without final events):
            # report nothing rather than inventing a sample.
            continue
        meta = read_banner(banner)
        point = scan_point(event_file)
        if point == "shared":
            point = scan_point_from_run(run_dir.name, meta["number_of_events"])
        is_decayed = re.search(r"_decayed_\d+$", run_dir.name, re.I) is not None
        prod_meta: dict = {}
        if is_decayed:
            base_run = re.sub(r"_decayed_\d+$", "", run_dir.name, flags=re.I)
            production_dir = run_dir.parent / base_run
            production_banners = sorted(production_dir.glob("*_banner.txt"))
            prod_meta = read_banner(production_banners[0]) if production_banners else {}
        fmt = _event_file_format(event_file)
        row = {
            "suggested_role_NOT_CONFIRMED": guessed_role(event_file),
            "scan_point": point,
            "run_name": run_dir.name,
            "sample_directory": str(run_dir.parent.parent.resolve()),
            "event_file": str(event_file.resolve()),
            "format": fmt,
            "final_state_xsec_fb": (
                meta["integrated_weight_pb"] * 1000
                if meta["integrated_weight_pb"] is not None
                else None
            ),
            "final_state_xsec_source": meta["banner"],
            "production_xsec_fb": (
                prod_meta.get("integrated_weight_pb") * 1000
                if prod_meta.get("integrated_weight_pb") is not None
                else None
            ),
            "production_xsec_source": prod_meta.get("banner"),
            "effective_decay_factor": (
                meta["integrated_weight_pb"] / prod_meta["integrated_weight_pb"]
                if meta["integrated_weight_pb"] is not None
                and prod_meta.get("integrated_weight_pb")
                else None
            ),
            "event_norm": meta["event_norm"],
            "number_of_events_banner": meta["number_of_events"],
            "sqrt_s_GeV": (
                meta["ebeam1_GeV"] + meta["ebeam2_GeV"]
                if meta["ebeam1_GeV"] is not None
                and meta["ebeam2_GeV"] is not None
                else None
            ),
            "process_and_decay_commands": meta["process_and_decay_commands"],
        }
        if fmt == "delphes_root":
            row.update(root_cross_check(event_file))
        row["event_file_sha256"] = file_hash(event_file)
        actual = count_events_actual(event_file, fmt)
        row["number_of_events_actual"] = actual
        row["actual_matches_banner"] = (
            actual == meta["number_of_events"] if actual is not None else None
        )
        rows.append(row)
    return rows


def discover_standalone(root: Path) -> list[dict]:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        lower = path.name.lower()
        if not any(lower.endswith(suffix) for suffix in EVENT_SUFFIXES):
            continue
        if lower.endswith((".lhco", ".lhco.gz")):
            fmt = "lhco"
        elif lower.endswith((".lhe", ".lhe.gz")):
            fmt = "lhe"
        elif lower.endswith(".root"):
            fmt = "delphes_root"
        else:
            fmt = path.suffix.lower().lstrip(".")
        rows.append(
            {
                "suggested_role_NOT_CONFIRMED": guessed_role(path),
                "scan_point": scan_point(path),
                "event_file": str(path.resolve()),
                "event_file_sha256": file_hash(path),
                "format": fmt,
                "cross_section_fb": None,
                "cross_section_stage": None,
                "cross_section_source": None,
                "branching_factor": None,
                "normalization_status": "MISSING_USER_INPUT",
            }
        )
    return rows


def make_draft_card(name: str, mode: str, root: Path, rows: list[dict]) -> dict:
    formats = {row["format"] for row in rows}
    level = formats.pop() if len(formats) == 1 else "mixed"
    numeric_points = sorted(
        {
            int(row["scan_point"])
            for row in rows
            if isinstance(row["scan_point"], int)
            or str(row["scan_point"]).isdigit()
        }
    )
    points = numeric_points or [1]
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        group = row.get("sample_directory") or row["event_file"]
        grouped.setdefault(group, []).append(row)
    samples = []
    for index, (group, group_rows) in enumerate(grouped.items(), start=1):
        sample_name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(group).name) or f"sample_{index}"
        suggested = group_rows[0]["suggested_role_NOT_CONFIRMED"]
        keys = [str(row["scan_point"]) for row in group_rows]
        if len(set(keys)) != len(keys) or ("shared" in keys and len(keys) > 1) or len({r["format"] for r in group_rows}) > 1:
            raise ValueError(f"Ambiguous inventory for {group}: separate samples before review")
        keyed = {
            str(row["scan_point"]): row["event_file"]
            for row in group_rows
            if str(row["scan_point"]) != "shared"
        }
        files = keyed if keyed else group_rows[0]["event_file"]
        if mode == "mg5":
            xsecs = {
                str(row["scan_point"]): row["final_state_xsec_fb"]
                for row in group_rows
                if str(row["scan_point"]) != "shared"
            }
            sources = {
                str(row["scan_point"]): row["final_state_xsec_source"]
                for row in group_rows
                if str(row["scan_point"]) != "shared"
            }
            cross_section = xsecs if xsecs else group_rows[0]["final_state_xsec_fb"]
            source = sources if sources else group_rows[0]["final_state_xsec_source"]
            stage = "after_decay"
            branching = 1.0
            branching_source = "included in selected final-state MG5 banner"
        else:
            cross_section = None
            source = None
            stage = None
            branching = None
            branching_source = None
        samples.append(
            {
                "name": sample_name,
                "role": f"UNCONFIRMED ({suggested})",
                "format": group_rows[0]["format"],
                "files": files,
                "cross_section_fb": cross_section,
                "cross_section_stage": stage,
                "cross_section_source": source,
                "branching_factor": branching,
                "branching_factor_source": branching_source,
                "normalization_factor": 1.0,
            }
        )
    card = yaml.safe_load(TEMPLATE_CARD.read_text(encoding="utf-8"))
    card["analysis"].update(name=name, level=level)
    card["intake"].update(mode=mode, source_root=str(root))
    card["scan"].update(parameter="scan_parameter", points=points, x_label="FILL WITH USER")
    card["samples"] = samples
    if rows and all(row.get("event_file_sha256") for row in rows):
        card["intake"]["inventory"] = [
            dict(sha256=row["event_file_sha256"], format=row["format"])
            for row in rows]
    return card


def _no_files_diagnostic(root: Path, mode: str) -> list[str]:
    """Explain exactly what was scanned when discovery finds nothing."""
    banners = sorted(root.rglob("*_banner.txt"))
    event_files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name.lower().endswith(EVENT_SUFFIXES)
    )
    lines = [
        f"No usable event files found under: {root}",
        f"mode={mode}; run banners found: {len(banners)}; "
        f"event files found: {len(event_files)}",
    ]
    lines += [f"  banner: {p}" for p in banners[:5]]
    lines += [f"  event file: {p}" for p in event_files[:10]]
    if mode == "mg5":
        if not banners:
            lines.append(
                "mg5 mode discovers runs via *_banner.txt. Point --input at the "
                "directory that CONTAINS the MG5 process directories (the one "
                "whose subfolders hold Cards/ and Events/), not at a single "
                "Events/ run directory. For loose LHE/LHCO/ROOT files use "
                "--mode standalone."
            )
        else:
            lines.append(
                "Banners were found but no run has a matching final event file "
                "(.root/.lhco/.lhco.gz/.lhe/.lhe.gz) inside its run directory "
                "or next to it. Check where the event files were placed."
            )
    else:
        lines.append(
            "standalone mode accepts files ending in: " + ", ".join(EVENT_SUFFIXES)
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a reviewable input inventory before any BDT run"
    )
    parser.add_argument("--mode", required=True, choices=("mg5", "standalone"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", type=Path, default=workspace_root())
    args = parser.parse_args()
    root = args.input.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Input directory not found: {root}")
    rows = discover_mg5(root) if args.mode == "mg5" else discover_standalone(root)
    if not rows:
        parser.error("\n".join(_no_files_diagnostic(root, args.mode)))
    output = args.output_dir.expanduser().resolve() / args.name / "output" / "intake"
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "input_inventory.csv", index=False)
    if args.mode == "mg5":
        import crossx

        page_rows = []
        for page in sorted(root.rglob("crossx.html")):
            parsed = crossx.parse_crossx_page(page)
            for row in parsed["rows"]:
                record = dict(row)
                record["page_relative"] = str(
                    page.relative_to(root)).replace("\\", "/") if str(page).lower().startswith(str(root).lower()) else str(page)
                page_rows.append(record)
        if page_rows:
            pd.DataFrame(page_rows).to_csv(
                output / "crossx_pages_audit.csv", index=False)
            print(f"crossx page rows captured: {len(page_rows)} "
                  f"-> {output / 'crossx_pages_audit.csv'}")
    draft = make_draft_card(args.name, args.mode, root, rows)
    (output / "analysis_card_DRAFT.yaml").write_text(
        yaml.safe_dump(draft, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    review = {
        "study_name": args.name,
        "mode": args.mode,
        "source_root": str(root),
        "STOP_BEFORE_BDT": True,
        "instructions": [
            "Replace every suggested role with a user-confirmed signal/background role.",
            "Choose exactly one normalization convention: final-state xsec with BR=1, or production xsec times explicit BR.",
            "Fill the analysis card and set confirmations only after showing this inventory to the user.",
        ],
        "confirmations": {
            "file_roles_confirmed": False,
            "normalization_confirmed": False,
            "formulas_confirmed": False,
            "training_settings_confirmed": False,
        },
        "inventory_csv": str((output / "input_inventory.csv").resolve()),
        "analysis_card_draft": str((output / "analysis_card_DRAFT.yaml").resolve()),
    }
    (output / "REVIEW_REQUIRED.yaml").write_text(
        yaml.safe_dump(review, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(frame.to_string(index=False))
    print(f"\nREVIEW REQUIRED: {output / 'REVIEW_REQUIRED.yaml'}")
    print("No BDT was run. Confirm roles and normalization with the user first.")


if __name__ == "__main__":
    main()
