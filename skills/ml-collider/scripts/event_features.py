"""Portable event readers and generic scalar features for collider BDT studies.

The readers deliberately avoid truth-parent information. LHCO features use
reconstructed objects. LHE features use final-state partons and are therefore
parton-level only.
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def _delta_phi(phi_a: float, phi_b: float) -> float:
    return float(math.atan2(math.sin(phi_a - phi_b), math.cos(phi_a - phi_b)))


def _p4_from_pt_eta_phi_mass(
    pt: float, eta: float, phi: float, mass: float
) -> np.ndarray:
    px = pt * math.cos(phi)
    py = pt * math.sin(phi)
    pz = pt * math.sinh(eta)
    energy = math.sqrt(max(px * px + py * py + pz * pz + mass * mass, 0.0))
    return np.array([px, py, pz, energy], dtype=float)


def _mass(vectors: Iterable[np.ndarray]) -> float:
    vectors = list(vectors)
    if not vectors:
        return 0.0
    total = np.sum(vectors, axis=0)
    return float(
        math.sqrt(max(total[3] ** 2 - float(np.dot(total[:3], total[:3])), 0.0))
    )


def _pt(vector: np.ndarray) -> float:
    return float(math.hypot(vector[0], vector[1]))


def _phi(vector: np.ndarray) -> float:
    return float(math.atan2(vector[1], vector[0]))


def _eta(vector: np.ndarray) -> float:
    momentum = float(np.linalg.norm(vector[:3]))
    if momentum <= abs(float(vector[2])):
        return float(math.copysign(10.0, vector[2] if vector[2] else 1.0))
    return float(0.5 * math.log((momentum + vector[2]) / (momentum - vector[2])))


def _delta_r(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    return float(
        math.hypot(
            _eta(vector_a) - _eta(vector_b),
            _delta_phi(_phi(vector_a), _phi(vector_b)),
        )
    )


def iter_lhco_events(path: str | Path):
    """Yield one list of LHCO reconstructed objects per event."""
    current: list[dict] = []
    with _open_text(Path(path)) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 2:
                continue
            try:
                object_id = int(float(fields[0]))
                object_type = int(float(fields[1]))
            except ValueError:
                continue
            if object_id == 0:
                if current:
                    yield current
                current = []
                continue
            if len(fields) < 6:
                continue
            try:
                current.append(
                    {
                        "type": object_type,
                        "eta": float(fields[2]),
                        "phi": float(fields[3]),
                        "pt": float(fields[4]),
                        "mass": float(fields[5]),
                        "btag": float(fields[7]) if len(fields) > 7 else 0.0,
                    }
                )
            except ValueError:
                continue
    if current:
        yield current


def lhco_event_features(
    objects: list[dict], w_mass_window: tuple[float, float] = (65.0, 95.0)
) -> dict:
    """Build fixed-length reconstructed-event features from one LHCO event."""
    groups = {kind: [] for kind in range(7)}
    for obj in objects:
        if obj["type"] in groups:
            groups[obj["type"]].append(obj)
    jets = sorted(groups[4], key=lambda obj: obj["pt"], reverse=True)
    leptons = sorted(groups[1] + groups[2], key=lambda obj: obj["pt"], reverse=True)
    met_objects = sorted(groups[6], key=lambda obj: obj["pt"], reverse=True)
    met = (
        met_objects[0]
        if met_objects
        else {"pt": 0.0, "phi": 0.0, "eta": 0.0, "mass": 0.0}
    )
    jet_vectors = [
        _p4_from_pt_eta_phi_mass(j["pt"], j["eta"], j["phi"], j["mass"])
        for j in jets
    ]
    lepton_vectors = [
        _p4_from_pt_eta_phi_mass(l["pt"], l["eta"], l["phi"], l["mass"])
        for l in leptons
    ]

    features = {
        "n_photon": len(groups[0]),
        "n_electron": len(groups[1]),
        "n_muon": len(groups[2]),
        "n_tau": len(groups[3]),
        "n_jet": len(jets),
        "n_bjet": sum(abs(jet["btag"]) >= 1 for jet in jets),
        "met": met["pt"],
        "met_phi_sin": math.sin(met["phi"]),
        "met_phi_cos": math.cos(met["phi"]),
        "ht_jets": sum(jet["pt"] for jet in jets),
        "ht_leptons": sum(lepton["pt"] for lepton in leptons),
        "st": sum(jet["pt"] for jet in jets)
        + sum(lepton["pt"] for lepton in leptons)
        + met["pt"],
        "m_visible": _mass(jet_vectors + lepton_vectors),
        "sum_jet_mass": sum(jet["mass"] for jet in jets),
        "_w_candidates": sum(
            w_mass_window[0] < jet["mass"] < w_mass_window[1] for jet in jets
        ),
    }
    for index in range(4):
        obj = jets[index] if index < len(jets) else None
        features.update(
            {
                f"jet{index + 1}_pt": obj["pt"] if obj else 0.0,
                f"jet{index + 1}_eta": obj["eta"] if obj else 0.0,
                f"jet{index + 1}_mass": obj["mass"] if obj else 0.0,
            }
        )
    for index in range(2):
        obj = leptons[index] if index < len(leptons) else None
        features.update(
            {
                f"lep{index + 1}_pt": obj["pt"] if obj else 0.0,
                f"lep{index + 1}_eta": obj["eta"] if obj else 0.0,
            }
        )
    features.update(
        {
            "m_jj_lead": _mass(jet_vectors[:2]),
            "dr_jj_lead": (
                _delta_r(jet_vectors[0], jet_vectors[1])
                if len(jet_vectors) >= 2
                else 0.0
            ),
            "m_ll_lead": _mass(lepton_vectors[:2]),
            "dr_ll_lead": (
                _delta_r(lepton_vectors[0], lepton_vectors[1])
                if len(lepton_vectors) >= 2
                else 0.0
            ),
            "dphi_met_jet1": (
                abs(_delta_phi(met["phi"], jets[0]["phi"])) if jets else 0.0
            ),
        }
    )
    return features


def load_generic_lhco(
    path: str | Path,
    max_events: int | None = None,
    w_mass_window: tuple[float, float] = (65.0, 95.0),
) -> pd.DataFrame:
    rows = []
    for event_index, objects in enumerate(iter_lhco_events(path)):
        if max_events is not None and len(rows) >= max_events:
            break
        row = lhco_event_features(objects, w_mass_window)
        row["_source_event"] = event_index
        rows.append(row)
    if not rows:
        raise ValueError(f"No standard LHCO events parsed from {path}")
    return pd.DataFrame(rows)


def iter_lhe_events(path: str | Path):
    """Yield raw lines from each LHE <event> block."""
    inside = False
    lines: list[str] = []
    with _open_text(Path(path)) as handle:
        for raw in handle:
            text = raw.strip()
            if text == "<event>":
                inside = True
                lines = []
            elif text == "</event>" and inside:
                yield lines
                inside = False
            elif inside and text:
                lines.append(text)


def _lhe_particle(line: str) -> dict | None:
    fields = line.split()
    if len(fields) < 11:
        return None
    try:
        return {
            "pid": int(fields[0]),
            "status": int(fields[1]),
            "vector": np.array(
                [
                    float(fields[6]),
                    float(fields[7]),
                    float(fields[8]),
                    float(fields[9]),
                ],
                dtype=float,
            ),
        }
    except ValueError:
        return None


def lhe_event_features(event_lines: list[str]) -> dict | None:
    """Build generic final-state parton-level features for one LHE event."""
    if not event_lines:
        return None
    try:
        event_weight = float(event_lines[0].split()[2])
    except (IndexError, ValueError):
        event_weight = float("nan")
    particles = [_lhe_particle(line) for line in event_lines[1:]]
    final = [p for p in particles if p is not None and p["status"] == 1]
    if not final:
        return None

    jets = sorted(
        [p["vector"] for p in final if abs(p["pid"]) in {1, 2, 3, 4, 5, 21}],
        key=_pt,
        reverse=True,
    )
    leptons = sorted(
        [p["vector"] for p in final if abs(p["pid"]) in {11, 13, 15}],
        key=_pt,
        reverse=True,
    )
    photons = [p["vector"] for p in final if p["pid"] == 22]
    invisible = [
        p["vector"] for p in final if abs(p["pid"]) in {12, 14, 16}
    ]
    visible = [
        p["vector"] for p in final if abs(p["pid"]) not in {12, 14, 16}
    ]
    met_px = sum(v[0] for v in invisible)
    met_py = sum(v[1] for v in invisible)
    met = float(math.hypot(met_px, met_py))
    met_phi = float(math.atan2(met_py, met_px)) if met else 0.0

    features = {
        "n_final": len(final),
        "n_photon": len(photons),
        "n_electron": sum(abs(p["pid"]) == 11 for p in final),
        "n_muon": sum(abs(p["pid"]) == 13 for p in final),
        "n_tau": sum(abs(p["pid"]) == 15 for p in final),
        "n_jet": len(jets),
        "n_bparton": sum(abs(p["pid"]) == 5 for p in final),
        "n_invisible": len(invisible),
        "met": met,
        "met_phi_sin": math.sin(met_phi),
        "met_phi_cos": math.cos(met_phi),
        "ht_jets": sum(_pt(v) for v in jets),
        "ht_leptons": sum(_pt(v) for v in leptons),
        "st": sum(_pt(v) for v in visible) + met,
        "m_visible": _mass(visible),
        "m_jj_lead": _mass(jets[:2]),
        "dr_jj_lead": _delta_r(jets[0], jets[1]) if len(jets) >= 2 else 0.0,
        "m_ll_lead": _mass(leptons[:2]),
        "dr_ll_lead": (
            _delta_r(leptons[0], leptons[1]) if len(leptons) >= 2 else 0.0
        ),
        "dphi_met_jet1": (
            abs(_delta_phi(met_phi, _phi(jets[0]))) if jets else 0.0
        ),
        "_event_weight": event_weight,
        "_w_candidates": 0,
    }
    for index in range(4):
        vector = jets[index] if index < len(jets) else None
        features.update(
            {
                f"jet{index + 1}_pt": _pt(vector) if vector is not None else 0.0,
                f"jet{index + 1}_eta": (
                    _eta(vector) if vector is not None else 0.0
                ),
                f"jet{index + 1}_mass": (
                    _mass([vector]) if vector is not None else 0.0
                ),
            }
        )
    for index in range(2):
        vector = leptons[index] if index < len(leptons) else None
        features.update(
            {
                f"lep{index + 1}_pt": _pt(vector) if vector is not None else 0.0,
                f"lep{index + 1}_eta": (
                    _eta(vector) if vector is not None else 0.0
                ),
            }
        )
    return features


def load_lhe(path: str | Path, max_events: int | None = None) -> pd.DataFrame:
    rows = []
    skipped = 0
    for event_index, event_lines in enumerate(iter_lhe_events(path)):
        if max_events is not None and len(rows) >= max_events:
            break
        row = lhe_event_features(event_lines)
        if row is None:
            skipped += 1
            continue
        row["_source_event"] = event_index
        rows.append(row)
    if not rows:
        raise ValueError(f"No usable LHE events parsed from {path}")
    frame = pd.DataFrame(rows)
    frame.attrs["skipped_events"] = skipped
    return frame


def load_delphes_root(
    path: str | Path,
    max_events: int | None = None,
    w_mass_window: tuple[float, float] = (65.0, 95.0),
) -> pd.DataFrame:
    """Read reconstructed objects from a standard Delphes ROOT tree.

    Event weights and cross sections are deliberately not returned as BDT
    features. Normalization is audited separately from MG5 banners/cards.
    """
    try:
        import awkward as ak
        import uproot
    except ImportError as exc:
        raise ImportError(
            "Delphes ROOT input requires uproot and awkward from requirements-optional.txt"
        ) from exc

    tree = uproot.open(path)["Delphes"]
    keys = set(tree.keys())

    def has(branch: str) -> bool:
        return branch in keys or any(key.endswith("/" + branch) for key in keys)

    jet_collection = next(
        (
            name
            for name in ("VLCjetR05_inclusive", "Jet", "FatJet")
            if has(f"{name}.PT")
        ),
        None,
    )
    if jet_collection is None:
        raise ValueError(f"No supported reconstructed jet collection found in {path}")

    stop = max_events

    def jagged(branch: str, default_length: int | None = None):
        if has(branch):
            return ak.to_list(tree[branch].array(entry_stop=stop))
        if default_length is None:
            default_length = min(tree.num_entries, stop or tree.num_entries)
        return [[] for _ in range(default_length)]

    jet_pt = jagged(f"{jet_collection}.PT")
    n_events = len(jet_pt)
    jet_eta = jagged(f"{jet_collection}.Eta", n_events)
    jet_phi = jagged(f"{jet_collection}.Phi", n_events)
    jet_mass = jagged(f"{jet_collection}.Mass", n_events)
    jet_btag = jagged(f"{jet_collection}.BTag", n_events)
    electron_pt = jagged("Electron.PT", n_events)
    electron_eta = jagged("Electron.Eta", n_events)
    electron_phi = jagged("Electron.Phi", n_events)
    muon_pt = jagged("Muon.PT", n_events)
    muon_eta = jagged("Muon.Eta", n_events)
    muon_phi = jagged("Muon.Phi", n_events)
    photon_pt = jagged("Photon.PT", n_events)
    photon_eta = jagged("Photon.Eta", n_events)
    photon_phi = jagged("Photon.Phi", n_events)
    met_values = jagged("MissingET.MET", n_events)
    met_phis = jagged("MissingET.Phi", n_events)

    rows = []
    for event_index in range(n_events):
        objects = []
        for pt, eta, phi, mass, btag in zip(
            jet_pt[event_index],
            jet_eta[event_index],
            jet_phi[event_index],
            jet_mass[event_index],
            jet_btag[event_index] or [0.0] * len(jet_pt[event_index]),
        ):
            objects.append(
                {
                    "type": 4,
                    "pt": float(pt),
                    "eta": float(eta),
                    "phi": float(phi),
                    "mass": float(mass),
                    "btag": float(btag),
                }
            )
        for obj_type, pts, etas, phis, mass in (
            (1, electron_pt, electron_eta, electron_phi, 0.000511),
            (2, muon_pt, muon_eta, muon_phi, 0.10566),
            (0, photon_pt, photon_eta, photon_phi, 0.0),
        ):
            for pt, eta, phi in zip(
                pts[event_index], etas[event_index], phis[event_index]
            ):
                objects.append(
                    {
                        "type": obj_type,
                        "pt": float(pt),
                        "eta": float(eta),
                        "phi": float(phi),
                        "mass": mass,
                        "btag": 0.0,
                    }
                )
        if met_values[event_index]:
            objects.append(
                {
                    "type": 6,
                    "pt": float(met_values[event_index][0]),
                    "eta": 0.0,
                    "phi": float(met_phis[event_index][0]),
                    "mass": 0.0,
                    "btag": 0.0,
                }
            )
        row = lhco_event_features(objects, w_mass_window)
        row["_source_event"] = event_index
        rows.append(row)
    if not rows:
        raise ValueError(f"No Delphes events read from {path}")
    frame = pd.DataFrame(rows)
    frame.attrs["jet_collection"] = jet_collection
    return frame


def load_event_file(
    path: str | Path,
    file_format: str,
    max_events: int | None = None,
    w_mass_window: tuple[float, float] = (65.0, 95.0),
) -> pd.DataFrame:
    """Load one supported event file into a scalar event table."""
    path = Path(path)
    fmt = file_format.lower()
    if fmt == "lhco":
        return load_generic_lhco(path, max_events, w_mass_window)
    if fmt == "lhe":
        return load_lhe(path, max_events)
    if fmt in {"delphes_root", "root"}:
        return load_delphes_root(path, max_events, w_mass_window)
    if fmt == "csv":
        frame = pd.read_csv(path, nrows=max_events)
    elif fmt == "parquet":
        frame = pd.read_parquet(path)
        if max_events is not None:
            frame = frame.head(max_events)
    else:
        raise ValueError(
            f"Unsupported format {file_format!r}; use lhco, lhe, delphes_root, "
            "csv, or parquet"
        )
    if frame.empty:
        raise ValueError(f"No rows read from {path}")
    if "_source_event" not in frame:
        frame["_source_event"] = np.arange(len(frame), dtype=int)
    return frame


# ---------------------------------------------------------------------------
