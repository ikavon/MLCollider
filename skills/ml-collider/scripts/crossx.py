"""Parser for MG5 crossx.html result pages (shared, provenance-preserving).

The page is the authoritative record of what the generator displayed. This
parser retains the displayed precision verbatim, the exact source line range
of every row, the process/model header text and the page SHA256, so downstream
audits can distinguish "displayed page value" from "banner full precision".
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def _page_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def page_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_crossx_page(path: str | Path) -> dict:
    """Return header info and one row dict per run in the results table."""
    path = Path(path)
    text = _page_text(path)
    lines = text.splitlines()

    header = re.search(
        r"<H2\s+align=center>\s*Results in the\s*(.*?)\s*for\s*(.*?)\s*</H2>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    model_text = _clean(header.group(1)) if header else None
    process_text = _clean(header.group(2)) if header else None

    rows = []
    row_pattern = re.compile(r"<tr>(.*?)</tr>", flags=re.DOTALL | re.IGNORECASE)
    for match in row_pattern.finditer(text):
        block = match.group(1)
        if "rowspan=1>" not in block:
            continue
        run_match = re.search(r"<td rowspan=1>\s*([^<]+?)\s*</td>", block)
        if not run_match:
            continue
        run = run_match.group(1).strip()
        if not re.fullmatch(r"[A-Za-z0-9_~.-]+", run):
            continue
        xsec_match = re.search(
            r"results\.html\">\s*([0-9][0-9.eE+-]*)\s*<font face=symbol>"
            r"&(?:#177;|amp;#177;|amp;&amp;#177;)</font>\s*([0-9][0-9.eE+-]*)",
            block,
        )
        events_match = re.search(
            r"<td rowspan=1><center>\s*(\d+)\s*<center>", block
        )
        collider_match = re.search(
            r"<td rowspan=1><center>\s*(.*?)\s*GeV\s*</center>", block, re.DOTALL
        )
        banner_match = re.search(r"href=\"\./(Events/[^\"]+?_banner\.txt)\"", block)
        lhe_match = re.search(r"href='\./(Events/[^']+?unweighted_events\.lhe\.gz)'", block)
        start_line = text[: match.start()].count("\n") + 1
        end_line = text[: match.end()].count("\n") + 1
        ebeam = None
        if collider_match:
            beam = re.search(
                r"([0-9][0-9.eE+-]*)\s*x\s*([0-9][0-9.eE+-]*)",
                _clean(collider_match.group(1)),
            )
            if beam:
                ebeam = (float(beam.group(1)), float(beam.group(2)))
        rows.append(
            {
                "run": run,
                "model_text": model_text,
                "process_text": process_text,
                "cross_section_displayed_pb": (
                    xsec_match.group(1) if xsec_match else None
                ),
                "stat_uncertainty_displayed": (
                    xsec_match.group(2) if xsec_match else None
                ),
                "events_displayed": int(events_match.group(1)) if events_match else None,
                "ebeam1_GeV": ebeam[0] if ebeam else None,
                "ebeam2_GeV": ebeam[1] if ebeam else None,
                "banner_href": banner_match.group(1) if banner_match else None,
                "lhe_href": lhe_match.group(1) if lhe_match else None,
                "page": str(path.resolve()),
                "page_sha256": None,  # filled once per page below
                "source_line_start": start_line,
                "source_line_end": end_line,
            }
        )
    digest = page_sha256(path)
    for row in rows:
        row["page_sha256"] = digest
    return {
        "page": str(path.resolve()),
        "page_sha256": digest,
        "model_text": model_text,
        "process_text": process_text,
        "rows": rows,
    }


def displayed_rounding_interval(displayed: str) -> tuple[float, float]:
    """Rounding interval covered by a displayed decimal value.

    The generator rounds the underlying full-precision value to the last
    displayed significant digit, so that value must lie within
    [displayed - 0.5*last_digit_place, displayed + 0.5*last_digit_place].
    Works for fixed notation (12.34) and scientific notation (1.23e-04).
    """
    text = displayed.strip()
    match = re.fullmatch(
        r"([0-9]+)(?:\.([0-9]+))?[eE]([+-]?[0-9]+)", text
    )
    if match:
        fraction = match.group(2) or ""
        last_digit_place = int(match.group(3)) - len(fraction)
    else:
        match = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?", text)
        if not match:
            raise ValueError(f"Not a displayed decimal value: {displayed!r}")
        last_digit_place = -len(match.group(2) or "")
    value = float(text)
    half = 0.5 * 10.0 ** last_digit_place
    return value - half, value + half


def _clean(text: str) -> str:
    # Strip only real HTML tags (never the '>' used inside process strings).
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)
    text = text.replace("&#177;", "+/-").replace("&amp;", "&")
    return re.sub(r"\s+", " ", text).strip()
