#!/usr/bin/env python3
"""Generate a reproducible DroneTrace forensic PDF for NIST/VTO DF063.

This report generator:
- reads deterministic DF063 feature outputs,
- re-hashes key artifacts,
- runs the existing DroneTrace agent in NIST mode,
- parses and records citation verification,
- generates flight visualizations,
- writes a PDF plus machine-readable sidecars.

It does NOT alter the original evidence archive.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportlab import Version as REPORTLAB_VERSION
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
CASE_ID = "DF063_android_20180619_153456"
CASE_LABEL = "NIST/VTO DF063"

ARCHIVE = ROOT / "nist/DF063/original/Media01.zip"
FEATURES_CSV = ROOT / "nist/DF063/derived/DF063_2018-06-19_153456_features.csv"
NORMALIZED_CSV = ROOT / "nist/DF063/derived/DF063_2018-06-19_153456_normalized.csv"
AGENT = ROOT / "dronetrace_agent.py"
DJIPARSETXT_DIR = ROOT / "nist/DF063/working/djiparsetxt"

OUTPUT_DIR = ROOT / "nist/DF063/reports" / CASE_ID
PDF_PATH = OUTPUT_DIR / "DroneTrace_DF063_Report.pdf"
AGENT_TEXT_PATH = OUTPUT_DIR / "agent_report.txt"
CITATION_JSON_PATH = OUTPUT_DIR / "citation_verification.json"
MANIFEST_PATH = OUTPUT_DIR / "evidence_manifest.json"
FLIGHT_PATH_PNG = OUTPUT_DIR / "flight_path.png"
ALTITUDE_PNG = OUTPUT_DIR / "altitude_timeline.png"
SPEED_PNG = OUTPUT_DIR / "speed_timeline.png"

# Official values published for DF063 Media01.zip in the NIST/VTO README.
OFFICIAL_MEDIA01_MD5 = "4f09a79ebab92e019da81f5ed5410325"
OFFICIAL_MEDIA01_SHA1 = "380d0b08eca2f8cf4070ecd373e1c32a1c12d07b"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def hash_file(path: Path, algorithm: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def bool_word(value) -> str:
    if value is True or str(value).lower() == "true":
        return "PASS"
    if value is False or str(value).lower() == "false":
        return "FAIL"
    return str(value)


def resolve_project_path(value) -> Path | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p


def package_version(name: str) -> str:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return "not installed"


def djiparsetxt_commit() -> str:
    if not DJIPARSETXT_DIR.exists():
        return "unavailable"
    try:
        result = subprocess.run(
            ["git", "-C", str(DJIPARSETXT_DIR), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unavailable"


def clean_agent_line(line: str) -> str:
    # Keep citation markers intact, remove only Markdown bold markers.
    return line.replace("**", "").strip()


# ---------------------------------------------------------------------------
# Inputs and provenance
# ---------------------------------------------------------------------------

def load_features() -> dict:
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Missing features CSV: {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)
    if len(df) != 1:
        raise ValueError(f"Expected one DF063 feature row, found {len(df)}")
    row = {k: safe_value(v) for k, v in df.iloc[0].to_dict().items()}
    if str(row.get("evidence_id")) != CASE_ID:
        raise ValueError(
            f"Feature row evidence_id is {row.get('evidence_id')!r}, expected {CASE_ID!r}"
        )
    return row


def build_manifest(features: dict) -> dict:
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Missing original archive: {ARCHIVE}")
    if not NORMALIZED_CSV.exists():
        raise FileNotFoundError(f"Missing normalized telemetry: {NORMALIZED_CSV}")

    archive_md5 = hash_file(ARCHIVE, "md5")
    archive_sha1 = hash_file(ARCHIVE, "sha1")
    archive_sha256 = hash_file(ARCHIVE, "sha256")

    source_path = resolve_project_path(features.get("source_file")) or NORMALIZED_CSV
    summary_path = resolve_project_path(features.get("summary_file"))

    if not source_path.exists():
        source_path = NORMALIZED_CSV

    source_sha256_current = hash_file(source_path, "sha256")
    source_sha256_recorded = str(features.get("source_sha256") or "")

    summary_sha256_current = None
    summary_sha256_recorded = str(features.get("summary_sha256") or "")
    if summary_path and summary_path.exists():
        summary_sha256_current = hash_file(summary_path, "sha256")

    permissions = oct(ARCHIVE.stat().st_mode & 0o777)
    write_bits_set = bool(ARCHIVE.stat().st_mode & 0o222)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": CASE_ID,
        "dataset": CASE_LABEL,
        "scope": "Android logical acquisition - one DJI GO 4 flight record",
        "original_archive": {
            "path": str(ARCHIVE.relative_to(ROOT)),
            "size_bytes": ARCHIVE.stat().st_size,
            "permissions": permissions,
            "write_bits_set": write_bits_set,
            "preservation_note": (
                "Local preservation copy with filesystem permissions; this is not a hardware write blocker."
            ),
            "md5": archive_md5,
            "official_md5": OFFICIAL_MEDIA01_MD5,
            "md5_matches_official": archive_md5 == OFFICIAL_MEDIA01_MD5,
            "sha1": archive_sha1,
            "official_sha1": OFFICIAL_MEDIA01_SHA1,
            "sha1_matches_official": archive_sha1 == OFFICIAL_MEDIA01_SHA1,
            "sha256": archive_sha256,
        },
        "normalized_telemetry": {
            "path": str(source_path.relative_to(ROOT)) if source_path.is_relative_to(ROOT) else str(source_path),
            "sha256_current": source_sha256_current,
            "sha256_recorded_by_detector": source_sha256_recorded,
            "sha256_matches_detector": source_sha256_current == source_sha256_recorded,
        },
        "summary_artifact": {
            "path": (
                str(summary_path.relative_to(ROOT))
                if summary_path and summary_path.exists() and summary_path.is_relative_to(ROOT)
                else (str(summary_path) if summary_path else None)
            ),
            "sha256_current": summary_sha256_current,
            "sha256_recorded_by_detector": summary_sha256_recorded,
            "sha256_matches_detector": (
                summary_sha256_current == summary_sha256_recorded
                if summary_sha256_current is not None
                else None
            ),
        },
        "tools": {
            "python": platform.python_version(),
            "pydjirecord": package_version("pydjirecord"),
            "pandas": pd.__version__,
            "matplotlib": package_version("matplotlib"),
            "reportlab": REPORTLAB_VERSION,
            "djiparsetxt_git_commit": djiparsetxt_commit(),
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# Agent execution and citation verification
# ---------------------------------------------------------------------------

def run_agent() -> tuple[str, dict, str]:
    if not AGENT.exists():
        raise FileNotFoundError(f"Missing agent: {AGENT}")

    cmd = [
        sys.executable,
        str(AGENT),
        "--dataset",
        "nist",
        "--case",
        CASE_ID,
    ]
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "DroneTrace agent failed.\n"
            f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        )

    stdout = result.stdout
    report_marker = "=== DRONETRACE AGENT REPORT ==="
    verify_marker = "=== CITATION VERIFICATION ==="

    if report_marker not in stdout or verify_marker not in stdout:
        raise ValueError("Could not locate report/citation markers in agent output.")

    after_report = stdout.split(report_marker, 1)[1]
    report_text, verify_text = after_report.split(verify_marker, 1)
    report_text = report_text.strip()

    decoder = json.JSONDecoder()
    verify_obj, _ = decoder.raw_decode(verify_text.lstrip())

    wording = {
        "all_four_summary_crosschecks_phrase": (
            "All four summary cross-checks passed." in report_text
        ),
        "timestamps_do_not_move_backwards_phrase": (
            "Timestamps do not move backwards." in report_text
        ),
    }

    return report_text, verify_obj, stdout


# ---------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------

def make_visuals() -> None:
    df = pd.read_csv(NORMALIZED_CSV)

    required = {
        "timestamp",
        "latitude",
        "longitude",
        "altitude_m",
        "horizontal_speed_ms",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Normalized telemetry is missing columns: {missing}")

    plot_df = df.dropna(subset=["latitude", "longitude"]).copy()

    # Flight path - scatter only, to avoid implying straight-line travel between samples.
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.scatter(plot_df["longitude"], plot_df["latitude"], s=7, label="Telemetry samples")
    if not plot_df.empty:
        ax.scatter(
            plot_df.iloc[0]["longitude"],
            plot_df.iloc[0]["latitude"],
            s=55,
            marker="o",
            label="Start",
        )
        ax.scatter(
            plot_df.iloc[-1]["longitude"],
            plot_df.iloc[-1]["latitude"],
            s=55,
            marker="x",
            label="End",
        )
    ax.set_title("Flight Path - Telemetry Samples")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FLIGHT_PATH_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    timeline = df.copy()
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"], errors="coerce")
    timeline = timeline.dropna(subset=["timestamp"]).copy()
    if not timeline.empty:
        timeline["elapsed_s"] = (
            timeline["timestamp"] - timeline["timestamp"].iloc[0]
        ).dt.total_seconds()
    else:
        timeline["elapsed_s"] = []

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.plot(timeline["elapsed_s"], timeline["altitude_m"])
    ax.set_title("Altitude Timeline")
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Altitude (m)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(ALTITUDE_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.plot(timeline["elapsed_s"], timeline["horizontal_speed_ms"])
    ax.set_title("Horizontal Speed Timeline")
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Horizontal speed (m/s)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(SPEED_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------

def pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=10,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subsection",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            spaceBefore=6,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CitationText",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            parent=styles["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            borderWidth=0.7,
            borderColor=colors.HexColor("#888888"),
            borderPadding=7,
            backColor=colors.HexColor("#F3F3F3"),
            spaceBefore=6,
            spaceAfter=8,
        )
    )
    return styles


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 10 * mm, f"DroneTrace | {CASE_LABEL} | {CASE_ID}")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def paragraph(text: str, style):
    return Paragraph(html.escape(str(text)).replace("\n", "<br/>") , style)


def make_table(rows, widths=None, header=True):
    data = [[str(cell) if cell is not None else "" for cell in row] for row in rows]
    table = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BBBBBB")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9E9E9")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    table.setStyle(TableStyle(commands))
    return table


def agent_story(report_text: str, styles):
    story = []
    for raw_line in report_text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 3))
            continue

        cleaned = clean_agent_line(stripped)
        upper = cleaned.upper()

        if upper in {"OBSERVATION: RULES THAT PASSED", "OBSERVATION: FEATURES NO RULE EVALUATES", "INTERPRETATION"}:
            story.append(paragraph(cleaned, styles["Subsection"]))
        elif cleaned.startswith("Finding for "):
            story.append(paragraph(cleaned, styles["Subsection"]))
        elif cleaned.startswith("Conclusion:"):
            story.append(paragraph(cleaned, styles["Callout"]))
        elif cleaned in {"SUPPORTED", "CONFLICTING", "INSUFFICIENT"} or cleaned.startswith("SUPPORTED (") or cleaned.startswith("CONFLICTING (") or cleaned.startswith("INSUFFICIENT ("):
            story.append(paragraph(cleaned, styles["Callout"]))
        elif stripped.startswith("-"):
            body = cleaned[1:].strip()
            story.append(
                Paragraph(
                    "&bull; " + html.escape(body),
                    styles["CitationText"],
                )
            )
        else:
            story.append(paragraph(cleaned, styles["CitationText"]))
    return story


def build_pdf(features: dict, manifest: dict, agent_text: str, citation: dict, wording: dict):
    styles = pdf_styles()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="DroneTrace Forensic Examination Report - DF063",
        author="DroneTrace",
    )

    story = []

    # Cover
    story += [
        Spacer(1, 22 * mm),
        paragraph("DroneTrace Forensic Examination Report", styles["ReportTitle"]),
        paragraph(CASE_LABEL, styles["ReportSubtitle"]),
        paragraph(CASE_ID, styles["ReportSubtitle"]),
        Spacer(1, 8 * mm),
        paragraph(
            "Scope: Android logical acquisition - one DJI GO 4 flight record. "
            "This report documents deterministic extraction, cross-parser validation, "
            "an evidence-grounded AI examiner finding, and citation verification.",
            styles["Callout"],
        ),
        Spacer(1, 8 * mm),
        make_table(
            [
                ["Item", "Value"],
                ["Evidence source", "NIST/VTO DF063"],
                ["Aircraft", str(features.get("summary_product_type") or "Unknown")],
                ["Log version", str(features.get("summary_log_version") or "Unknown")],
                ["Report generated (UTC)", manifest["generated_at_utc"]],
                ["Agent citation verification", "PASS" if citation.get("all_valid") else "FAIL"],
            ],
            widths=[45 * mm, 115 * mm],
        ),
        Spacer(1, 10 * mm),
        paragraph(
            "Important scope note: cross-parser agreement compares two parser views of the same flight-record artifact. "
            "It is validation of extraction consistency, not independent cross-source corroboration.",
            styles["BodySmall"],
        ),
        PageBreak(),
    ]

    # 1. Provenance
    story.append(paragraph("1. Evidence Provenance and Integrity", styles["Section"]))
    archive = manifest["original_archive"]
    story.append(
        make_table(
            [
                ["Property", "Recorded value"],
                ["Preservation archive", archive["path"]],
                ["Archive size", f"{archive['size_bytes']:,} bytes"],
                ["Filesystem permissions", archive["permissions"]],
                ["Official MD5 match", str(archive["md5_matches_official"])],
                ["MD5", archive["md5"]],
                ["Official SHA-1 match", str(archive["sha1_matches_official"])],
                ["SHA-1", archive["sha1"]],
                ["Computed SHA-256", archive["sha256"]],
            ],
            widths=[48 * mm, 112 * mm],
        )
    )
    story.append(Spacer(1, 5))
    story.append(paragraph(archive["preservation_note"], styles["BodySmall"]))

    norm = manifest["normalized_telemetry"]
    summary = manifest["summary_artifact"]
    story.append(paragraph("Derived artifact integrity", styles["Subsection"]))
    story.append(
        make_table(
            [
                ["Artifact", "Current SHA-256", "Matches recorded hash"],
                ["Normalized telemetry", norm["sha256_current"], str(norm["sha256_matches_detector"])],
                ["Parser summary", summary["sha256_current"], str(summary["sha256_matches_detector"])],
            ],
            widths=[38 * mm, 91 * mm, 31 * mm],
        )
    )

    story.append(paragraph("Tool record", styles["Subsection"]))
    tool_rows = [["Tool", "Version / revision"]]
    for key, value in manifest["tools"].items():
        tool_rows.append([key, value])
    story.append(make_table(tool_rows, widths=[48 * mm, 112 * mm]))

    # 2. Flight overview
    story.append(paragraph("2. Flight Overview", styles["Section"]))
    overview_rows = [
        ["Metric", "Value"],
        ["Telemetry rows", features.get("total_rows")],
        ["Valid GPS rows", features.get("valid_gps_rows")],
        ["Start time", features.get("start_time_utc")],
        ["End time", features.get("end_time_utc")],
        ["Duration", f"{features.get('duration_s')} s"],
        ["Maximum altitude", f"{features.get('max_altitude_m')} m"],
        ["Maximum horizontal speed", f"{features.get('max_horizontal_speed_ms')} m/s"],
        ["Maximum vertical speed", f"{features.get('max_vertical_speed_ms')} m/s"],
        ["Duplicate timestamp rows", features.get("duplicate_timestamp_rows")],
        ["Backwards timestamp rows", features.get("backwards_timestamp_rows")],
        ["Maximum sample gap", f"{features.get('max_sample_gap_s')} s"],
    ]
    story.append(make_table(overview_rows, widths=[65 * mm, 95 * mm]))
    story.append(Spacer(1, 6))
    story.append(
        paragraph(
            "Timestamp interpretation follows the parser-derived UTC-aligned representation used by the detector. "
            "Duplicate timestamps are preserved as observations and are not automatically treated as anomalies.",
            styles["BodySmall"],
        )
    )

    # 3. Deterministic checks
    story.append(paragraph("3. Deterministic Examination", styles["Section"]))
    det_rows = [
        ["Check / feature", "Observed result", "Assessment"],
        ["Backwards time", features.get("backwards_timestamp_rows"), bool_word(features.get("check_no_backwards_time"))],
        ["GPS available", features.get("valid_gps_rows"), bool_word(features.get("check_gps_available"))],
        ["Flight activity present", "Recorded flight states present", bool_word(features.get("check_flight_activity_present"))],
        ["Duplicate timestamps", features.get("duplicate_timestamp_rows"), "UNASSESSED"],
        ["Maximum sample gap", f"{features.get('max_sample_gap_s')} s", "UNASSESSED"],
        ["Record-count difference", features.get("record_count_difference"), "UNASSESSED"],
    ]
    story.append(make_table(det_rows, widths=[55 * mm, 65 * mm, 40 * mm]))

    story.append(paragraph("Cross-parser validation", styles["Subsection"]))
    cross_rows = [
        ["Measure", "Telemetry", "Summary view", "Match"],
        ["Duration (s)", features.get("duration_s"), features.get("summary_duration_s"), bool_word(features.get("check_summary_duration_match"))],
        ["Max altitude (m)", features.get("max_altitude_m"), features.get("summary_max_altitude_m"), bool_word(features.get("check_summary_altitude_match"))],
        ["Max horizontal speed (m/s)", features.get("max_horizontal_speed_ms"), features.get("summary_max_horizontal_speed_ms"), bool_word(features.get("check_summary_horizontal_speed_match"))],
        ["Max vertical speed (m/s)", features.get("max_vertical_speed_ms"), features.get("summary_max_vertical_speed_ms"), bool_word(features.get("check_summary_vertical_speed_match"))],
    ]
    story.append(make_table(cross_rows, widths=[47 * mm, 39 * mm, 46 * mm, 28 * mm]))
    story.append(
        paragraph(
            "All four checks compare two parser-derived views of the same underlying DJI flight-record artifact. "
            "Agreement supports extraction consistency; it does not independently prove absence of tampering.",
            styles["BodySmall"],
        )
    )

    # 4. Visuals
    story.append(PageBreak())
    story.append(paragraph("4. Flight Visualizations", styles["Section"]))
    story.append(Image(str(FLIGHT_PATH_PNG), width=160 * mm, height=108 * mm))
    story.append(paragraph("Figure 1. Scatter visualization of recovered GPS telemetry samples. Lines are not drawn between points.", styles["BodySmall"]))
    story.append(Spacer(1, 5))
    story.append(Image(str(ALTITUDE_PNG), width=160 * mm, height=93 * mm))
    story.append(paragraph("Figure 2. Altitude over elapsed telemetry time.", styles["BodySmall"]))
    story.append(PageBreak())
    story.append(Image(str(SPEED_PNG), width=160 * mm, height=93 * mm))
    story.append(paragraph("Figure 3. Horizontal speed over elapsed telemetry time.", styles["BodySmall"]))

    # 5. Agent finding
    story.append(paragraph("5. Evidence-Grounded AI Examiner Finding", styles["Section"]))
    story.append(
        paragraph(
            "The following text is the agent's examiner-style finding. The agent receives only allow-listed deterministic evidence fields. "
            "Ground-truth labels are not supplied to the agent.",
            styles["BodySmall"],
        )
    )
    story.extend(agent_story(agent_text, styles))

    # 6. Verification
    story.append(paragraph("6. Citation Verification", styles["Section"]))
    verification_rows = [
        ["Metric", "Result"],
        ["Citations emitted", citation.get("citation_count")],
        ["Existing citations", f"{citation.get('existence_valid_count')}/{citation.get('citation_count')}"],
        ["All citation fields exist", citation.get("existence_all_valid")],
        ["Values checked", citation.get("value_checked_count")],
        ["Values matched", f"{citation.get('value_match_count')}/{citation.get('value_checked_count')}"],
        ["All checked values valid", citation.get("values_all_valid")],
        ["Overall verifier result", citation.get("all_valid")],
    ]
    story.append(make_table(verification_rows, widths=[85 * mm, 75 * mm]))
    story.append(
        paragraph(
            "A citation can be existence-valid without receiving a value check when the surrounding statement does not expose a simple literal value "
            "that the current verifier can parse. The full per-citation verification record is preserved in citation_verification.json.",
            styles["BodySmall"],
        )
    )

    story.append(paragraph("Report wording QA", styles["Subsection"]))
    qa_rows = [
        ["Required wording", "Present"],
        ["All four summary cross-checks passed.", wording["all_four_summary_crosschecks_phrase"]],
        ["Timestamps do not move backwards.", wording["timestamps_do_not_move_backwards_phrase"]],
    ]
    story.append(make_table(qa_rows, widths=[120 * mm, 40 * mm]))

    # 7. Limitations
    story.append(paragraph("7. Limitations and Scope", styles["Section"]))
    limitations = [
        "This report covers one DJI GO 4 flight record from the Android logical acquisition and is not a complete examination of every DF063 evidence source.",
        "The pydjirecord summary and djiparsetxt telemetry are two parser views of the same artifact; they are not independent evidence sources.",
        "The detector currently has no explicit rule or threshold for duplicate timestamps, the maximum sample gap, or the one-record line-count difference; these remain UNASSESSED.",
        "Some DJI record types produced parser warnings during the extraction workflow. The report relies only on the successfully recovered and normalized telemetry fields used by the deterministic detector.",
        "A passing citation verifier shows that cited fields exist and that parsed literal values match stored evidence where value checking was possible. It does not by itself prove that every narrative inference is evidentially sufficient.",
        "No conclusion about intent, cause, or deliberate modification is made unless supported by an explicit deterministic rule or independently corroborated evidence.",
    ]
    for item in limitations:
        story.append(Paragraph("&bull; " + html.escape(item), styles["BodySmall"]))

    story.append(paragraph("8. Reproducibility Artifacts", styles["Section"]))
    reproducibility_rows = [
        ["Artifact", "Location relative to project root"],
        ["PDF report", str(PDF_PATH.relative_to(ROOT))],
        ["Agent finding", str(AGENT_TEXT_PATH.relative_to(ROOT))],
        ["Citation verification", str(CITATION_JSON_PATH.relative_to(ROOT))],
        ["Evidence manifest", str(MANIFEST_PATH.relative_to(ROOT))],
        ["Flight path", str(FLIGHT_PATH_PNG.relative_to(ROOT))],
        ["Altitude timeline", str(ALTITUDE_PNG.relative_to(ROOT))],
        ["Speed timeline", str(SPEED_PNG.relative_to(ROOT))],
    ]
    story.append(make_table(reproducibility_rows, widths=[50 * mm, 110 * mm]))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate the DroneTrace DF063 forensic report")
    parser.add_argument(
        "--skip-agent",
        action="store_true",
        help="Reuse existing agent_report.txt and citation_verification.json instead of calling the API.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    features = load_features()
    manifest = build_manifest(features)

    if args.skip_agent:
        if not AGENT_TEXT_PATH.exists() or not CITATION_JSON_PATH.exists():
            raise FileNotFoundError(
                "--skip-agent requested, but saved agent_report.txt/citation_verification.json do not exist."
            )
        agent_text = AGENT_TEXT_PATH.read_text(encoding="utf-8")
        citation = json.loads(CITATION_JSON_PATH.read_text(encoding="utf-8"))
        wording = {
            "all_four_summary_crosschecks_phrase": "All four summary cross-checks passed." in agent_text,
            "timestamps_do_not_move_backwards_phrase": "Timestamps do not move backwards." in agent_text,
        }
    else:
        agent_text, citation, _ = run_agent()
        wording = {
            "all_four_summary_crosschecks_phrase": "All four summary cross-checks passed." in agent_text,
            "timestamps_do_not_move_backwards_phrase": "Timestamps do not move backwards." in agent_text,
        }
        AGENT_TEXT_PATH.write_text(agent_text + "\n", encoding="utf-8")
        CITATION_JSON_PATH.write_text(
            json.dumps(citation, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    manifest["agent_qa"] = {
        "citation_all_valid": bool(citation.get("all_valid")),
        **wording,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    make_visuals()
    build_pdf(features, manifest, agent_text, citation, wording)

    print("\n=== DRONETRACE NIST REPORT COMPLETE ===")
    print(f"PDF: {PDF_PATH.relative_to(ROOT)}")
    print(f"Citation verifier: {'PASS' if citation.get('all_valid') else 'FAIL'}")
    print(
        "Wording - four cross-checks: "
        + ("PASS" if wording["all_four_summary_crosschecks_phrase"] else "FAIL")
    )
    print(
        "Wording - timestamps do not move backwards: "
        + ("PASS" if wording["timestamps_do_not_move_backwards_phrase"] else "FAIL")
    )
    print(f"Archive MD5 official match: {manifest['original_archive']['md5_matches_official']}")
    print(f"Archive SHA1 official match: {manifest['original_archive']['sha1_matches_official']}")
    print(
        "Normalized CSV SHA256 match: "
        f"{manifest['normalized_telemetry']['sha256_matches_detector']}"
    )
    print(f"Sidecars: {OUTPUT_DIR.relative_to(ROOT)}")

    if not citation.get("all_valid"):
        print("WARNING: citation verification did not fully pass. Review before using the PDF.")
    if not all(wording.values()):
        print("WARNING: one or more requested wording checks failed. Review the AI finding in the PDF.")


if __name__ == "__main__":
    main()
