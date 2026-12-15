from pathlib import Path
import argparse
import hashlib
import html
import json
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak
)

DATASET = Path("drone_temparing_dataset_v2")
FEATURES_FILE = Path("feasibility_v3_features.csv")
RESULTS_FILE = Path("feasibility_v3_results.csv")
REPORTS_DIR = Path("reports")


def ascii_clean(value):
    text = str(value)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2248": "~",
        "\u00b2": "^2",
        "\u00a0": " ",
        "\u2022": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("ascii", "replace").decode("ascii")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(a))


def parse_evidence_id(evidence_id):
    m = re.fullmatch(
        r"(?P<profile>.+)_rep(?P<rep>\d+)_case(?P<case>\d+)",
        evidence_id,
    )
    if not m:
        raise ValueError(
            "Evidence ID must look like subtle_rep03_case0004"
        )
    return m.group("profile"), m.group("rep"), m.group("case")


def find_raw_flightlog(evidence_id):
    profile, rep, case_number = parse_evidence_id(evidence_id)
    case_root = DATASET / profile / f"rep_{rep}" / "cases"

    matches = sorted(
        case_root.glob(
            f"case_{case_number}_*/decoded_flightlog.csv"
        )
    )

    if not matches:
        raise FileNotFoundError(
            f"Could not locate raw flight log for {evidence_id}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple raw flight logs found for {evidence_id}"
        )

    # The directory suffix is intentionally not exposed in the report.
    return matches[0]


def load_case_rows(evidence_id):
    features = pd.read_csv(FEATURES_FILE)
    results = pd.read_csv(RESULTS_FILE)

    f = features[
        features["evidence_id"].astype(str) == evidence_id
    ]
    r = results[
        results["evidence_id"].astype(str) == evidence_id
    ]

    if f.empty:
        raise ValueError(
            f"{evidence_id} not found in {FEATURES_FILE}"
        )
    if r.empty:
        raise ValueError(
            f"{evidence_id} not found in {RESULTS_FILE}"
        )

    return f.iloc[0], r.iloc[0]


def load_agent_outputs(evidence_id):
    report_path = REPORTS_DIR / f"{evidence_id}_report.txt"
    citation_path = (
        REPORTS_DIR
        / f"{evidence_id}_citation_verification.json"
    )

    if not report_path.exists():
        raise FileNotFoundError(
            f"Missing agent report: {report_path}"
        )
    if not citation_path.exists():
        raise FileNotFoundError(
            f"Missing citation verification: {citation_path}"
        )

    report_text = report_path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    citation_data = json.loads(
        citation_path.read_text(encoding="utf-8")
    )

    return report_text, citation_data


def prepare_telemetry(raw_path):
    df = pd.read_csv(raw_path)
    df = df.reset_index().rename(
        columns={"index": "row_idx"}
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    df = df[
        df["timestamp"].dt.year >= 2000
    ].copy()

    df["dt_s"] = (
        df["timestamp"].diff().dt.total_seconds()
    )

    df["distance_m"] = haversine_m(
        df["latitude"].shift(),
        df["longitude"].shift(),
        df["latitude"],
        df["longitude"],
    )

    df["gps_speed_m_s"] = np.where(
        df["dt_s"] > 0,
        df["distance_m"] / df["dt_s"],
        np.nan,
    )

    return df


def find_same_time_jump_row(df):
    same = df[df["dt_s"] == 0].copy()
    if same.empty:
        return None

    values = pd.to_numeric(
        same["distance_m"],
        errors="coerce",
    )

    if not values.notna().any():
        return None

    return int(same.loc[values.idxmax(), "row_idx"])



def make_flight_path_plot(
    df,
    feature_row,
    output_path,
):
    """Clean overview: points only, so anomalous jumps do not create a spaghetti plot."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    # Downsample only for display if the case is very large.
    plot_df = df.iloc[::max(1, len(df) // 3500)].copy()

    ax.scatter(
        plot_df["longitude"],
        plot_df["latitude"],
        s=5,
        alpha=0.35,
        label="Recorded GPS samples",
    )

    gps_row = feature_row.get("max_gps_speed_row")
    if pd.notna(gps_row):
        gps_point = df[df["row_idx"] == int(gps_row)]
        if not gps_point.empty:
            ax.scatter(
                gps_point["longitude"],
                gps_point["latitude"],
                s=90,
                marker="o",
                label=f"Max GPS-speed anomaly (row {int(gps_row)})",
                zorder=6,
            )

    same_time_row = find_same_time_jump_row(df)
    if same_time_row is not None:
        jump_point = df[df["row_idx"] == same_time_row]
        if not jump_point.empty:
            ax.scatter(
                jump_point["longitude"],
                jump_point["latitude"],
                s=100,
                marker="x",
                linewidths=2,
                label=f"Max same-time jump (row {same_time_row})",
                zorder=7,
            )

    ax.set_title("Flight path overview with anomaly markers")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.20)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_speed_plot(
    df,
    feature_row,
    result_row,
    output_path,
):
    """Focused local speed plot around the strongest GPS anomaly."""
    max_row = feature_row.get("max_gps_speed_row")
    if pd.isna(max_row):
        center = int(df["row_idx"].median())
    else:
        center = int(max_row)

    # Tight window so the examiner can actually see the anomaly.
    window = df[
        (df["row_idx"] >= center - 25)
        & (df["row_idx"] <= center + 25)
    ].copy()

    finite = window[
        np.isfinite(pd.to_numeric(window["gps_speed_m_s"], errors="coerce"))
    ].copy()

    fig, ax = plt.subplots(figsize=(8.2, 4.8))

    if not finite.empty:
        ax.plot(
            finite["row_idx"],
            finite["gps_speed_m_s"],
            marker="o",
            markersize=3.5,
            linewidth=1.1,
            label="GPS-derived speed",
        )

    threshold = result_row.get("threshold_max_gps_speed")

    if pd.notna(threshold):
        ax.axhline(
            float(threshold),
            linestyle="--",
            linewidth=1.2,
            label=f"Threshold ({float(threshold):g} m/s)",
        )

    if pd.notna(max_row):
        max_value = feature_row.get("max_gps_speed")
        ax.axvline(
            int(max_row),
            linestyle=":",
            linewidth=1.2,
            label=f"Maximum anomaly row ({int(max_row)})",
        )
        if pd.notna(max_value):
            ax.annotate(
                f"{float(max_value):,.1f} m/s",
                xy=(int(max_row), float(max_value)),
                xytext=(8, 10),
                textcoords="offset points",
                fontsize=8,
                arrowprops={"arrowstyle": "->", "linewidth": 0.8},
            )

    ax.set_title("GPS-derived speed near the strongest anomaly")
    ax.set_xlabel("Source row index")
    ax.set_ylabel("GPS-derived speed (m/s)")
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def bool_text(value):
    return "FLAGGED" if bool(value) else "PASS"


def fmt_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"
    try:
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return ascii_clean(value)


def build_evidence_table(feature_row, result_row):
    rows = [
        [
            "Check",
            "Observed",
            "Threshold",
            "Result",
        ],
        [
            "Same-time position jump",
            f"{fmt_number(feature_row.get('same_time_jump_m'))} m",
            f"{fmt_number(result_row.get('threshold_same_time_jump_m'))} m",
            bool_text(
                result_row.get("flag_same_time_jump")
            ),
        ],
        [
            "GPS-derived speed",
            f"{fmt_number(feature_row.get('max_gps_speed'))} m/s",
            f"{fmt_number(result_row.get('threshold_max_gps_speed'))} m/s",
            bool_text(
                result_row.get("flag_max_gps_speed")
            ),
        ],
        [
            "Speed mismatch",
            f"{fmt_number(feature_row.get('speed_mismatch'))} m/s",
            f"{fmt_number(result_row.get('threshold_speed_mismatch'))} m/s",
            bool_text(
                result_row.get("flag_speed_mismatch")
            ),
        ],
        [
            "Acceleration",
            f"{fmt_number(feature_row.get('max_accel'))} m/s^2",
            f"{fmt_number(result_row.get('threshold_max_accel'))} m/s^2",
            bool_text(
                result_row.get("flag_max_accel")
            ),
        ],
        [
            "Climb/descent rate",
            f"{fmt_number(feature_row.get('max_climb'))} m/s",
            f"{fmt_number(result_row.get('threshold_max_climb'))} m/s",
            bool_text(
                result_row.get("flag_max_climb")
            ),
        ],
        [
            "Time-gap ratio",
            fmt_number(feature_row.get("time_gap_ratio")),
            fmt_number(
                result_row.get("threshold_time_gap_ratio")
            ),
            bool_text(
                result_row.get("flag_time_gap")
            ),
        ],
        [
            "Backwards-time events",
            fmt_number(
                feature_row.get("time_backwards"),
                decimals=0,
            ),
            "0 expected",
            bool_text(
                result_row.get("flag_time_backwards")
            ),
        ],
    ]
    return rows


def narrative_to_flowables(text, styles):
    items = []
    for raw_line in text.splitlines():
        line = ascii_clean(raw_line).strip()
        if not line:
            items.append(Spacer(1, 2.5 * mm))
            continue

        clean = line.replace("**", "")

        if (
            line.startswith("**")
            and line.endswith("**")
        ):
            items.append(
                Paragraph(
                    html.escape(clean),
                    styles["NarrativeHeading"],
                )
            )
        elif clean.startswith("- "):
            items.append(
                Paragraph(
                    html.escape(clean[2:]),
                    styles["NarrativeBullet"],
                    bulletText="-",
                )
            )
        else:
            items.append(
                Paragraph(
                    html.escape(clean),
                    styles["NarrativeBody"],
                )
            )
    return items


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(
        18 * mm,
        10 * mm,
        f"DroneTrace forensic report - {doc.case_id}",
    )
    canvas.drawRightString(
        A4[0] - 18 * mm,
        10 * mm,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def generate_report(evidence_id):
    feature_row, result_row = load_case_rows(evidence_id)
    agent_text, citation_data = load_agent_outputs(
        evidence_id
    )
    raw_path = find_raw_flightlog(evidence_id)
    telemetry = prepare_telemetry(raw_path)

    # Consistency check:
    # "analysed_rows" must mean the same thing in detector_v3.py
    # and report_generator.py.
    expected_rows = int(feature_row["analysed_rows"])
    actual_rows = len(telemetry)

    if actual_rows != expected_rows:
        raise ValueError(
            "Row-count mismatch between detector and report generator: "
            f"detector={expected_rows}, report_generator={actual_rows}. "
            "Check timestamp preprocessing before generating the report."
        )

    out_dir = REPORTS_DIR / evidence_id
    out_dir.mkdir(parents=True, exist_ok=True)

    flight_path_png = out_dir / "flight_path.png"
    speed_png = out_dir / "gps_speed_window.png"
    pdf_path = out_dir / "DroneTrace_Report.pdf"
    summary_json = out_dir / "evidence_summary.json"

    make_flight_path_plot(
        telemetry,
        feature_row,
        flight_path_png,
    )
    make_speed_plot(
        telemetry,
        feature_row,
        result_row,
        speed_png,
    )

    predicted = bool(result_row.get("predicted"))
    status = (
        "ANOMALIES DETECTED"
        if predicted
        else "NO RULE-BASED ANOMALIES"
    )

    citation_count = int(
        citation_data.get("citation_count", 0)
    )

    existence_valid_count = int(
        citation_data.get("existence_valid_count", 0)
    )

    existence_all_valid = bool(
        citation_data.get("existence_all_valid", False)
    )

    value_checked_count = int(
        citation_data.get("value_checked_count", 0)
    )

    value_match_count = int(
        citation_data.get("value_match_count", 0)
    )

    values_all_valid = bool(
        citation_data.get("values_all_valid", False)
    )

    all_valid = bool(
        citation_data.get("all_valid", False)
    )

    source_hash = sha256_file(raw_path)

    machine_summary = {
        "evidence_id": evidence_id,
        "status": status,
        "predicted": predicted,
        "raw_evidence_sha256": source_hash,
        "rows_total": (
            int(feature_row["total_rows"])
            if pd.notna(feature_row.get("total_rows"))
            else None
        ),
        "rows_analysed": (
            int(feature_row["analysed_rows"])
            if pd.notna(feature_row.get("analysed_rows"))
            else None
        ),
        "citation_count": citation_count,
        "citation_existence_valid": existence_valid_count,
        "citation_existence_all_valid": existence_all_valid,
        "value_checked_count": value_checked_count,
        "value_match_count": value_match_count,
        "values_all_valid": values_all_valid,
        "all_citations_valid": all_valid,
        "features": {
            k: (
                None
                if pd.isna(v)
                else (
                    v.item()
                    if hasattr(v, "item")
                    else v
                )
            )
            for k, v in feature_row.to_dict().items()
        },
        "results": {
            k: (
                None
                if pd.isna(v)
                else (
                    v.item()
                    if hasattr(v, "item")
                    else v
                )
            )
            for k, v in result_row.to_dict().items()
        },
        "note": (
            "Ground-truth labels are intentionally not read "
            "by this report generator."
        ),
    }

    summary_json.write_text(
        json.dumps(
            machine_summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            spaceAfter=5 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="Status",
            parent=styles["Heading2"],
            alignment=TA_CENTER,
            fontSize=12,
            leading=15,
            spaceAfter=5 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=11,
            wordWrap="CJK",
        )
    )

    styles.add(
        ParagraphStyle(
            name="NarrativeHeading",
            parent=styles["Heading3"],
            fontSize=10.5,
            leading=13,
            spaceBefore=2 * mm,
            spaceAfter=1.5 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="NarrativeBody",
            parent=styles["BodyText"],
            fontSize=8.8,
            leading=12,
            wordWrap="CJK",
            spaceAfter=1.5 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="NarrativeBullet",
            parent=styles["BodyText"],
            fontSize=8.8,
            leading=12,
            leftIndent=5 * mm,
            firstLineIndent=-3 * mm,
            wordWrap="CJK",
            spaceAfter=1.2 * mm,
        )
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"DroneTrace Report - {evidence_id}",
        author="DroneTrace",
    )
    doc.case_id = evidence_id

    story = []

    story.append(
        Paragraph(
            "DroneTrace Forensic Examination Report",
            styles["TitleCenter"],
        )
    )
    story.append(
        Paragraph(
            html.escape(evidence_id),
            styles["Heading2"],
        )
    )
    story.append(
        Paragraph(
            html.escape(status),
            styles["Status"],
        )
    )

    metadata = [
        ["Evidence ID", evidence_id],
        [
            "Generated",
            datetime.now()
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S %Z"),
        ],
        [
            "Rows analysed",
            f"{int(feature_row.get('analysed_rows', 0)):,}"
            f" of {int(feature_row.get('total_rows', 0)):,}",
        ],
        [
            "Raw evidence SHA-256",
            source_hash,
        ],
        [
            "Citation existence",
            (
                f"PASS - {existence_valid_count}/{citation_count} fields found"
                if existence_all_valid
                else
                f"REVIEW REQUIRED - {existence_valid_count}/{citation_count} fields found"
            ),
        ],
        [
            "Value verification",
            (
                f"PASS - {value_match_count}/{value_checked_count} checked values matched"
                if value_checked_count > 0 and values_all_valid
                else
                f"REVIEW REQUIRED - {value_match_count}/{value_checked_count} checked values matched"
            ),
        ],
    ]

    metadata_table = Table(
        metadata,
        colWidths=[42 * mm, 115 * mm],
    )
    metadata_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(metadata_table)
    story.append(Spacer(1, 6 * mm))

    story.append(
        Paragraph(
            "Deterministic Findings",
            styles["Heading2"],
        )
    )

    evidence_rows = build_evidence_table(
        feature_row,
        result_row,
    )

    evidence_table = Table(
        evidence_rows,
        colWidths=[
            54 * mm,
            38 * mm,
            35 * mm,
            30 * mm,
        ],
        repeatRows=1,
    )
    evidence_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(evidence_table)
    story.append(Spacer(1, 5 * mm))

    story.append(
        Paragraph(
            "Visual Evidence",
            styles["Heading2"],
        )
    )
    story.append(
        Paragraph(
            "The figures below are produced by deterministic Python "
            "calculations from the raw flight log. The LLM does not "
            "calculate or draw these figures.",
            styles["Small"],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        Image(
            str(flight_path_png),
            width=165 * mm,
            height=125 * mm,
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        Image(
            str(speed_png),
            width=165 * mm,
            height=96 * mm,
        )
    )

    story.append(PageBreak())

    story.append(
        Paragraph(
            "AI Examiner Narrative",
            styles["Heading2"],
        )
    )
    story.append(
        Paragraph(
            "This narrative was generated after DroneTrace exposed "
            "only deterministic feature and rule outputs to the LLM. "
            "Ground-truth labels were not supplied.",
            styles["Small"],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.extend(
        narrative_to_flowables(agent_text, styles)
    )

    story.append(PageBreak())

    story.append(
        Paragraph(
            "Citation Verification",
            styles["Heading2"],
        )
    )
    story.append(
        Paragraph(
            (
                f"DroneTrace found {citation_count} evidence citations. "
                f"{existence_valid_count}/{citation_count} cited fields existed. "
                f"{value_match_count}/{value_checked_count} explicitly written "
                f"values matched the stored evidence. "
                f"Overall result: {'PASS' if all_valid else 'REVIEW REQUIRED'}."
            ),
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 4 * mm))

    citation_rows = [
        [
            "Citation",
            "Exists",
            "Written value",
            "Stored value",
            "Value match",
        ]
    ]

    for check in citation_data.get("checks", []):
        evidence = check.get("evidence") or {}
        values = evidence.get("values", [])
        value_text = ", ".join(
            ascii_clean(v) for v in values
        )
        written_value = check.get("written_value")
        stored_value = check.get("stored_value")
        value_match = check.get("value_match")

        written_text = (
            "N/A"
            if written_value is None
            else ascii_clean(written_value)
        )

        stored_text = (
            "N/A"
            if stored_value is None
            else ascii_clean(stored_value)
        )

        if value_match is True:
            match_text = "Yes"
        elif value_match is False:
            match_text = "No"
        else:
            match_text = "N/A"

        citation_rows.append(
            [
                Paragraph(
                    html.escape(
                        ascii_clean(
                            check.get("citation", "")
                        )
                    ),
                    styles["Small"],
                ),
                "Yes"
                if check.get("exists") is True
                else "No",
                Paragraph(
                    html.escape(written_text),
                    styles["Small"],
                ),
                Paragraph(
                    html.escape(stored_text),
                    styles["Small"],
                ),
                match_text,
            ]
        )

    citation_table = Table(
        citation_rows,
        colWidths=[
            70 * mm,
            14 * mm,
            25 * mm,
            28 * mm,
            20 * mm,
        ],
        repeatRows=1,
    )
    citation_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(citation_table)

    story.append(Spacer(1, 5 * mm))
    story.append(
        Paragraph(
            "Method and Scope Notes",
            styles["Heading2"],
        )
    )
    notes = [
        "The raw telemetry file is analysed read-only.",
        "The report generator does not read feasibility_v3_ground_truth.csv.",
        "Ground truth is reserved for separate research evaluation after the forensic result is produced.",
        "Numerical checks, thresholds, hashes and plots are deterministic.",
        "The LLM is used for investigation and explanation, not for numerical calculation.",
        "Citation verification checks cited-field existence and numeric/Boolean value agreement when an explicit value appears next to the citation. This does not by itself prove that the higher-level interpretation is logically justified.",
    ]
    for note in notes:
        story.append(
            Paragraph(
                html.escape(ascii_clean(note)),
                styles["NarrativeBullet"],
                bulletText="-",
            )
        )

    doc.build(
        story,
        onFirstPage=page_footer,
        onLaterPages=page_footer,
    )

    print("\n=== DRONETRACE REPORT GENERATED ===")
    print(f"PDF: {pdf_path}")
    print(f"Flight path: {flight_path_png}")
    print(f"Speed plot: {speed_png}")
    print(f"Evidence summary: {summary_json}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an examiner-ready DroneTrace PDF report "
            "without reading research ground truth."
        )
    )
    parser.add_argument(
        "--case",
        required=True,
        help="Evidence ID, e.g. subtle_rep03_case0004",
    )
    args = parser.parse_args()
    generate_report(args.case)


if __name__ == "__main__":
    main()
