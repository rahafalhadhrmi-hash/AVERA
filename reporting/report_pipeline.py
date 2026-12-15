from pathlib import Path
import json
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def _clean_markdown(text):
    text = re.sub(
        r"\*\*(.*?)\*\*",
        r"\1",
        str(text),
    )

    text = re.sub(
        r"`(.*?)`",
        r"\1",
        text,
    )

    return text.strip()


def _inline_reportlab_markdown(text):
    """
    Convert only a small, safe subset of Markdown to
    ReportLab Paragraph markup.

    Everything else is escaped first so model-generated text
    cannot inject arbitrary ReportLab/XML markup.
    """
    source = str(text)

    token_re = re.compile(
        r"(\*\*.*?\*\*|`.*?`|\*(?!\s).*?\*)"
    )

    parts = []
    cursor = 0

    for match in token_re.finditer(source):

        parts.append(
            escape(
                source[
                    cursor:match.start()
                ]
            )
        )

        token = match.group(0)

        if (
            token.startswith("**")
            and token.endswith("**")
        ):
            parts.append(
                "<b>"
                + escape(token[2:-2])
                + "</b>"
            )

        elif (
            token.startswith("`")
            and token.endswith("`")
        ):
            parts.append(
                '<font name="Courier">'
                + escape(token[1:-1])
                + "</font>"
            )

        elif (
            token.startswith("*")
            and token.endswith("*")
        ):
            parts.append(
                "<i>"
                + escape(token[1:-1])
                + "</i>"
            )

        cursor = match.end()

    parts.append(
        escape(
            source[cursor:]
        )
    )

    return "".join(parts)


def _append_agent_markdown(
    story,
    text,
    body_style,
    subheading_style,
):
    """
    Render the examiner's limited Markdown instead of
    printing Markdown symbols literally in the PDF.
    """

    for raw_line in str(text).splitlines():

        line = raw_line.strip()

        if not line:
            story.append(
                Spacer(
                    1,
                    1.5 * mm,
                )
            )
            continue

        if line.startswith("### "):

            story.append(
                Paragraph(
                    _inline_reportlab_markdown(
                        line[4:].strip()
                    ),
                    subheading_style,
                )
            )

            continue

        if line.startswith("## "):

            story.append(
                Paragraph(
                    _inline_reportlab_markdown(
                        line[3:].strip()
                    ),
                    subheading_style,
                )
            )

            continue

        if line.startswith("# "):

            story.append(
                Paragraph(
                    _inline_reportlab_markdown(
                        line[2:].strip()
                    ),
                    subheading_style,
                )
            )

            continue

        if line.startswith(
            ("- ", "* ")
        ):

            story.append(
                Paragraph(
                    "• "
                    + _inline_reportlab_markdown(
                        line[2:].strip()
                    ),
                    body_style,
                )
            )

            continue

        verdict_text = (
            line
            .replace("**", "")
            .replace("*", "")
            .strip()
            .upper()
        )

        if verdict_text in {
            "SUPPORTED",
            "CONFLICTING",
            "INSUFFICIENT",
        }:

            story.append(
                Paragraph(
                    "Forensic Conclusion: <b>"
                    + escape(verdict_text)
                    + "</b>",
                    subheading_style,
                )
            )

            continue

        # A short Markdown-only emphasis line such as
        # **Interpretation** or *Observations* becomes a
        # visual subheading rather than body text.
        if (
            len(line) < 80
            and (
                (
                    line.startswith("**")
                    and line.endswith("**")
                )
                or (
                    line.startswith("*")
                    and line.endswith("*")
                )
            )
        ):

            cleaned = re.sub(
                r"^\*{1,2}|\*{1,2}$",
                "",
                line,
            ).strip()

            story.append(
                Paragraph(
                    escape(cleaned),
                    subheading_style,
                )
            )

            continue

        if (
            line.endswith(":")
            and len(line) < 100
        ):

            story.append(
                Paragraph(
                    _inline_reportlab_markdown(
                        line
                    ),
                    subheading_style,
                )
            )

            continue

        story.append(
            Paragraph(
                _inline_reportlab_markdown(
                    line
                ),
                body_style,
            )
        )


def _build_executive_summary(
    manifest,
    evidence_items,
):
    """
    Build a plain-language summary from deterministic case
    results already stored in the manifest/evidence analyses.

    This is not a second AI interpretation.
    """

    recovered = []

    formats = []

    tamper_findings = []

    communication_findings = []

    for item in evidence_items:

        analysis = item.get(
            "analysis",
            {},
        ) or {}

        status = analysis.get(
            "status",
            item.get(
                "status",
            ),
        )

        if status not in {
            "recovered",
            "partial",
        }:
            continue

        recovered.append(item)

        evidence_format = (
            analysis.get(
                "evidence_format"
            )
            or item.get(
                "evidence_format"
            )
        )

        if (
            evidence_format
            and evidence_format
            not in formats
        ):
            formats.append(
                str(evidence_format)
            )

        extracted = analysis.get(
            "extracted",
            {},
        ) or {}

        tamper = extracted.get(
            "tamper_assessment"
        )

        if tamper:
            tamper_findings.append(
                str(tamper)
            )

        # Communication evidence uses its own deterministic
        # assessment vocabulary.
        if (
            evidence_format
            and "COMMUNICATION"
            in str(
                evidence_format
            ).upper()
        ):

            communication = (
                extracted.get(
                    "communication_assessment"
                )
                or extracted.get(
                    "assessment"
                )
            )

            if communication:
                communication_findings.append(
                    str(communication)
                )

    correlations = [
        finding
        for finding in manifest.get(
            "correlations",
            [],
        )
        if isinstance(
            finding,
            dict,
        )
    ]

    correlation_statuses = [
        str(
            finding.get(
                "status",
                "",
            )
        ).upper()
        for finding in correlations
    ]

    ownership = manifest.get(
        "ownership_evidence",
        {},
    ) or {}

    ownership_status = str(
        ownership.get(
            "status",
            "INSUFFICIENT",
        )
    ).upper()

    # -------------------------------------------------
    # WHAT WAS EXAMINED
    # -------------------------------------------------

    if formats:

        friendly_formats = {
            "JPEG_EXIF":
                "JPEG image with metadata",
            "DJI_TXT":
                "DJI flight record",
            "UAV_GROUND_COMMUNICATION_CSV":
                "UAV communication telemetry",
            "CSV":
                "telemetry CSV",
            "SQLITE":
                "SQLite database",
            "ZIP_ACQUISITION":
                "ZIP evidence container",
        }

        readable_formats = [
            friendly_formats.get(
                value,
                str(value).replace("_", " ").lower(),
            )
            for value in formats
        ]

        if len(readable_formats) == 1:
            format_text = readable_formats[0]

        elif len(readable_formats) == 2:
            format_text = (
                readable_formats[0]
                + " and "
                + readable_formats[1]
            )

        else:
            format_text = (
                ", ".join(
                    readable_formats[:-1]
                )
                + ", and "
                + readable_formats[-1]
            )

        examined = (
            f"AVERA examined {len(recovered)} "
            f"recovered evidence item"
            f"{'' if len(recovered) == 1 else 's'}: "
            f"{format_text}."
        )

    else:

        examined = (
            f"AVERA examined {len(recovered)} "
            f"recovered evidence item"
            f"{'' if len(recovered) == 1 else 's'}."
        )

    # -------------------------------------------------
    # KEY FINDING
    # -------------------------------------------------

    findings = []

    if "CONFLICTING" in correlation_statuses:

        findings.append(
            "At least one deterministic cross-evidence "
            "comparison found that the recovered sources "
            "disagree on the dimension being compared."
        )

    elif "SUPPORTED" in correlation_statuses:

        findings.append(
            "At least one deterministic cross-evidence "
            "comparison found the recovered sources "
            "consistent on the dimension being compared."
        )

    if any(
        value in {
            "ANOMALY_DETECTED",
            "SUSPICIOUS",
            "STRONGLY_SUSPICIOUS",
        }
        for value in tamper_findings
    ):

        findings.append(
            "The telemetry contains detector-flagged "
            "anomalies that warrant review."
        )

    if any(
        value in {
            "SUSPICIOUS",
            "ANOMALY_DETECTED",
        }
        for value in communication_findings
    ):

        findings.append(
            "The communication evidence contains "
            "deterministic anomalies or suspicious "
            "patterns that warrant review."
        )

    if not findings:

        findings.append(
            "AVERA completed the applicable "
            "deterministic checks without producing "
            "a stronger case-level anomaly or conflict "
            "finding from the available evidence."
        )

    key_finding = " ".join(
        findings
    )

    # -------------------------------------------------
    # WHAT IT MEANS
    # -------------------------------------------------

    if "CONFLICTING" in correlation_statuses:

        meaning = (
            "The recovered evidence does not agree on at "
            "least one tested comparison. This establishes "
            "a discrepancy, but it does not by itself show "
            "why the sources differ or prove deliberate "
            "manipulation."
        )

    elif (
        any(
            value in {
            "ANOMALY_DETECTED",
            "SUSPICIOUS",
            "STRONGLY_SUSPICIOUS",
        }
            for value in tamper_findings
        )
        or communication_findings
    ):

        meaning = (
            "These results identify unusual or inconsistent "
            "data that deserves forensic review. They do not "
            "by themselves establish malicious activity, "
            "deliberate tampering, an attacker, or a specific "
            "attack type."
        )

    else:

        meaning = (
            "The results describe what the current "
            "deterministic checks could establish from the "
            "available evidence. A passing check is not proof "
            "that an artifact is authentic or unaltered."
        )

    # -------------------------------------------------
    # LIMITS / NEXT STEP
    # -------------------------------------------------

    limits = (
        "Matching hashes establish consistency of the saved "
        "evidence copies from the point at which AVERA "
        "recorded the hashes; they do not independently prove "
        "original authenticity."
    )

    if ownership_status != "AVAILABLE":

        limits += (
            " The examined evidence does not establish a "
            "human owner."
        )

    if "INSUFFICIENT" in correlation_statuses:

        limits += (
            " At least one cross-evidence comparison remains "
            "insufficient because the required comparable "
            "metadata was not available or was not reliable "
            "enough for that comparison."
        )

    return [
        (
            "What was examined",
            examined,
        ),
        (
            "Key finding",
            key_finding,
        ),
        (
            "What this means",
            meaning,
        ),
        (
            "What cannot be concluded",
            limits,
        ),
    ]


def _safe_text(value):
    if value is None:
        return "-"

    if isinstance(value, bool):
        return "True" if value else "False"

    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.6g}"

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            sort_keys=True,
            default=str,
        )

    return str(value).rstrip("\x00")


def _humanize(name):
    return (
        str(name)
        .replace("check_", "")
        .replace("_", " ")
        .strip()
        .title()
    )


def _page_number(canvas, doc):
    canvas.saveState()

    canvas.setFont(
        "Helvetica",
        8,
    )

    canvas.setFillColor(
        colors.HexColor("#64748B")
    )

    canvas.drawRightString(
        A4[0] - 18 * mm,
        12 * mm,
        f"Page {doc.page}",
    )

    canvas.restoreState()


def _paragraph(value, style):
    return Paragraph(
        escape(
            _safe_text(value)
        ),
        style,
    )


def _make_table(
    rows,
    body_style,
    widths=None,
):
    safe_rows = []

    for row in rows:
        safe_rows.append(
            [
                _paragraph(
                    cell,
                    body_style,
                )
                for cell in row
            ]
        )

    table = Table(
        safe_rows,
        colWidths=widths,
        repeatRows=1,
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor(
                        "#CBD5E1"
                    ),
                ),
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#F1F5F9"
                    ),
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
            ]
        )
    )

    return table


def _resolve_artifact(
    case_dir,
    value,
):
    if not value:
        return None

    candidate = Path(
        str(value)
    )

    if candidate.is_absolute():
        return candidate

    project_candidate = (
        PROJECT_ROOT
        / candidate
    ).resolve()

    if project_candidate.exists():
        return project_candidate

    case_candidate = (
        case_dir
        / candidate
    ).resolve()

    if case_candidate.exists():
        return case_candidate

    return project_candidate


def _normalized_telemetry_path(
    case_dir,
    item,
):
    analysis = item.get(
        "analysis",
        {},
    )

    artifacts = analysis.get(
        "artifacts",
        {},
    )

    for key in [
        "normalized_telemetry_csv",
        "normalized_csv",
        "telemetry_normalized_csv",
        "normalized",
    ]:
        value = artifacts.get(key)

        if value:
            resolved = _resolve_artifact(
                case_dir,
                value,
            )

            if (
                resolved
                and resolved.exists()
            ):
                return resolved

    return None


def _prepare_timeline(df):
    timeline = df.copy()

    if "timestamp" in timeline.columns:

        numeric_time = pd.to_numeric(
            timeline["timestamp"],
            errors="coerce",
        )

        if (
            len(timeline) > 0
            and numeric_time.notna().sum()
            >= len(timeline) * 0.8
        ):
            valid = numeric_time.dropna()

            if not valid.empty:
                timeline[
                    "_report_x"
                ] = (
                    numeric_time
                    - valid.iloc[0]
                )

                return (
                    timeline,
                    "Elapsed source time",
                )

        parsed = pd.to_datetime(
            timeline["timestamp"],
            errors="coerce",
        )

        valid = parsed.dropna()

        if not valid.empty:
            timeline[
                "_report_x"
            ] = (
                parsed
                - valid.iloc[0]
            ).dt.total_seconds()

            return (
                timeline,
                "Elapsed time (s)",
            )

    if "source_row" in timeline.columns:
        timeline[
            "_report_x"
        ] = pd.to_numeric(
            timeline["source_row"],
            errors="coerce",
        )

        return (
            timeline,
            "Sample",
        )

    timeline[
        "_report_x"
    ] = range(
        len(timeline)
    )

    return (
        timeline,
        "Sample",
    )


def _downsample(df, limit=5000):
    if len(df) <= limit:
        return df

    step = max(
        math.ceil(
            len(df) / limit
        ),
        1,
    )

    return df.iloc[::step]


# ---------------------------------------------------------
# CAPABILITY-BASED CHARTS
# ---------------------------------------------------------

def _generate_evidence_charts(
    case_dir,
    item,
):
    evidence_id = item.get(
        "evidence_id",
        "evidence",
    )

    normalized_path = (
        _normalized_telemetry_path(
            case_dir,
            item,
        )
    )

    if (
        normalized_path is None
        or not normalized_path.exists()
    ):
        return {}

    df = pd.read_csv(
        normalized_path
    )

    report_dir = (
        case_dir
        / "report"
        / "figures"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        evidence_id,
    )

    charts = {}

    # -----------------------------------------------------
    # GPS
    # -----------------------------------------------------

    if {
        "latitude",
        "longitude",
    }.issubset(df.columns):

        gps = df[
            [
                "latitude",
                "longitude",
            ]
        ].copy()

        gps[
            "latitude"
        ] = pd.to_numeric(
            gps["latitude"],
            errors="coerce",
        )

        gps[
            "longitude"
        ] = pd.to_numeric(
            gps["longitude"],
            errors="coerce",
        )

        gps = gps.dropna()

        gps = gps[
            (
                gps["latitude"] != 0
            )
            |
            (
                gps["longitude"] != 0
            )
        ]

        if not gps.empty:

            gps = _downsample(
                gps
            )

            output = (
                report_dir
                / f"{safe_id}_flight_path.png"
            )

            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            ax.scatter(
                gps["longitude"],
                gps["latitude"],
                s=6,
            )

            ax.set_title(
                f"{evidence_id} - GPS Flight Path"
            )

            ax.set_xlabel(
                "Longitude"
            )

            ax.set_ylabel(
                "Latitude"
            )

            ax.grid(
                True,
                alpha=0.25,
            )

            fig.tight_layout()

            fig.savefig(
                output,
                dpi=170,
                bbox_inches="tight",
            )

            plt.close(fig)

            charts["gps"] = output

    # -----------------------------------------------------
    # TELEMETRY SERIES
    # -----------------------------------------------------

    timeline, x_label = (
        _prepare_timeline(df)
    )

    metric_definitions = [
        (
            "altitude_m",
            "altitude",
            "Altitude",
            "Altitude (m)",
        ),
        (
            "horizontal_speed_ms",
            "horizontal_speed",
            "Horizontal Speed",
            "Horizontal speed (m/s)",
        ),
        (
            "vertical_speed_ms",
            "vertical_speed",
            "Vertical Speed",
            "Vertical speed (m/s)",
        ),
        (
            "rssi",
            "rssi",
            "RSSI",
            "RSSI",
        ),
        (
            "latency",
            "latency",
            "Latency",
            "Latency",
        ),
        (
            "battery",
            "battery",
            "Battery",
            "Battery",
        ),
        (
            "packets",
            "packets",
            "Packets",
            "Packets",
        ),
    ]

    for (
        column,
        key,
        title,
        y_label,
    ) in metric_definitions:

        if column not in timeline.columns:
            continue

        plot_df = timeline[
            [
                "_report_x",
                column,
            ]
        ].copy()

        plot_df[
            column
        ] = pd.to_numeric(
            plot_df[column],
            errors="coerce",
        )

        plot_df[
            "_report_x"
        ] = pd.to_numeric(
            plot_df["_report_x"],
            errors="coerce",
        )

        plot_df = (
            plot_df
            .dropna()
        )

        if plot_df.empty:
            continue

        plot_df = _downsample(
            plot_df
        )

        output = (
            report_dir
            / f"{safe_id}_{key}.png"
        )

        fig, ax = plt.subplots(
            figsize=(8, 4.3)
        )

        ax.plot(
            plot_df["_report_x"],
            plot_df[column],
        )

        ax.set_title(
            f"{evidence_id} - {title}"
        )

        ax.set_xlabel(
            x_label
        )

        ax.set_ylabel(
            y_label
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        fig.tight_layout()

        fig.savefig(
            output,
            dpi=170,
            bbox_inches="tight",
        )

        plt.close(fig)

        charts[key] = output

    return charts


# ---------------------------------------------------------
# REPORT GENERATOR
# ---------------------------------------------------------

def generate_case_report(case_dir):
    """
    Generate a capability-based forensic examination report.

    The report consumes only:
    - standardized EvidenceAnalysis records
    - deterministic checks
    - verified AI examiner output

    Dataset labels and experiment ground truth are never read.
    """

    case_dir = Path(
        case_dir
    )

    if not case_dir.is_absolute():
        case_dir = (
            PROJECT_ROOT
            / case_dir
        ).resolve()

    manifest_path = (
        case_dir
        / "evidence_manifest.json"
    )

    agent_report_path = (
        case_dir
        / "analysis"
        / "agent_report.txt"
    )

    verification_path = (
        case_dir
        / "analysis"
        / "citation_verification.json"
    )

    required = [manifest_path]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Report inputs are missing:\n"
            + "\n".join(missing)
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )


    # AVERA MEMORY EVIDENCE RE-EXAMINATION GUARD
    if manifest.get("memory_analysis_requires_reexamination"):
        raise RuntimeError(
            "Final report withheld: extracted memory evidence "
            "was added after the previous examination. "
            "Re-run the examiner, update the derived findings, "
            "and verify citations before generating a new PDF."
        )

    ai_info = manifest.get("ai_examiner", {})
    ai_status = ai_info.get("status", "legacy")

    verification = {}
    agent_report = ""
    include_verified_ai = False

    if ai_status in {"verified", "legacy"}:
        if not (
            agent_report_path.exists()
            and verification_path.exists()
        ):
            raise FileNotFoundError(
                "Verified AI report inputs are missing."
            )

        verification = json.loads(
            verification_path.read_text(encoding="utf-8")
        )

        if verification.get("all_valid") is not True:
            raise RuntimeError(
                "AI citation verification did not pass."
            )

        agent_report = agent_report_path.read_text(
            encoding="utf-8"
        )
        include_verified_ai = True

    elif ai_status not in {
        "disabled", "unavailable", "review"
    }:
        raise RuntimeError("Unknown AI examination status.")

    citation_status = (
        "PASS" if include_verified_ai
        else "REVIEW REQUIRED" if ai_status == "review"
        else "NOT APPLICABLE"
    )

    evidence_items = manifest.get(
        "evidence_items",
        [],
    )

    if not evidence_items:
        raise ValueError(
            "No evidence items are present "
            "in the case manifest."
        )

    recovered_items = [
        item
        for item in evidence_items
        if (
            item.get(
                "analysis",
                {},
            ).get(
                "status"
            )
            in {
                "recovered",
                "partial",
            }
        )
    ]

    if not recovered_items:
        raise ValueError(
            "No recovered evidence is "
            "available for the report."
        )

    examiner_value = manifest.get(
        "examiner",
        manifest.get(
            "examiner_name",
            "Drone Forensic Examiner",
        ),
    )

    if not isinstance(
        examiner_value,
        str,
    ):
        examiner_value = (
            manifest.get(
                "examiner_name",
                "Drone Forensic Examiner",
            )
        )

    # -----------------------------------------------------
    # OUTPUT
    # -----------------------------------------------------

    report_dir = (
        case_dir
        / "report"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_pdf = (
        report_dir
        / "Forensic_Examination_Report.pdf"
    )

    # -----------------------------------------------------
    # STYLES
    # -----------------------------------------------------

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=27,
        alignment=TA_CENTER,
        textColor=colors.HexColor(
            "#0F172A"
        ),
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor(
            "#64748B"
        ),
        spaceAfter=18,
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor(
            "#1D4ED8"
        ),
        spaceBefore=12,
        spaceAfter=8,
    )

    subheading_style = ParagraphStyle(
        "SubHeading",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor(
            "#334155"
        ),
        spaceBefore=9,
        spaceAfter=5,
    )

    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor(
            "#1E293B"
        ),
        spaceAfter=5,
    )

    note_style = ParagraphStyle(
        "Note",
        parent=body_style,
        fontSize=8.3,
        leading=11.5,
        textColor=colors.HexColor(
            "#64748B"
        ),
    )

    # -----------------------------------------------------
    # DOCUMENT
    # -----------------------------------------------------

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="AVERA Forensic Examination Report",
        author=str(
            examiner_value
        ),
    )

    story = []

    story.append(
        Paragraph(
            "AVERA Forensic Examination Report",
            title_style,
        )
    )

    story.append(
        Paragraph(
            "Evidence-grounded automated examination",
            subtitle_style,
        )
    )

    overview_rows = [
        [
            "Field",
            "Value",
        ],
        [
            "Case ID",
            manifest.get(
                "case_id",
                "-",
            ),
        ],
        [
            "Case name",
            manifest.get(
                "case_name",
                "-",
            ),
        ],
        [
            "Examiner",
            examiner_value,
        ],
        [
            "Evidence items",
            len(evidence_items),
        ],
        [
            "Recovered items",
            len(recovered_items),
        ],
        [
            "Created UTC",
            manifest.get(
                "created_at_utc",
                "-",
            ),
        ],
    ]

    story.append(
        _make_table(
            overview_rows,
            body_style,
            widths=[
                42 * mm,
                120 * mm,
            ],
        )
    )

    story.append(
        Spacer(
            1,
            7 * mm,
        )
    )

    story.append(
        Paragraph(
            (
                "This report is assembled from capabilities "
                "actually recovered from the supplied evidence. "
                "Sections that are unsupported by the evidence "
                "are omitted. Passing deterministic checks does "
                "not by itself establish authenticity or prove "
                "that evidence is unaltered."
            ),
            note_style,
        )
    )

    story.append(
        Spacer(
            1,
            5 * mm,
        )
    )

    story.append(
        Paragraph(
            "Executive Summary",
            heading_style,
        )
    )

    executive_summary = (
        _build_executive_summary(
            manifest,
            evidence_items,
        )
    )

    for label, summary_text in executive_summary:

        story.append(
            Paragraph(
                "<b>"
                + escape(label)
                + ":</b> "
                + escape(summary_text),
                body_style,
            )
        )

        story.append(
            Spacer(
                1,
                1.5 * mm,
            )
        )

    story.append(
        PageBreak()
    )


    # -----------------------------------------------------
    # EXAMINER-PROVIDED DRONE AND OWNERSHIP INFORMATION
    # -----------------------------------------------------
    from core.case_management import load_custody_events

    profile_path = case_dir / "case_profile.json"
    case_profile = {}

    if profile_path.exists():
        case_profile = json.loads(
            profile_path.read_text(encoding="utf-8")
        )

    drone_profile = case_profile.get("drone") or {}
    ownership_claim = case_profile.get("ownership_claim") or {}

    if not isinstance(drone_profile, dict):
        drone_profile = {}
    if not isinstance(ownership_claim, dict):
        ownership_claim = {}

    def display_value(value):
        if value is None or value == "":
            return "Not provided"
        return str(value)

    story.append(
        Paragraph(
            "Drone and Ownership Information",
            heading_style,
        )
    )

    profile_rows = [
        ["Field", "Examiner-provided information"],
        ["Manufacturer", display_value(drone_profile.get("manufacturer"))],
        ["Model", display_value(drone_profile.get("model"))],
        ["Claimed aircraft serial", display_value(
            drone_profile.get("claimed_serial_number")
        )],
        ["Ownership claim status", display_value(
            case_profile.get("ownership_status")
        )],
        ["Claimed owner", display_value(
            ownership_claim.get("claimed_owner")
        )],
        ["Claim source", display_value(
            ownership_claim.get("source")
        )],
        ["Claim notes", display_value(
            ownership_claim.get("notes")
        )],
    ]

    story.append(
        _make_table(
            profile_rows,
            body_style,
            widths=[42 * mm, 120 * mm],
        )
    )

    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            "These details were provided by the examiner and "
            "are not independently verified forensic findings.",
            note_style,
        )
    )

    story.append(Spacer(1, 6 * mm))

    # -----------------------------------------------------
    # RECOVERED OWNERSHIP EVIDENCE AND CLAIM COMPARISON
    # -----------------------------------------------------
    story.append(
        Paragraph(
            "Ownership Evidence Assessment",
            heading_style,
        )
    )

    recovered_ownership = manifest.get("ownership_evidence") or {}
    comparison = manifest.get("ownership_claim_comparison") or {}

    story.append(
        Paragraph(
            "Recovered evidence status: "
            + escape(str(recovered_ownership.get("status", "NOT ASSESSED"))),
            body_style,
        )
    )

    story.append(
        Paragraph(
            escape(str(recovered_ownership.get(
                "summary",
                "No ownership assessment was available."
            ))),
            body_style,
        )
    )

    story.append(Spacer(1, 3 * mm))

    story.append(
        Paragraph(
            "Claim comparison: "
            + escape(str(comparison.get("status", "NOT PERFORMED"))),
            body_style,
        )
    )

    story.append(
        Paragraph(
            escape(str(comparison.get(
                "summary",
                "No ownership claim comparison was available."
            ))),
            body_style,
        )
    )

    for label, key in (
        ("Matching identifiers", "matches"),
        ("Potentially conflicting identifiers", "conflicts"),
    ):
        findings = comparison.get(key) or []

        story.append(
            Paragraph(
                escape(label) + ": " + str(len(findings)),
                body_style,
            )
        )

        for finding in findings:
            if not isinstance(finding, dict):
                continue

            description = (
                "Evidence ID: "
                + str(finding.get("evidence_id", "Unknown"))
                + " | Field: "
                + str(finding.get("field", "Unknown"))
                + " | Claimed: "
                + str(finding.get("claimed_value", "Unknown"))
                + " | Recovered: "
                + str(finding.get("recovered_value", "Unknown"))
            )

            story.append(
                Paragraph(
                    escape(description),
                    body_style,
                )
            )

    story.append(Spacer(1, 3 * mm))

    story.append(
        Paragraph(
            "A matching aircraft identifier may corroborate "
            "a device association but does not establish legal "
            "ownership. Conflicting identifiers require further "
            "device-association examination.",
            note_style,
        )
    )

    story.append(Spacer(1, 6 * mm))

    # -----------------------------------------------------
    story.append(PageBreak())

    section_number = 1

    # -----------------------------------------------------

    # AVERA MEMORY EXAMINATION REPORT SECTION
    memory_record_path = case_dir / "memory_examination.json"

    if memory_record_path.is_file():
        memory_record = json.loads(
            memory_record_path.read_text(encoding="utf-8")
        )

        memory_inventories = memory_record.get("inventories", {})
        memory_extractions = memory_record.get("extractions", [])

        story.append(
            Paragraph(
                "Internal &amp; External Memory Examination",
                heading_style,
            )
        )

        story.append(
            Paragraph(
                "This section documents read-only filesystem "
                "inventory and selective extraction of allocated "
                "files from forensic storage images. Source-image "
                "hashes are local SHA-256 integrity baselines and "
                "do not independently establish acquisition authenticity.",
                styles["Normal"],
            )
        )

        for memory_type in ("Internal", "External"):
            result = memory_inventories.get(memory_type)
            if not isinstance(result, dict):
                continue

            image_name = Path(str(result.get("image", ""))).name
            image_hash = str(result.get("image_sha256", "Not available"))
            offsets = result.get("filesystem_offsets_bytes", [])
            artifacts = result.get("artifacts", [])
            truncated = bool(result.get("truncated", False))

            story.append(
                Paragraph(
                    escape(memory_type) + " Memory Image",
                    heading_style,
                )
            )

            details = [
                ("Source image", image_name),
                ("SHA-256", image_hash),
                ("Filesystem offsets (bytes)", str(offsets)),
                ("Allocated files inventoried", str(len(artifacts))),
                ("Inventory truncated", "Yes" if truncated else "No"),
            ]

            for label, value in details:
                story.append(
                    Paragraph(
                        "<b>" + escape(label) + ":</b> "
                        + escape(str(value)),
                        styles["Normal"],
                    )
                )

        if memory_extractions:
            story.append(
                Paragraph(
                    "Extracted Memory Artifacts",
                    heading_style,
                )
            )

            for index, record in enumerate(memory_extractions, 1):
                source = str(record.get("source_path", "Unknown"))
                output = Path(
                    str(record.get("output_path", ""))
                ).name

                story.append(
                    Paragraph(
                        "<b>" + str(index) + ". "
                        + escape(str(record.get("memory_type", "Unknown")))
                        + ":</b> "
                        + escape(source),
                        styles["Normal"],
                    )
                )

                story.append(
                    Paragraph(
                        "Extracted file: " + escape(output)
                        + " | Size: "
                        + escape(str(record.get("size", "Unknown")))
                        + " bytes",
                        styles["Normal"],
                    )
                )

                story.append(
                    Paragraph(
                        "Extracted SHA-256: "
                        + escape(str(record.get("sha256", "Not available"))),
                        styles["Normal"],
                    )
                )

        story.append(
            Paragraph(
                "<b>Examination limitations:</b> "
                "Allocated files only. No deleted-file recovery, "
                "unallocated-space carving, or guaranteed interpretation "
                "of encrypted or proprietary filesystems. "
                "Extraction alone does not establish that an artifact "
                "has been decoded, analyzed, or independently validated.",
                styles["Normal"],
            )
        )

        story.append(PageBreak())

    # EVIDENCE INVENTORY
    # -----------------------------------------------------

    story.append(
        Paragraph(
            f"{section_number}. Evidence Provenance and Inventory",
            heading_style,
        )
    )

    inventory_rows = [
        [
            "ID",
            "File",
            "Format",
            "Status",
            "Hash",
        ]
    ]

    for item in evidence_items:

        analysis = item.get(
            "analysis",
            {},
        )

        hash_match = item.get(
            "hash_match"
        )

        if hash_match is True:
            hash_status = "MATCH"
        elif hash_match is False:
            hash_status = "MISMATCH"
        else:
            hash_status = "RECORDED"

        inventory_rows.append(
            [
                item.get(
                    "evidence_id",
                    "-",
                ),
                (
                    item.get(
                        "original_filename"
                    )
                    or analysis.get(
                        "source_file",
                        "-",
                    )
                ),
                (
                    analysis.get(
                        "evidence_format"
                    )
                    or item.get(
                        "evidence_format",
                        "-",
                    )
                ),
                analysis.get(
                    "status",
                    item.get(
                        "status",
                        "-",
                    ),
                ),
                hash_status,
            ]
        )

    story.append(
        _make_table(
            inventory_rows,
            body_style,
            widths=[
                16 * mm,
                61 * mm,
                32 * mm,
                28 * mm,
                25 * mm,
            ],
        )
    )

    section_number += 1

    # -----------------------------------------------------
    # EACH EVIDENCE ITEM
    # -----------------------------------------------------

    for item in recovered_items:

        analysis = item.get(
            "analysis",
            {},
        )

        evidence_id = item.get(
            "evidence_id",
            analysis.get(
                "evidence_id",
                "Evidence",
            ),
        )

        extracted = analysis.get(
            "extracted",
            {},
        )

        checks = analysis.get(
            "checks",
            {},
        )

        capabilities = set(
            analysis.get(
                "capabilities",
                [],
            )
        )

        integrity = analysis.get(
            "integrity",
            {},
        )

        story.append(
            Paragraph(
                (
                    f"{section_number}. "
                    f"Evidence Item {escape(str(evidence_id))}"
                ),
                heading_style,
            )
        )

        item_rows = [
            [
                "Field",
                "Value",
            ],
            [
                "Source file",
                (
                    item.get(
                        "original_filename"
                    )
                    or analysis.get(
                        "source_file",
                        "-",
                    )
                ),
            ],
            [
                "Evidence class",
                analysis.get(
                    "evidence_class",
                    "-",
                ),
            ],
            [
                "Evidence format",
                analysis.get(
                    "evidence_format",
                    "-",
                ),
            ],
            [
                "Processing status",
                analysis.get(
                    "status",
                    "-",
                ),
            ],
            [
                "Capabilities",
                ", ".join(
                    sorted(
                        capabilities
                    )
                )
                if capabilities
                else "-",
            ],
            [
                "Size",
                (
                    item.get(
                        "size_bytes"
                    )
                    or integrity.get(
                        "size_bytes"
                    )
                    or "-"
                ),
            ],
            [
                "SHA-256",
                (
                    item.get(
                        "sha256_saved"
                    )
                    or integrity.get(
                        "sha256"
                    )
                    or "-"
                ),
            ],
        ]

        story.append(
            _make_table(
                item_rows,
                body_style,
                widths=[
                    42 * mm,
                    120 * mm,
                ],
            )
        )

        # ---------------------------------------------
        # IMAGE METADATA
        # ---------------------------------------------

        if (
            analysis.get("evidence_class") == "image"
            or "image_metadata" in capabilities
        ):

            story.append(
                Paragraph(
                    "Image Metadata",
                    subheading_style,
                )
            )

            image_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            image_fields = [
                (
                    "width_px",
                    "Width (px)",
                ),
                (
                    "height_px",
                    "Height (px)",
                ),
                (
                    "image_mode",
                    "Image mode",
                ),
                (
                    "detected_image_format",
                    "Detected format",
                ),
                (
                    "exif_present",
                    "EXIF present",
                ),
                (
                    "exif_tag_count",
                    "EXIF tag count",
                ),
                (
                    "camera_make",
                    "Camera make",
                ),
                (
                    "camera_model",
                    "Camera model",
                ),
                (
                    "software",
                    "Software",
                ),
                (
                    "capture_time_raw",
                    "Capture time",
                ),
                (
                    "offset_time_original",
                    "Capture time offset",
                ),
                (
                    "orientation",
                    "Orientation",
                ),
                (
                    "focal_length_mm",
                    "Focal length (mm)",
                ),
                (
                    "gps_present",
                    "GPS metadata present",
                ),
            ]

            for key, label in image_fields:

                if key in extracted:

                    image_rows.append(
                        [
                            label,
                            extracted.get(key),
                        ]
                    )

            if len(image_rows) > 1:

                story.append(
                    _make_table(
                        image_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # TELEMETRY
        # ---------------------------------------------

        if "telemetry" in capabilities:


            telemetry_keys = [
                "total_rows",
                "valid_timestamp_rows",
                "duration_s",
                "time_start",
                "time_end",
                "duplicate_timestamp_rows",
                "backwards_timestamp_rows",
            ]

            telemetry_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in telemetry_keys:
                if key in extracted:
                    telemetry_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(
                telemetry_rows
            ) > 1:
                heading = Paragraph(
                    "Telemetry Summary", subheading_style
                )
                heading.keepWithNext = True
                story.append(heading)

                story.append(
                    _make_table(
                        telemetry_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # GPS
        # ---------------------------------------------

        if "gps" in capabilities:


            gps_keys = [
                "valid_gps_rows",
                "latitude_min",
                "latitude_max",
                "longitude_min",
                "longitude_max",
            ]

            gps_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in gps_keys:
                if key in extracted:
                    gps_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(gps_rows) > 1:
                heading = Paragraph(
                    "GPS Evidence", subheading_style
                )
                heading.keepWithNext = True
                story.append(heading)
                story.append(
                    _make_table(
                        gps_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # ALTITUDE
        # ---------------------------------------------

        if "altitude" in capabilities:

            altitude_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in [
                "min_altitude_m",
                "max_altitude_m",
            ]:
                if key in extracted:
                    altitude_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(
                altitude_rows
            ) > 1:

                story.append(
                    Paragraph(
                        "Altitude Evidence",
                        subheading_style,
                    )
                )

                story.append(
                    _make_table(
                        altitude_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # SPEED
        # ---------------------------------------------

        if "speed" in capabilities:

            speed_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in [
                "max_horizontal_speed_ms",
                "max_vertical_speed_ms",
            ]:
                if key in extracted:
                    speed_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(speed_rows) > 1:

                story.append(
                    Paragraph(
                        "Speed Evidence",
                        subheading_style,
                    )
                )

                story.append(
                    _make_table(
                        speed_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # COMMUNICATION TELEMETRY
        # ---------------------------------------------

        if (
            "communication_telemetry"
            in capabilities
        ):

            communication_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in [
                "rssi_min",
                "rssi_max",
                "rssi_mean",
                "latency_min",
                "latency_max",
                "latency_mean",
                "packets_min",
                "packets_max",
                "packets_mean",
            ]:
                if key in extracted:
                    communication_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(
                communication_rows
            ) > 1:

                story.append(
                    Paragraph(
                        "Communication Telemetry",
                        subheading_style,
                    )
                )

                story.append(
                    _make_table(
                        communication_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # BATTERY
        # ---------------------------------------------

        if "battery" in capabilities:

            battery_rows = [
                [
                    "Metric",
                    "Value",
                ]
            ]

            for key in [
                "battery_min",
                "battery_max",
                "battery_mean",
            ]:
                if key in extracted:
                    battery_rows.append(
                        [
                            _humanize(key),
                            extracted.get(key),
                        ]
                    )

            if len(
                battery_rows
            ) > 1:

                story.append(
                    Paragraph(
                        "Battery Telemetry",
                        subheading_style,
                    )
                )

                story.append(
                    _make_table(
                        battery_rows,
                        body_style,
                        widths=[
                            72 * mm,
                            90 * mm,
                        ],
                    )
                )

        # ---------------------------------------------
        # FLIGHT STATES
        # ---------------------------------------------

        if (
            "flight_state"
            in capabilities
            and "flight_state_counts"
            in extracted
        ):

            story.append(
                Paragraph(
                    "Flight States",
                    subheading_style,
                )
            )

            story.append(
                Paragraph(
                    escape(
                        _safe_text(
                            extracted.get(
                                "flight_state_counts"
                            )
                        )
                    ),
                    body_style,
                )
            )

        # ---------------------------------------------
        # DETERMINISTIC CHECKS
        # ---------------------------------------------

        story.append(
            Paragraph(
                "Deterministic Checks",
                subheading_style,
            )
        )

        check_rows = [
            [
                "Check",
                "Result",
            ]
        ]

        for key, value in checks.items():
            check_rows.append(
                [
                    _humanize(key),
                    value,
                ]
            )

        if len(check_rows) > 1:

            story.append(
                _make_table(
                    check_rows,
                    body_style,
                    widths=[
                        105 * mm,
                        57 * mm,
                    ],
                )
            )

        else:

            story.append(
                Paragraph(
                    (
                        "No separate general checks were "
                        "recorded for this evidence item. Applicable tamper assessments are reported separately."
                    ),
                    note_style,
                )
            )

        # ---------------------------------------------
        # TAMPERING ASSESSMENT
        # ---------------------------------------------

        tamper_assessment = extracted.get(
            "tamper_assessment"
        )

        if tamper_assessment:

            assessment_messages = {
                "NO_DETERMINISTIC_TAMPER_INDICATORS": (
                    "No deterministic tamper indicators were "
                    "detected in this evidence item."
                ),

                "ANOMALY_DETECTED": (
                    "Isolated telemetry anomalies were detected, "
                    "but no sustained deterministic indicators of "
                    "manipulation were established."
                ),

                "SUSPICIOUS": (
                    "Sustained deterministic inconsistency was "
                    "detected and warrants further forensic examination."
                ),

                "STRONGLY_SUSPICIOUS": (
                    "Multiple sustained deterministic inconsistencies "
                    "were identified across independent evidence families."
                ),

                "INSUFFICIENT": (
                    "Available evidence was insufficient to perform "
                    "the deterministic tampering assessment."
                ),
            }

            assessment_labels = {
                "NO_DETERMINISTIC_TAMPER_INDICATORS":
                    "NO DETERMINISTIC TAMPER INDICATORS",

                "ANOMALY_DETECTED":
                    "ANOMALY DETECTED",

                "SUSPICIOUS":
                    "SUSPICIOUS",

                "STRONGLY_SUSPICIOUS":
                    "STRONGLY SUSPICIOUS",

                "INSUFFICIENT":
                    "INSUFFICIENT",
            }

            tamper_assessment = str(
                tamper_assessment
            )

            display_assessment = (
                assessment_labels.get(
                    tamper_assessment,
                    tamper_assessment.replace(
                        "_",
                        " ",
                    ),
                )
            )

            story.append(
                Paragraph(
                    "Tampering Assessment",
                    subheading_style,
                )
            )

            story.append(
                Paragraph(
                    (
                        "<b>"
                        + escape(
                            display_assessment
                        )
                        + "</b>"
                    ),
                    body_style,
                )
            )

            story.append(
                Paragraph(
                    escape(
                        assessment_messages.get(
                            tamper_assessment,
                            (
                                "AVERA produced a deterministic "
                                "tampering assessment for this "
                                "evidence item."
                            ),
                        )
                    ),
                    body_style,
                )
            )

            applicable_rules = extracted.get(
                "tamper_applicable_rule_count"
            )

            flagged_rules = extracted.get(
                "tamper_flagged_rule_count"
            )

            high_families = extracted.get(
                "tamper_high_severity_families",
                [],
            )

            if isinstance(
                high_families,
                str,
            ):
                try:
                    high_families = json.loads(
                        high_families
                    )
                except Exception:
                    high_families = []

            if not isinstance(
                high_families,
                (list, tuple),
            ):
                high_families = []

            tamper_rows = [
                [
                    "Measure",
                    "Value",
                ],
                [
                    "Applicable rules",
                    (
                        int(applicable_rules)
                        if applicable_rules
                        is not None
                        else "—"
                    ),
                ],
                [
                    "Flagged rules",
                    (
                        int(flagged_rules)
                        if flagged_rules
                        is not None
                        else "—"
                    ),
                ],
                [
                    "Persistent high-severity families",
                    len(high_families),
                ],
            ]

            method_version = extracted.get(
                "tamper_method_version"
            )

            if method_version:
                tamper_rows.append(
                    [
                        "Method",
                        str(method_version).replace(
                            "DroneTrace", "AVERA"
                        ),
                    ]
                )

            story.append(
                _make_table(
                    tamper_rows,
                    body_style,
                    widths=[
                        90 * mm,
                        72 * mm,
                    ],
                )
            )

            tamper_findings = extracted.get(
                "tamper_findings",
                [],
            )

            if isinstance(
                tamper_findings,
                str,
            ):
                try:
                    tamper_findings = json.loads(
                        tamper_findings
                    )
                except Exception:
                    tamper_findings = []

            if tamper_findings:

                story.append(
                    Paragraph(
                        "Flagged Tamper Findings",
                        subheading_style,
                    )
                )

                for finding in tamper_findings:

                    if not isinstance(
                        finding,
                        dict,
                    ):
                        continue

                    rule_id = finding.get(
                        "rule_id",
                        "Finding",
                    )

                    severity = finding.get(
                        "severity",
                        "unknown",
                    )

                    summary = finding.get(
                        "summary",
                        "",
                    )

                    finding_text = (
                        "• "
                        + str(rule_id)
                        + " — "
                        + str(severity).upper()
                    )

                    if summary:
                        finding_text += (
                            ": "
                            + str(summary)
                        )

                    story.append(
                        Paragraph(
                            escape(
                                finding_text
                            ),
                            body_style,
                        )
                    )


        # ---------------------------------------------
        # COMMUNICATION SECURITY ASSESSMENT
        # ---------------------------------------------

        communication_assessment = extracted.get(
            "communication_assessment"
        )

        if communication_assessment:

            communication_messages = {

                "NO_DETERMINISTIC_COMMUNICATION_ANOMALY": (
                    "No deterministic communication anomalies "
                    "were detected in the examined UAV-ground "
                    "telemetry."
                ),

                "ANOMALY_DETECTED": (
                    "Communication anomalies were detected. "
                    "These findings identify unusual telemetry "
                    "behavior but do not by themselves establish "
                    "a specific attack vector or malicious intent."
                ),

                "SUSPICIOUS": (
                    "Multiple or higher-confidence communication "
                    "inconsistencies were identified and warrant "
                    "further forensic examination. This assessment "
                    "does not by itself prove a specific attack."
                ),

                "INSUFFICIENT": (
                    "Available evidence was insufficient to perform "
                    "the deterministic communication assessment."
                ),
            }

            communication_labels = {

                "NO_DETERMINISTIC_COMMUNICATION_ANOMALY":
                    "NO DETERMINISTIC COMMUNICATION ANOMALY",

                "ANOMALY_DETECTED":
                    "ANOMALY DETECTED",

                "SUSPICIOUS":
                    "SUSPICIOUS",

                "INSUFFICIENT":
                    "INSUFFICIENT",
            }

            communication_assessment = str(
                communication_assessment
            )

            display_assessment = (
                communication_labels.get(
                    communication_assessment,
                    communication_assessment.replace(
                        "_",
                        " ",
                    ),
                )
            )

            story.append(
                Paragraph(
                    "Communication Security Assessment",
                    subheading_style,
                )
            )

            story.append(
                Paragraph(
                    (
                        "<b>"
                        + escape(
                            display_assessment
                        )
                        + "</b>"
                    ),
                    body_style,
                )
            )

            story.append(
                Paragraph(
                    escape(
                        communication_messages.get(
                            communication_assessment,
                            (
                                "AVERA produced a deterministic "
                                "communication assessment for this "
                                "evidence item."
                            ),
                        )
                    ),
                    body_style,
                )
            )

            analysis_rows = extracted.get(
                "communication_analysis_rows"
            )

            anomaly_rows = extracted.get(
                "communication_anomaly_row_count"
            )

            anomaly_fraction = extracted.get(
                "communication_anomaly_row_fraction"
            )

            event_count = extracted.get(
                "communication_event_count"
            )

            suspicious_events = extracted.get(
                "communication_suspicious_event_count"
            )

            hidden_loaded = extracted.get(
                "communication_hidden_values_loaded"
            )

            if hidden_loaded is False:
                blinding_status = (
                    "PASS - hidden ground-truth values excluded"
                )

            elif hidden_loaded is True:
                blinding_status = (
                    "FAIL - hidden values were loaded"
                )

            else:
                blinding_status = "Unknown"

            if anomaly_fraction is not None:
                try:
                    anomaly_fraction_display = (
                        f"{float(anomaly_fraction):.2%}"
                    )
                except Exception:
                    anomaly_fraction_display = str(
                        anomaly_fraction
                    )
            else:
                anomaly_fraction_display = "—"

            communication_rows = [
                [
                    "Measure",
                    "Value",
                ],
                [
                    "Analyzed rows",
                    (
                        int(analysis_rows)
                        if analysis_rows is not None
                        else "—"
                    ),
                ],
                [
                    "Anomaly rows",
                    (
                        int(anomaly_rows)
                        if anomaly_rows is not None
                        else "—"
                    ),
                ],
                [
                    "Anomaly fraction",
                    anomaly_fraction_display,
                ],
                [
                    "Detected events",
                    (
                        int(event_count)
                        if event_count is not None
                        else "—"
                    ),
                ],
                [
                    "Suspicious events",
                    (
                        int(suspicious_events)
                        if suspicious_events is not None
                        else "—"
                    ),
                ],
                [
                    "Ground-truth blinding",
                    blinding_status,
                ],
            ]

            story.append(
                _make_table(
                    communication_rows,
                    body_style,
                    widths=[
                        90 * mm,
                        72 * mm,
                    ],
                )
            )

            rule_counts = extracted.get(
                "communication_rule_counts",
                {},
            )

            if isinstance(
                rule_counts,
                str,
            ):
                try:
                    rule_counts = json.loads(
                        rule_counts
                    )
                except Exception:
                    rule_counts = {}

            if not isinstance(
                rule_counts,
                dict,
            ):
                rule_counts = {}

            if rule_counts:

                rule_labels = {
                    "flag_comm_time_backwards":
                        "Backwards timestamps",

                    "flag_comm_time_large_gap":
                        "Large time gaps",

                    "flag_comm_latency_spike":
                        "Latency spikes",

                    "flag_comm_packet_burst":
                        "Packet bursts",

                    "flag_comm_rssi_discontinuity":
                        "RSSI discontinuities",

                    "flag_comm_gps_jump":
                        "GPS discontinuities",

                    "flag_comm_replay_pattern":
                        "Replay-like repeated sequences",
                }

                story.append(
                    Paragraph(
                        "Communication Rule Findings",
                        subheading_style,
                    )
                )

                rule_rows = [
                    [
                        "Finding",
                        "Flagged rows",
                    ]
                ]

                for rule_id, label in rule_labels.items():

                    rule_rows.append(
                        [
                            label,
                            int(
                                rule_counts.get(
                                    rule_id,
                                    0,
                                )
                                or 0
                            ),
                        ]
                    )

                story.append(
                    _make_table(
                        rule_rows,
                        body_style,
                        widths=[
                            110 * mm,
                            52 * mm,
                        ],
                    )
                )

            thresholds = extracted.get(
                "communication_thresholds",
                {},
            )

            if isinstance(
                thresholds,
                str,
            ):
                try:
                    thresholds = json.loads(
                        thresholds
                    )
                except Exception:
                    thresholds = {}

            if not isinstance(
                thresholds,
                dict,
            ):
                thresholds = {}

            threshold_fields = [
                (
                    "gps_jump_threshold_m",
                    "GPS discontinuity threshold",
                    "m",
                ),
                (
                    "latency_upper_threshold",
                    "Latency upper threshold",
                    "",
                ),
                (
                    "packets_upper_threshold",
                    "Packet-count upper threshold",
                    "",
                ),
                (
                    "rssi_jump_threshold",
                    "RSSI discontinuity threshold",
                    "",
                ),
                (
                    "replay_max_lag",
                    "Replay maximum lag",
                    "",
                ),
                (
                    "replay_min_run",
                    "Replay minimum run",
                    "",
                ),
            ]

            threshold_rows = [
                [
                    "Threshold",
                    "Value",
                ]
            ]

            for (
                field_name,
                label,
                unit,
            ) in threshold_fields:

                if field_name not in thresholds:
                    continue

                value = thresholds.get(
                    field_name
                )

                if isinstance(
                    value,
                    float,
                ):
                    value = round(
                        value,
                        4,
                    )

                display_value = str(
                    value
                )

                if unit:
                    display_value += (
                        " "
                        + unit
                    )

                threshold_rows.append(
                    [
                        label,
                        display_value,
                    ]
                )

            if len(
                threshold_rows
            ) > 1:

                story.append(
                    Paragraph(
                        "Communication Decision Thresholds",
                        subheading_style,
                    )
                )

                story.append(
                    _make_table(
                        threshold_rows,
                        body_style,
                        widths=[
                            110 * mm,
                            52 * mm,
                        ],
                    )
                )

            story.append(
                Paragraph(
                    (
                        "Ground-truth experiment values were "
                        "excluded from the deterministic "
                        "communication analysis. Communication "
                        "anomalies and suspicious indicators do "
                        "not independently establish malicious "
                        "intent, actor identity, or a specific "
                        "attack mechanism."
                    ),
                    body_style,
                )
            )


        # ---------------------------------------------
        # WARNINGS / LIMITATIONS
        # ---------------------------------------------

        warnings = analysis.get(
            "warnings",
            [],
        )

        limitations = analysis.get(
            "limitations",
            [],
        )

        if warnings:

            story.append(
                Paragraph(
                    "Warnings",
                    subheading_style,
                )
            )

            for warning in warnings:
                story.append(
                    Paragraph(
                        "• "
                        + escape(
                            str(warning)
                        ),
                        body_style,
                    )
                )

        if limitations:

            story.append(
                Paragraph(
                    "Limitations",
                    subheading_style,
                )
            )

            for limitation in limitations:
                story.append(
                    Paragraph(
                        "• "
                        + escape(
                            str(limitation)
                        ),
                        body_style,
                    )
                )

        # ---------------------------------------------
        # FIGURES
        # ---------------------------------------------

        chart_paths = (
            _generate_evidence_charts(
                case_dir,
                item,
            )
        )

        chart_order = [
            (
                "gps",
                "GPS Flight Path",
            ),
            (
                "altitude",
                "Altitude Timeline",
            ),
            (
                "horizontal_speed",
                "Horizontal Speed Timeline",
            ),
            (
                "vertical_speed",
                "Vertical Speed Timeline",
            ),
            (
                "rssi",
                "RSSI Timeline",
            ),
            (
                "latency",
                "Latency Timeline",
            ),
            (
                "battery",
                "Battery Timeline",
            ),
            (
                "packets",
                "Packet Timeline",
            ),
        ]

        for (
            chart_key,
            chart_title,
        ) in chart_order:

            chart_path = (
                chart_paths.get(
                    chart_key
                )
            )

            if (
                chart_path
                and chart_path.exists()
            ):

                story.append(
                    Spacer(
                        1,
                        4 * mm,
                    )
                )

                story.append(
                    Paragraph(
                        chart_title,
                        subheading_style,
                    )
                )

                story.append(
                    Image(
                        str(chart_path),
                        width=162 * mm,
                        height=92 * mm,
                    )
                )

        section_number += 1

        story.append(
            Spacer(
                1,
                4 * mm,
            )
        )

    # -----------------------------------------------------
    # CROSS-EVIDENCE CORRELATION
    # -----------------------------------------------------

    if len(
        recovered_items
    ) > 1:

        story.append(
            Paragraph(
                (
                    f"{section_number}. "
                    "Cross-Evidence Correlation"
                ),
                heading_style,
            )
        )

        correlations = manifest.get(
            "correlations",
            [],
        )

        if correlations:

            correlation_rows = [
                [
                    "Finding",
                    "Status",
                    "Summary",
                ]
            ]

            for finding in correlations:

                correlation_rows.append(
                    [
                        finding.get(
                            "finding_id",
                            "-",
                        ),
                        finding.get(
                            "status",
                            "-",
                        ),
                        finding.get(
                            "summary",
                            "-",
                        ),
                    ]
                )

            story.append(
                _make_table(
                    correlation_rows,
                    body_style,
                    widths=[
                        32 * mm,
                        32 * mm,
                        98 * mm,
                    ],
                )
            )

        else:

            story.append(
                Paragraph(
                    (
                        "Multiple evidence items were recovered, "
                        "but no deterministic cross-evidence "
                        "correlation finding was produced for "
                        "this examination."
                    ),
                    note_style,
                )
            )

        section_number += 1

    # -----------------------------------------------------
    # AI EXAMINER
    # -----------------------------------------------------

    if include_verified_ai:
        story.append(
            PageBreak()
        )

        story.append(
            Paragraph(
                (
                    f"{section_number}. "
                    "Evidence-Grounded AI Examiner Finding"
                ),
                heading_style,
            )
        )

        story.append(
            Paragraph(
                (
                    "The AI examiner interprets the standardized evidence, "
                    "deterministic findings, and available cross-evidence "
                    "correlations produced for this case. It does not replace "
                    "the deterministic forensic engines and must remain "
                    "grounded in cited case evidence."
                ),
                note_style,
            )
        )

        story.append(
            Spacer(
                1,
                3 * mm,
            )
        )

        _append_agent_markdown(
            story,
            agent_report,
            body_style,
            subheading_style,
        )

        section_number += 1

        # -----------------------------------------------------
        # CITATION VERIFICATION
        # -----------------------------------------------------

        story.append(
            Paragraph(
                (
                    f"{section_number}. "
                    "Citation Verification"
                ),
                heading_style,
            )
        )

        verification_rows = [
            [
                "Measure",
                "Result",
            ],
            [
                "Citations checked",
                verification.get(
                    "citation_count",
                    0,
                ),
            ],
            [
                "Existing citations",
                (
                    f"{verification.get('existence_valid_count', 0)}"
                    f"/{verification.get('citation_count', 0)}"
                ),
            ],
            [
                "Values checked",
                verification.get(
                    "value_checked_count",
                    0,
                ),
            ],
            [
                "Matching values",
                (
                    f"{verification.get('value_match_count', 0)}"
                    f"/{verification.get('value_checked_count', 0)}"
                ),
            ],
            [
                "Overall verification",
                (
                    "PASS"
                    if verification.get(
                        "all_valid"
                    )
                    else "REVIEW REQUIRED"
                ),
            ],
        ]

        story.append(
            _make_table(
                verification_rows,
                body_style,
                widths=[
                    82 * mm,
                    80 * mm,
                ],
            )
        )

        story.append(
            Spacer(
                1,
                6 * mm,
            )
        )

        story.append(
            Paragraph(
                (
                    "Citation verification confirms that cited "
                    "evidence fields exist and that literal numeric "
                    "or Boolean values that could be checked matched "
                    "the stored examiner input. This verification "
                    "does not independently prove that every "
                    "interpretive conclusion is forensically valid."
                ),
                note_style,
            )
        )

        section_number += 1

    else:
        story.append(PageBreak())
        story.append(
            Paragraph(
                f"{section_number}. Examination Mode",
                heading_style,
            )
        )

        notices = {
            "disabled": (
                "Deterministic examination only. "
                "AI examination was not requested."
            ),
            "unavailable": (
                "AI examination was unavailable. "
                "The report contains deterministic findings only."
            ),
            "review": (
                "AI citation verification requires review. "
                "Unverified AI findings are excluded."
            ),
        }

        story.append(
            Paragraph(
                notices[ai_status],
                body_style,
            )
        )
        story.append(
            Paragraph(
                "AI citation verification: " + citation_status,
                note_style,
            )
        )
        section_number += 1

    # Always include a deterministic investigative assessment; AI is optional.
    from agents.report_assessment import assessment_sections
    from agents.predictive_assessment import load_assessment, NOTICE
    story.append(PageBreak())
    story.append(Paragraph(f"{section_number}. Flight Behavior and Investigative Assessment", heading_style))
    story.append(_paragraph("Behavioral reconstruction from recovered summaries and available normalized telemetry. Hypotheses require examiner review.", note_style))
    for heading, entries in assessment_sections(manifest, lambda item: pd.read_csv(path) if (path := _normalized_telemetry_path(case_dir, item)) else None):
        story.append(_paragraph(heading, subheading_style))
        for entry in entries:
            story.append(_paragraph(entry, body_style))
    try:
        predictive = load_assessment(case_dir)
    except Exception:
        predictive = None
    if predictive:
        story.append(_paragraph("Supplementary AI assessment", subheading_style))
        story.append(_paragraph(NOTICE, note_style))
        for line in predictive["answer"].splitlines():
            if line.strip():
                story.append(_paragraph(line, body_style))
    else:
        story.append(_paragraph("No current citation-checked AI assessment is available. Generate it in Investigator AI after examination; missing, stale or rejected assessments are excluded.", note_style))
    section_number += 1

    # -----------------------------------------------------
    # LIMITATIONS AND SCOPE
    # -----------------------------------------------------

    story.append(
        Spacer(
            1,
            6 * mm,
        )
    )

    story.append(
        Paragraph(
            f"{section_number}. Limitations and Scope",
            heading_style,
        )
    )

    final_limitations = [
        (
            "This report reflects only the evidence and capabilities "
            "successfully recovered during this examination. Missing "
            "or unsupported evidence is not inferred."
        ),
        (
            "A passing deterministic check does not establish that "
            "an artifact is authentic or unaltered."
        ),
        (
            "Recorded hash consistency demonstrates consistency of "
            "the saved evidence copy from the point at which the hash "
            "was recorded; it does not independently prove that the "
            "original artifact was authentic before acquisition."
        ),
        (
            "An anomaly or suspicious deterministic result does not "
            "by itself establish malicious intent, actor identity, "
            "or deliberate evidence manipulation."
        ),
        (
            "An INSUFFICIENT cross-evidence finding means the available "
            "fields cannot support that comparison. It is not evidence "
            "of agreement or conflict."
        ),
        (
            "Citation verification confirms that cited fields exist "
            "and that checkable literal values match the stored "
            "examiner evidence. It does not independently prove that "
            "every narrative inference is forensically sufficient."
        ),
    ]

    for limitation in final_limitations:
        story.append(
            Paragraph(
                "• " + escape(limitation),
                body_style,
            )
        )

    section_number += 1

    # -----------------------------------------------------
    # REPRODUCIBILITY ARTIFACTS
    # -----------------------------------------------------

    story.append(
        PageBreak()
    )

    story.append(
        Paragraph(
            f"{section_number}. Reproducibility Artifacts",
            heading_style,
        )
    )

    case_path = Path(case_dir)

    artifact_candidates = [
        (
            "Evidence manifest",
            case_path / "evidence_manifest.json",
        ),
        (
            "Examiner features",
            case_path / "analysis" / "examiner_features.csv",
        ),
        (
            "Examiner results",
            case_path / "analysis" / "examiner_results.csv",
        ),
        (
            "AI examiner finding",
            case_path / "analysis" / "agent_report.txt",
        ),
        (
            "Citation verification",
            case_path / "analysis" / "citation_verification.json",
        ),
    ]

    artifact_rows = [
        [
            "Artifact",
            "Location",
        ]
    ]

    try:
        pdf_display_path = str(
            output_pdf.relative_to(
                PROJECT_ROOT
            )
        )
    except ValueError:
        pdf_display_path = str(
            output_pdf
        )

    artifact_rows.append(
        [
            "PDF report",
            pdf_display_path,
        ]
    )

    for label, artifact_path in artifact_candidates:

        if not include_verified_ai and label in {
            "AI examiner finding",
            "Citation verification",
        }:
            continue

        if not artifact_path.exists():
            continue

        try:
            display_path = str(
                artifact_path.relative_to(
                    PROJECT_ROOT
                )
            )
        except ValueError:
            display_path = str(
                artifact_path
            )

        artifact_rows.append(
            [
                label,
                display_path,
            ]
        )

    story.append(
        _make_table(
            artifact_rows,
            body_style,
            widths=[
                52 * mm,
                110 * mm,
            ],
        )
    )

    # -----------------------------------------------------
    # BUILD PDF
    # -----------------------------------------------------

    doc.build(
        story,
        onFirstPage=_page_number,
        onLaterPages=_page_number,
    )

    try:
        relative_path = (
            output_pdf.relative_to(
                PROJECT_ROOT
            )
        )

        report_path_value = str(
            relative_path
        )

    except ValueError:

        report_path_value = str(
            output_pdf
        )

    return {
        "status":
            "generated",

        "report_path":
            report_path_value,

        "report_filename":
            output_pdf.name,

        "size_bytes":
            output_pdf.stat().st_size,

        "evidence_count":
            len(evidence_items),

        "recovered_evidence_count":
            len(recovered_items),

        "citation_verification":
            citation_status,
    }
