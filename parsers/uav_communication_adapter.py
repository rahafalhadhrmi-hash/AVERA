from pathlib import Path
import hashlib

import pandas as pd

from core.examination_schema import EvidenceAnalysis
from analyzers.communication_analyzer import analyze_communication_csv


COMMUNICATION_SIGNATURE = {
    "time",
    "rssi",
    "latency",
    "latitude",
    "longitude",
    "altitude",
    "battery",
    "packets",
}


def _sha256_file(path: Path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def is_uav_ground_communication_csv(
    evidence_path,
):
    """
    Detect communication telemetry using
    header names only.

    No row values or ground-truth labels
    are inspected here.
    """

    try:
        header = pd.read_csv(
            evidence_path,
            nrows=0,
        )
    except Exception:
        return False

    columns = {
        str(col).strip().lower()
        for col in header.columns
    }

    return COMMUNICATION_SIGNATURE.issubset(
        columns
    )


def process_uav_ground_communication_csv(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    integrity = {
        "sha256": _sha256_file(
            evidence_path
        ),
        "size_bytes":
            evidence_path.stat().st_size,
    }

    output_dir = (
        case_dir
        / "derived"
        / evidence_id
        / "communication"
    )

    try:
        result = analyze_communication_csv(
            evidence_path,
            output_dir,
        )

        summary = result["summary"]
        events = result["events"]

        if summary.get(
            "hidden_values_loaded_by_analyzer",
            True,
        ):
            raise RuntimeError(
                "Hidden values entered "
                "communication analysis."
            )

        rule_counts = (
            summary.get(
                "rule_counts",
                {},
            )
            or {}
        )

        anomaly_rows = int(
            summary.get(
                "anomaly_row_count",
                0,
            )
            or 0
        )

        event_count = int(
            summary.get(
                "event_count",
                0,
            )
            or 0
        )

        suspicious_events = 0

        assessment_column = None

        if "assessment" in events.columns:
            assessment_column = "assessment"

        elif (
            "communication_assessment"
            in events.columns
        ):
            assessment_column = (
                "communication_assessment"
            )

        if (
            not events.empty
            and assessment_column
        ):
            suspicious_events = int(
                (
                    events[
                        assessment_column
                    ]
                    .astype(str)
                    .str.upper()
                    == "SUSPICIOUS"
                ).sum()
            )

        if suspicious_events > 0:
            assessment = "SUSPICIOUS"

        elif anomaly_rows > 0:
            assessment = "ANOMALY_DETECTED"

        else:
            assessment = (
                "NO_DETERMINISTIC_"
                "COMMUNICATION_ANOMALY"
            )

        extracted = {
            "communication_assessment":
                assessment,

            "communication_analysis_rows":
                int(
                    summary.get(
                        "analysis_rows",
                        0,
                    )
                ),

            "communication_anomaly_row_count":
                anomaly_rows,

            "communication_anomaly_row_fraction":
                float(
                    summary.get(
                        "anomaly_row_fraction",
                        0.0,
                    )
                    or 0.0
                ),

            "communication_event_count":
                event_count,

            "communication_suspicious_event_count":
                suspicious_events,

            "communication_rule_counts":
                rule_counts,

            "communication_thresholds":
                summary.get(
                    "thresholds",
                    {},
                ),

            "communication_hidden_values_loaded":
                False,
        }

        checks = {
            "check_communication_analysis_available":
                True,

            "check_hidden_values_excluded":
                True,

            "check_source_hash_consistent":
                (
                    summary.get(
                        "source_sha256"
                    )
                    == integrity["sha256"]
                ),

            "check_no_communication_anomaly":
                anomaly_rows == 0,
        }

        artifacts = {
            "communication_summary_json":
                result["summary_path"],

            "communication_row_findings_csv":
                result["row_findings_path"],

            "communication_events_csv":
                result["events_path"],
        }

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format=(
                "UAV_GROUND_COMMUNICATION_CSV"
            ),
            status="recovered",
            integrity=integrity,
            capabilities=[
                "telemetry",
                "timestamps",
                "gps",
                "altitude",
                "battery",
                "communication_telemetry",
                "communication_security",
            ],
            extracted=extracted,
            checks=checks,
            artifacts=artifacts,
            limitations=[
                (
                    "Communication anomalies do not "
                    "by themselves establish a "
                    "specific attack vector, "
                    "malicious intent, or actor."
                ),
                (
                    "Ground-truth experiment values "
                    "are excluded from analysis and "
                    "examiner evidence."
                ),
            ],
            parser_name=(
                "DroneTrace Communication Analyzer v1"
            ),
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format=(
                "UAV_GROUND_COMMUNICATION_CSV"
            ),
            status="failed",
            status_reason=(
                "UAV ground communication "
                "analysis failed."
            ),
            integrity=integrity,
            error=str(exc),
            parser_name=(
                "DroneTrace Communication Analyzer v1"
            ),
        )
