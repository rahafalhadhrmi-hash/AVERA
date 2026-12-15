"""Evidence-preserving integration of DatCon CSV telemetry into AVERA."""

from pathlib import Path
import csv
import json

from core.examination_schema import EvidenceAnalysis
from core.deterministic_pipeline import analyze_normalized_telemetry
from parsers.dji_datcon_adapter import normalize_datcon


DATCON_COLUMNS = {
    "Clock:offsetTime",
    "IMU_ATTI(0):Latitude",
    "IMU_ATTI(0):Longitude",
    "IMU_ATTI(0):velD",
    "IMUCalcs(0):height:C",
}


def is_datcon_csv(path):
    path = Path(path)
    if path.suffix.lower() != ".csv":
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            columns = set(next(csv.reader(stream)))
        return DATCON_COLUMNS.issubset(columns)
    except (OSError, UnicodeError, csv.Error, StopIteration):
        return False


def process_datcon_csv(evidence_path, case_dir, evidence_id="E001"):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)
    integrity = {}

    try:
        case_dir.mkdir(parents=True, exist_ok=True)

        result = normalize_datcon(
            evidence_path,
            case_dir / "datcon",
        )
        report = result["report"]
        integrity = {
            "sha256": report["source_sha256"],
            "size_bytes": report["source_size_bytes"],
        }

        deterministic = analyze_normalized_telemetry(
            normalized_csv=result["normalized_csv"],
            case_dir=case_dir,
            derived_dir=case_dir / "derived" / evidence_id,
            allow_numeric_time=True,
        )

        extracted = dict(report)
        extracted.update({
            key: value
            for key, value in deterministic.items()
            if key != "checks"
        })

        checks = deterministic.get("checks", {})
        if not isinstance(checks, dict):
            checks = {}

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format="DJI_DATCON_CSV",
            status="recovered",
            integrity=integrity,
            capabilities=[
                "timestamps",
                "gps",
                "altitude",
                "horizontal_speed",
                "tamper_assessment",
            ],
            extracted=extracted,
            checks=checks,
            artifacts={
                "normalized_telemetry_csv": result["normalized_csv"],
                "datcon_normalization_report": result["report_json"],
                "deterministic_results_json": str(
                    case_dir / "derived" / evidence_id
                    / "deterministic_results.json"
                ),
            },
            limitations=report["limitations"] + [
                "DatCon relative timestamps are not absolute UTC dates.",
                "The IMU altitude and vertical velocity may share "
                "an underlying estimation system.",
                "An observed time gap does not establish tampering.",
            ],
            parser_name="dji_datcon_adapter",
            parser_version="1.0",
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format="DJI_DATCON_CSV",
            status="failed",
            status_reason="DatCon examination failed.",
            integrity=integrity,
            parser_name="dji_datcon_adapter",
            error=str(exc),
        )
