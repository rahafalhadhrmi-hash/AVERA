from pathlib import Path
import hashlib

from core.examination_schema import EvidenceAnalysis
from analyzers.dji_pipeline import extract_dji_go4
from core.deterministic_pipeline import analyze_normalized_telemetry


def _sha256_file(path: Path) -> str:
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def process_dji_txt(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    # Hash the evidence before parsing.
    try:
        integrity = {
            "sha256": _sha256_file(evidence_path),
            "size_bytes": evidence_path.stat().st_size,
        }
    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="telemetry",
            evidence_format="DJI_TXT",
            status="failed",
            status_reason="Evidence integrity calculation failed.",
            error=str(exc),
        )

    try:
        # Every evidence item receives its own derived
        # workspace so one artifact can never overwrite
        # another artifact from the same case.
        evidence_derived_dir = (
            case_dir
            / "derived"
            / evidence_id
        )

        # Existing, already-tested AVERA parser.
        parser_output = extract_dji_go4(
            evidence_path,
            case_dir,
            derived_dir=evidence_derived_dir,
        )

        normalized_csv = parser_output["normalized_csv"]

        # Existing deterministic analysis.
        results = analyze_normalized_telemetry(
            normalized_csv,
            case_dir,
            derived_dir=evidence_derived_dir,
        )

        capabilities = []

        total_rows = results.get("total_rows", 0)
        valid_gps_rows = results.get("valid_gps_rows", 0)

        if total_rows > 0:
            capabilities.append("telemetry")
            capabilities.append("timestamps")

        if valid_gps_rows > 0:
            capabilities.append("gps")

        if results.get("max_altitude_m") is not None:
            capabilities.append("altitude")

        if (
            results.get("max_horizontal_speed_ms") is not None
            or results.get("max_vertical_speed_ms") is not None
        ):
            capabilities.append("speed")

        if results.get("flight_state_counts"):
            capabilities.append("flight_state")

        limitations = []

        if valid_gps_rows == 0:
            limitations.append(
                "No valid GPS telemetry was recovered; "
                "flight-path analysis is unavailable."
            )

        checks = {
            key: value
            for key, value in results.items()
            if key.startswith("check_")
        }

        extracted = {
            key: value
            for key, value in results.items()
            if not key.startswith("check_")
            and key not in {
                "results_json",
                "results_csv",
            }
        }

        artifacts = {}

        if parser_output.get("raw_csv"):
            artifacts["raw_telemetry_csv"] = str(
                parser_output["raw_csv"]
            )

        if parser_output.get("normalized_csv"):
            artifacts["normalized_telemetry_csv"] = str(
                parser_output["normalized_csv"]
            )

        if results.get("results_json"):
            artifacts["deterministic_results_json"] = str(
                results["results_json"]
            )

        if results.get("results_csv"):
            artifacts["deterministic_results_csv"] = str(
                results["results_csv"]
            )

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="telemetry",
            evidence_format="DJI_TXT",
            status="recovered",
            integrity=integrity,
            capabilities=capabilities,
            extracted=extracted,
            checks=checks,
            artifacts=artifacts,
            limitations=limitations,
            parser_name="djiparsetxt",
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="telemetry",
            evidence_format="DJI_TXT",
            status="failed",
            status_reason="DJI TXT processing failed.",
            integrity=integrity,
            error=str(exc),
            parser_name="djiparsetxt",
        )
