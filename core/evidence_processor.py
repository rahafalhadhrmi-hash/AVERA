from pathlib import Path
import hashlib

from core.evidence_router import identify_evidence
from agents.evidence_triage import triage_evidence, save_triage_record
from core.examination_schema import EvidenceAnalysis
from parsers.dji_txt_adapter import process_dji_txt
from parsers.dji_dat_native_adapter import process_dji_dat
from parsers.csv_telemetry_adapter import process_csv_telemetry
from parsers.datcon_evidence_adapter import is_datcon_csv, process_datcon_csv
from parsers.uav_communication_adapter import (
    is_uav_ground_communication_csv,
    process_uav_ground_communication_csv,
)

from parsers.uav_nidd_adapter import (
    is_uav_nidd_csv,
    process_uav_nidd_csv,
)

from parsers.forensic_batch_adapter import (
    process_sqlite_db,
    process_zip_container,
    process_forensic_image,
)
from parsers.jpeg_exif_adapter import process_jpeg_exif


CLASS_MAP = {
    "flight_log": "telemetry",
    "telemetry_dataset": "telemetry",
    "image": "image",
    "mobile_app": "app_db",
    "container": "container",
    "forensic_image": "forensic_image",
    "unknown": "unknown",
}


def _hash_file(path: Path):
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return {
        "sha256": sha256.hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def process_evidence(
    evidence_path,
    case_dir,
    evidence_id="E001",
    *,
    triage_mode="off",
    triage_client=None,
):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    if not evidence_path.exists():
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="unknown",
            evidence_format="UNKNOWN",
            status="failed",
            status_reason="Evidence file does not exist.",
        )

    route = identify_evidence(
        evidence_path.name,
        evidence_id=evidence_id,
    )

    # Advisory AI stage. No parser selection, evidence bytes, or detector
    # thresholds can be changed by the model. Disabled by default.
    if triage_mode != "off":
        triage_record = triage_evidence(
            evidence_path, evidence_id, mode=triage_mode,
            client=triage_client,
        )
        save_triage_record(triage_record, case_dir, evidence_id)

    evidence_class = CLASS_MAP.get(
        route.evidence_type,
        "unknown",
    )

    # Connected parser
    if route.evidence_format == "DJI_DAT":
        return process_dji_dat(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format == "DJI_TXT":
        return process_dji_txt(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format == "CSV_TELEMETRY":

        # UAV-NIDD must be identified before the generic
        # communication and telemetry routes.
        if is_uav_nidd_csv(
            evidence_path
        ):
            return process_uav_nidd_csv(
                evidence_path=evidence_path,
                case_dir=case_dir,
                evidence_id=evidence_id,
            )

        if is_uav_ground_communication_csv(
            evidence_path
        ):
            return process_uav_ground_communication_csv(
                evidence_path=evidence_path,
                case_dir=case_dir,
                evidence_id=evidence_id,
            )

        if is_datcon_csv(evidence_path):
            return process_datcon_csv(
                evidence_path=evidence_path,
                case_dir=case_dir,
                evidence_id=evidence_id,
            )

        return process_csv_telemetry(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format == "JPEG_EXIF":
        return process_jpeg_exif(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format == "SQLITE_DB":
        return process_sqlite_db(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format == "ZIP_ACQUISITION":
        return process_zip_container(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )

    if route.evidence_format in {
        "EWF_E01",
        "RAW_001",
    }:
        return process_forensic_image(
            evidence_path=evidence_path,
            case_dir=case_dir,
            evidence_id=evidence_id,
        )


    # Preserve integrity even when a parser is not connected yet.
    try:
        integrity = _hash_file(evidence_path)
    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class=evidence_class,
            evidence_format=route.evidence_format,
            status="failed",
            status_reason="Evidence integrity calculation failed.",
            error=str(exc),
        )

    if route.status == "unsupported":
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="unknown",
            evidence_format="UNKNOWN",
            status="failed",
            status_reason="Unsupported evidence format.",
            integrity=integrity,
        )

    return EvidenceAnalysis(
        evidence_id=evidence_id,
        source_file=evidence_path.name,
        extension=evidence_path.suffix.lower(),
        evidence_class=evidence_class,
        evidence_format=route.evidence_format,
        status="failed",
        status_reason=(
            f"{route.evidence_format} was recognized, "
            "but its parser is not connected yet."
        ),
        integrity=integrity,
    )
