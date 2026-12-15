from pathlib import Path
from core.evidence_schema import EvidenceRecord


SUPPORTED_FORMATS = {
    ".txt": {
        "evidence_type": "flight_log",
        "evidence_format": "DJI_TXT",
        "parser_connected": True,
        "parser_name": "dji_pipeline",
    },

    ".dat": {
        "evidence_type": "flight_log",
        "evidence_format": "DJI_DAT",
        "parser_connected": False,
        "parser_name": None,
    },

    ".csv": {
        "evidence_type": "telemetry_dataset",
        "evidence_format": "CSV_TELEMETRY",
        "parser_connected": True,
        "parser_name": "csv_telemetry_adapter",
    },

    ".jpg": {
        "evidence_type": "image",
        "evidence_format": "JPEG_EXIF",
        "parser_connected": True,
        "parser_name": "jpeg_exif_adapter",
    },

    ".jpeg": {
        "evidence_type": "image",
        "evidence_format": "JPEG_EXIF",
        "parser_connected": True,
        "parser_name": "jpeg_exif_adapter",
    },

    ".db": {
        "evidence_type": "mobile_app",
        "evidence_format": "SQLITE_DB",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".sqlite": {
        "evidence_type": "mobile_app",
        "evidence_format": "SQLITE_DB",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".sqlite3": {
        "evidence_type": "mobile_app",
        "evidence_format": "SQLITE_DB",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".zip": {
        "evidence_type": "container",
        "evidence_format": "ZIP_ACQUISITION",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".e01": {
        "evidence_type": "forensic_image",
        "evidence_format": "EWF_E01",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".ex01": {
        "evidence_type": "forensic_image",
        "evidence_format": "EWF_E01",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".dd": {
        "evidence_type": "forensic_image",
        "evidence_format": "RAW_001",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".img": {
        "evidence_type": "forensic_image",
        "evidence_format": "RAW_001",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".raw": {
        "evidence_type": "forensic_image",
        "evidence_format": "RAW_001",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },

    ".001": {
        "evidence_type": "forensic_image",
        "evidence_format": "RAW_001",
        "parser_connected": True,
        "parser_name": "forensic_batch_adapter",
    },
}


def identify_evidence(filename: str, evidence_id: str = "E001") -> EvidenceRecord:
    extension = Path(filename).suffix.lower()
    config = SUPPORTED_FORMATS.get(extension)

    if config is None:
        return EvidenceRecord(
            evidence_id=evidence_id,
            original_filename=filename,
            extension=extension,
            evidence_type="unknown",
            evidence_format="UNKNOWN",
            status="unsupported",
            parser_connected=False,
        )

    if config.get("future_scope"):
        status = "future_scope"
    elif config["parser_connected"]:
        status = "ready"
    else:
        status = "recognized"

    return EvidenceRecord(
        evidence_id=evidence_id,
        original_filename=filename,
        extension=extension,
        evidence_type=config["evidence_type"],
        evidence_format=config["evidence_format"],
        status=status,
        parser_connected=config["parser_connected"],
        parser_name=config["parser_name"],
    )
