from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DJIPARSETXT = (
    PROJECT_ROOT
    / "tools"
    / "djiparsetxt"
    / "djiparsetxt"
)


def extract_dji_go4(evidence_path, case_dir, derived_dir=None):
    """
    Extract and normalize telemetry from a DJI GO 4 flight-record file.

    Returns a dictionary containing extraction results and summary values.
    """

    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    # Convert project-relative paths to absolute paths.
    if not evidence_path.is_absolute():
        evidence_path = (PROJECT_ROOT / evidence_path).resolve()

    if not case_dir.is_absolute():
        case_dir = (PROJECT_ROOT / case_dir).resolve()

    if not evidence_path.exists():
        raise FileNotFoundError(
            f"Evidence file not found: {evidence_path}"
        )

    if not DJIPARSETXT.exists():
        raise FileNotFoundError(
            f"djiparsetxt not found: {DJIPARSETXT}"
        )

    if derived_dir is None:
        derived_dir = case_dir / "derived"
    else:
        derived_dir = Path(derived_dir)

        if not derived_dir.is_absolute():
            derived_dir = (
                PROJECT_ROOT
                / derived_dir
            ).resolve()

    derived_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = derived_dir / "telemetry_djiparsetxt.csv"
    normalized_csv = derived_dir / "telemetry_normalized.csv"
    parser_log = derived_dir / "djiparsetxt.log"

    # -----------------------------------------------------
    # RUN DJI PARSER
    # -----------------------------------------------------

    with raw_csv.open("wb") as output_file:
        result = subprocess.run(
            [
                str(DJIPARSETXT),
                str(evidence_path),
            ],
            stdout=output_file,
            stderr=subprocess.PIPE,
        )

    parser_messages = result.stderr.decode(
        "utf-8",
        errors="replace",
    )

    parser_log.write_text(
        parser_messages,
        encoding="utf-8",
    )

    if result.returncode != 0:
        raise RuntimeError(
            "djiparsetxt failed. "
            f"See parser log: {parser_log}"
        )

    # -----------------------------------------------------
    # READ PARSED TELEMETRY
    # -----------------------------------------------------

    raw = pd.read_csv(
        raw_csv,
        encoding="latin-1",
        low_memory=False,
    )

    required = [
        "CUSTOM.updateTime",
        "OSD.latitude",
        "OSD.longitude",
        "OSD.height",
        "OSD.xSpeed",
        "OSD.ySpeed",
        "OSD.zSpeed",
        "OSD.yaw",
        "OSD.pitch",
        "OSD.roll",
        "OSD.flycState",
    ]

    missing = [
        column
        for column in required
        if column not in raw.columns
    ]

    if missing:
        raise ValueError(
            "Required DJI telemetry columns are missing: "
            + ", ".join(missing)
        )

    # -----------------------------------------------------
    # NORMALIZE
    # -----------------------------------------------------

    normalized = pd.DataFrame()

    normalized["source_row"] = range(len(raw))

    normalized["timestamp"] = pd.to_datetime(
        raw["CUSTOM.updateTime"],
        errors="coerce",
    )

    numeric_mapping = {
        "latitude": "OSD.latitude",
        "longitude": "OSD.longitude",
        "altitude_m": "OSD.height",
        "velocity_x_ms": "OSD.xSpeed",
        "velocity_y_ms": "OSD.ySpeed",
        "velocity_z_ms": "OSD.zSpeed",
        "heading_deg": "OSD.yaw",
        "pitch_deg": "OSD.pitch",
        "roll_deg": "OSD.roll",
    }

    for output_name, source_name in numeric_mapping.items():
        normalized[output_name] = pd.to_numeric(
            raw[source_name],
            errors="coerce",
        )

    normalized["horizontal_speed_ms"] = np.sqrt(
        normalized["velocity_x_ms"] ** 2
        + normalized["velocity_y_ms"] ** 2
    )

    normalized["flight_state"] = (
        raw["OSD.flycState"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    normalized.to_csv(
        normalized_csv,
        index=False,
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    gps_valid = (
        normalized["latitude"].notna()
        & normalized["longitude"].notna()
        & (
            (normalized["latitude"] != 0)
            | (normalized["longitude"] != 0)
        )
    )

    valid_times = normalized["timestamp"].dropna()

    if len(valid_times) >= 2:
        start_time = valid_times.min()
        end_time = valid_times.max()

        duration_s = (
            end_time - start_time
        ).total_seconds()
    else:
        start_time = None
        end_time = None
        duration_s = None

    summary = {
        "parser": "djiparsetxt",
        "raw_rows": int(len(raw)),
        "normalized_rows": int(len(normalized)),
        "valid_gps_rows": int(gps_valid.sum()),
        "start_time": (
            start_time.isoformat()
            if start_time is not None
            else None
        ),
        "end_time": (
            end_time.isoformat()
            if end_time is not None
            else None
        ),
        "duration_s": (
            float(duration_s)
            if duration_s is not None
            else None
        ),
        "max_altitude_m": float(
            normalized["altitude_m"].max()
        ),
        "max_horizontal_speed_ms": float(
            normalized["horizontal_speed_ms"].max()
        ),
        "max_vertical_speed_ms": float(
            normalized["velocity_z_ms"]
            .abs()
            .max()
        ),
        "raw_csv": str(
            raw_csv.relative_to(PROJECT_ROOT)
        ),
        "normalized_csv": str(
            normalized_csv.relative_to(PROJECT_ROOT)
        ),
        "parser_log": str(
            parser_log.relative_to(PROJECT_ROOT)
        ),
    }

    return summary
