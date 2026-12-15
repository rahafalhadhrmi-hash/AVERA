"""Normalize DatCon DJI flight telemetry without modifying source evidence."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def normalize_datcon(source_csv, output_dir):
    source = Path(source_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    columns = {
        "Clock:offsetTime": "timestamp",
        "IMU_ATTI(0):Latitude": "latitude",
        "IMU_ATTI(0):Longitude": "longitude",
        "IMUCalcs(0):height:C": "altitude_m",
        "IMU_ATTI(0):relativeHeight:C": "datcon_relative_height_m",
        "GPS:heightMSL": "datcon_gps_height_msl_m",
        "IMU_ATTI(0):alti:D": "datcon_absolute_altitude_m",
        "IMU_ATTI(0):velN": "velocity_n_ms",
        "IMU_ATTI(0):velE": "velocity_e_ms",
        "IMU_ATTI(0):velD": "velocity_d_ms",
        "IMU_ATTI(0):yaw:C": "heading",
    }

    df = pd.read_csv(source, low_memory=False)

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing DatCon columns: {missing}")

    normalized = pd.DataFrame({
        "source_row": np.arange(len(df)),
    })

    for original, target in columns.items():
        normalized[target] = pd.to_numeric(
            df[original], errors="coerce"
        )

    # DatCon offsetTime is relative to the selected time-axis origin.
    # Negative offsets can be valid pre-flight recordings.
    normalized["horizontal_speed_ms"] = np.hypot(
        normalized["velocity_n_ms"],
        normalized["velocity_e_ms"],
    )

    # DatCon velD is positive downward (NED coordinate convention).
    normalized["velocity_z_ms"] = -normalized["velocity_d_ms"]

    normalized["flight_state"] = "UNKNOWN"

    valid_gps = (
        normalized["latitude"].between(-90, 90)
        & normalized["longitude"].between(-180, 180)
        & normalized["latitude"].notna()
        & normalized["longitude"].notna()
    )

    normalized.loc[
        ~valid_gps, ["latitude", "longitude"]
    ] = np.nan

    time_diff = normalized["timestamp"].diff()

    report = {
        "source_file": str(source),
        "source_sha256": digest.hexdigest(),
        "source_size_bytes": source.stat().st_size,
        "total_rows": int(len(df)),
        "valid_gps_rows": int(valid_gps.sum()),
        "valid_timestamp_rows": int(
            normalized["timestamp"].notna().sum()
        ),
        "backwards_timestamp_rows": int(
            (time_diff < 0).sum()
        ),
        "duplicate_consecutive_timestamp_rows": int(
            (time_diff == 0).sum()
        ),
        "time_semantics": "DatCon relative offset seconds",
        "altitude_semantics": (
            "Primary altitude is IMUCalcs(0):height:C; "
            "IMU-derived height, datum not independently verified"
        ),
        "primary_altitude_source": "IMUCalcs(0):height:C",
        "secondary_altitude_sources": [
            "IMU_ATTI(0):relativeHeight:C",
            "GPS:heightMSL",
        ],
        "vertical_velocity_semantics": "negative of recorded NED velD",
        "flight_state_semantics": "unknown",
        "limitations": [
            "DatCon is an external decoding step.",
            "Original DAT integrity must be tracked separately.",
            "Velocity units and coordinate conventions require validation.",
            "Normalized values are derived evidence, not original measurements.",
        ],
    }

    normalized_path = output / "telemetry_normalized.csv"
    report_path = output / "datcon_normalization_report.json"

    normalized.to_csv(normalized_path, index=False)
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return {
        "normalized_csv": str(normalized_path),
        "report_json": str(report_path),
        "report": report,
    }
