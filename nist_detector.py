# DroneTrace NIST deterministic evidence analyser
# Version: 2
#
# Purpose:
# Analyse normalized NIST/VTO DJI telemetry using deterministic
# calculations only, then cross-check the results against a
# second independent parser output.
#
# NO LLM is used in this file.

from pathlib import Path
import hashlib
import json

import pandas as pd


# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path(
    "nist/DF063/derived/"
    "DF063_2018-06-19_153456_normalized.csv"
)

SUMMARY_FILE = Path(
    "nist/DF063/derived/"
    "DF063_2018-06-19_153456_raw.json"
)

OUTPUT_CSV = Path(
    "nist/DF063/derived/"
    "DF063_2018-06-19_153456_features.csv"
)

OUTPUT_JSON = Path(
    "nist/DF063/derived/"
    "DF063_2018-06-19_153456_features.json"
)

EVIDENCE_ID = "DF063_android_20180619_153456"


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    """Calculate SHA-256 for provenance."""

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def safe_float(value):
    """Convert a value to float safely."""

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value):
    """Convert a value to integer safely."""

    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def values_close(value_a, value_b, tolerance):
    """
    Deterministically test whether two numeric values agree
    within a predefined tolerance.
    """

    if value_a is None or value_b is None:
        return False

    return abs(float(value_a) - float(value_b)) <= tolerance


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    # --------------------------------------------------------
    # Confirm evidence files exist
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Normalized telemetry not found: {INPUT_FILE}"
        )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Parser summary not found: {SUMMARY_FILE}"
        )

    # --------------------------------------------------------
    # Load normalized telemetry
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    # --------------------------------------------------------
    # Load independent parser summary
    # --------------------------------------------------------

    with open(SUMMARY_FILE, "r") as f:
        summary_data = json.load(f)

    summary = summary_data.get("details", {})

    # --------------------------------------------------------
    # Normalize telemetry fields
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    numeric_columns = [
        "latitude",
        "longitude",
        "altitude_m",
        "velocity_x_ms",
        "velocity_y_ms",
        "velocity_z_ms",
        "horizontal_speed_ms",
        "heading_deg",
        "pitch_deg",
        "roll_deg",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # ========================================================
    # TIME ANALYSIS
    # ========================================================

    dt = df["timestamp"].diff().dt.total_seconds()

    positive_dt = dt[dt > 0]

    duplicate_timestamp_rows = int(
        (dt == 0).sum()
    )

    backwards_timestamp_rows = int(
        (dt < 0).sum()
    )

    if df["timestamp"].notna().any():

        start_time = df["timestamp"].min()
        end_time = df["timestamp"].max()

        duration_s = float(
            (end_time - start_time).total_seconds()
        )

    else:

        start_time = None
        end_time = None
        duration_s = None

    # ========================================================
    # GPS ANALYSIS
    # ========================================================

    valid_gps = (
        df["latitude"].notna()
        & df["longitude"].notna()
        & (df["latitude"] != 0)
        & (df["longitude"] != 0)
    )

    valid_gps_rows = int(valid_gps.sum())

    # ========================================================
    # FLIGHT STATE ANALYSIS
    # ========================================================

    state_counts = (
        df["flight_state"]
        .fillna("UNKNOWN")
        .value_counts()
        .to_dict()
    )

    # ========================================================
    # TELEMETRY FEATURES
    # ========================================================

    max_altitude = safe_float(
        df["altitude_m"].max()
    )

    max_horizontal_speed = safe_float(
        df["horizontal_speed_ms"].max()
    )

    max_vertical_speed = safe_float(
        df["velocity_z_ms"].abs().max()
    )

    # ========================================================
    # SECOND PARSER SUMMARY VALUES
    # ========================================================

    summary_record_count = safe_int(
        summary.get("recordLineCount")
    )

    summary_duration = safe_float(
        summary.get("totalTime")
    )

    summary_max_altitude = safe_float(
        summary.get("maxHeight")
    )

    summary_max_horizontal_speed = safe_float(
        summary.get("maxHorizontalSpeed")
    )

    summary_max_vertical_speed = safe_float(
        summary.get("maxVerticalSpeed")
    )

    # ========================================================
    # CROSS-PARSER VALIDATION
    # ========================================================

    check_summary_duration_match = values_close(
        duration_s,
        summary_duration,
        1.0
    )

    check_summary_altitude_match = values_close(
        max_altitude,
        summary_max_altitude,
        0.1
    )

    check_summary_horizontal_speed_match = values_close(
        max_horizontal_speed,
        summary_max_horizontal_speed,
        0.1
    )

    check_summary_vertical_speed_match = values_close(
        max_vertical_speed,
        summary_max_vertical_speed,
        0.1
    )

    if summary_record_count is not None:

        record_count_difference = (
            summary_record_count - len(df)
        )

    else:

        record_count_difference = None

    # ========================================================
    # FINAL DETERMINISTIC FEATURE RECORD
    # ========================================================

    features = {

        # ----------------------------------------------------
        # Evidence identity / provenance
        # ----------------------------------------------------

        "evidence_id":
            EVIDENCE_ID,

        "source_file":
            str(INPUT_FILE),

        "source_sha256":
            sha256_file(INPUT_FILE),

        "summary_file":
            str(SUMMARY_FILE),

        "summary_sha256":
            sha256_file(SUMMARY_FILE),

        # ----------------------------------------------------
        # Telemetry structure
        # ----------------------------------------------------

        "total_rows":
            int(len(df)),

        "valid_gps_rows":
            valid_gps_rows,

        # ----------------------------------------------------
        # Time
        # ----------------------------------------------------

        "start_time_utc":
            str(start_time)
            if start_time is not None
            else None,

        "end_time_utc":
            str(end_time)
            if end_time is not None
            else None,

        "duration_s":
            duration_s,

        "duplicate_timestamp_rows":
            duplicate_timestamp_rows,

        "backwards_timestamp_rows":
            backwards_timestamp_rows,

        "median_sample_interval_s": (
            float(positive_dt.median())
            if not positive_dt.empty
            else None
        ),

        "max_sample_gap_s": (
            float(positive_dt.max())
            if not positive_dt.empty
            else None
        ),

        # ----------------------------------------------------
        # Flight measurements
        # ----------------------------------------------------

        "max_altitude_m":
            max_altitude,

        "max_horizontal_speed_ms":
            max_horizontal_speed,

        "max_vertical_speed_ms":
            max_vertical_speed,

        "min_latitude":
            safe_float(df["latitude"].min()),

        "max_latitude":
            safe_float(df["latitude"].max()),

        "min_longitude":
            safe_float(df["longitude"].min()),

        "max_longitude":
            safe_float(df["longitude"].max()),

        "flight_state_counts":
            state_counts,

        # ----------------------------------------------------
        # Basic deterministic checks
        # ----------------------------------------------------

        "check_no_backwards_time":
            backwards_timestamp_rows == 0,

        "check_gps_available":
            valid_gps_rows > 0,

        "check_flight_activity_present":
            bool(
                (df["altitude_m"] > 0.5).any()
                or
                (df["horizontal_speed_ms"] > 0.5).any()
            ),

        # ----------------------------------------------------
        # Independent parser metadata
        # ----------------------------------------------------

        "summary_log_version":
            summary_data.get("version"),

        "summary_product_type":
            summary.get("productType"),

        "summary_aircraft_name":
            summary.get("aircraftName"),

        "summary_start_time":
            summary.get("startTime"),

        "summary_record_line_count":
            summary_record_count,

        "summary_duration_s":
            summary_duration,

        "summary_max_altitude_m":
            summary_max_altitude,

        "summary_max_horizontal_speed_ms":
            summary_max_horizontal_speed,

        "summary_max_vertical_speed_ms":
            summary_max_vertical_speed,

        # ----------------------------------------------------
        # Parser comparison
        # ----------------------------------------------------

        "record_count_difference":
            record_count_difference,

        "check_summary_duration_match":
            check_summary_duration_match,

        "check_summary_altitude_match":
            check_summary_altitude_match,

        "check_summary_horizontal_speed_match":
            check_summary_horizontal_speed_match,

        "check_summary_vertical_speed_match":
            check_summary_vertical_speed_match,
    }

    # ========================================================
    # WRITE OUTPUTS
    # ========================================================

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # JSON version
    with open(OUTPUT_JSON, "w") as f:

        json.dump(
            features,
            f,
            indent=2,
            default=str
        )

    # CSV version
    csv_features = features.copy()

    csv_features["flight_state_counts"] = json.dumps(
        state_counts
    )

    pd.DataFrame(
        [csv_features]
    ).to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # TERMINAL REPORT
    # ========================================================

    print()
    print("======================================")
    print("DRONETRACE NIST ANALYSIS")
    print("======================================")

    print()
    print("Evidence ID:")
    print(EVIDENCE_ID)

    print()
    print("=== TELEMETRY ===")
    print("Rows:", len(df))
    print("Valid GPS rows:", valid_gps_rows)
    print("Duration:", duration_s, "seconds")
    print("Max altitude:", max_altitude, "m")
    print(
        "Max horizontal speed:",
        max_horizontal_speed,
        "m/s"
    )
    print(
        "Max vertical speed:",
        max_vertical_speed,
        "m/s"
    )

    print()
    print("=== TIME CHECKS ===")
    print(
        "Duplicate timestamps:",
        duplicate_timestamp_rows
    )
    print(
        "Backwards timestamps:",
        backwards_timestamp_rows
    )

    print()
    print("=== FLIGHT STATES ===")

    for state, count in state_counts.items():
        print(f"{state}: {count}")

    print()
    print("=== CROSS-PARSER VALIDATION ===")

    print(
        "Telemetry rows:",
        len(df)
    )

    print(
        "Summary recordLineCount:",
        summary_record_count
    )

    print(
        "Record count difference:",
        record_count_difference
    )

    print(
        "Duration match:",
        check_summary_duration_match
    )

    print(
        "Altitude match:",
        check_summary_altitude_match
    )

    print(
        "Horizontal speed match:",
        check_summary_horizontal_speed_match
    )

    print(
        "Vertical speed match:",
        check_summary_vertical_speed_match
    )

    print()
    print("=== OUTPUT FILES ===")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)

    print()
    print("DroneTrace deterministic analysis complete.")


if __name__ == "__main__":
    main()
