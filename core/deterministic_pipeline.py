from pathlib import Path
import json

import pandas as pd

from analyzers.tamper_assessment import assess_telemetry


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def analyze_normalized_telemetry(normalized_csv, case_dir, derived_dir=None, *, allow_numeric_time=False):
    """
    Run deterministic forensic checks on normalized DJI telemetry.

    This function does NOT use AI and does NOT read ground truth.
    """

    normalized_csv = Path(normalized_csv)
    case_dir = Path(case_dir)

    if not normalized_csv.is_absolute():
        normalized_csv = (PROJECT_ROOT / normalized_csv).resolve()

    if not case_dir.is_absolute():
        case_dir = (PROJECT_ROOT / case_dir).resolve()

    if not normalized_csv.exists():
        raise FileNotFoundError(
            f"Normalized telemetry not found: {normalized_csv}"
        )

    if derived_dir is None:
        derived_dir = case_dir / "derived"
    else:
        derived_dir = Path(derived_dir)

        if not derived_dir.is_absolute():
            derived_dir = (
                PROJECT_ROOT / derived_dir
            ).resolve()

    derived_dir.mkdir(parents=True, exist_ok=True)

    output_json = derived_dir / "deterministic_results.json"
    output_csv = derived_dir / "deterministic_results.csv"

    # -----------------------------------------------------
    # LOAD NORMALIZED TELEMETRY
    # -----------------------------------------------------

    df = pd.read_csv(normalized_csv)

    required = [
        "timestamp",
        "latitude",
        "longitude",
        "altitude_m",
        "horizontal_speed_ms",
        "velocity_z_ms",
        "flight_state",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Normalized telemetry is missing required columns: "
            + ", ".join(missing)
        )

    # -----------------------------------------------------
    # TIMESTAMP ANALYSIS
    # -----------------------------------------------------

    if allow_numeric_time:
        numeric = pd.to_numeric(df["timestamp"], errors="coerce")
        valid_times = numeric.dropna()
        duplicate_timestamp_rows = int(valid_times.duplicated().sum())
        time_diffs = valid_times.diff()
        backwards_timestamp_rows = int((time_diffs < 0).sum())
        positive_diffs = time_diffs[time_diffs > 0]
        median_sample_interval_s = (
            float(positive_diffs.median()) if not positive_diffs.empty else None
        )
        max_sample_gap_s = (
            float(positive_diffs.max()) if not positive_diffs.empty else None
        )
        time_start = float(valid_times.iloc[0]) if len(valid_times) else None
        time_end = float(valid_times.iloc[-1]) if len(valid_times) else None
    else:
        timestamps = pd.to_datetime(
            df["timestamp"], errors="coerce", utc=True, format="mixed"
        )
        valid_times = timestamps.dropna()
        duplicate_timestamp_rows = int(valid_times.duplicated().sum())
        time_diffs = valid_times.diff().dt.total_seconds()
        backwards_timestamp_rows = int((time_diffs < 0).sum())
        positive_diffs = time_diffs[time_diffs > 0]
        median_sample_interval_s = (
            float(positive_diffs.median()) if not positive_diffs.empty else None
        )
        max_sample_gap_s = (
            float(positive_diffs.max()) if not positive_diffs.empty else None
        )
        time_start = valid_times.min().isoformat() if len(valid_times) else None
        time_end = valid_times.max().isoformat() if len(valid_times) else None

    # -----------------------------------------------------
    # GPS ANALYSIS
    # -----------------------------------------------------

    latitude = pd.to_numeric(
        df["latitude"],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        df["longitude"],
        errors="coerce",
    )

    valid_gps = (
        latitude.notna()
        & longitude.notna()
        & (
            (latitude != 0)
            | (longitude != 0)
        )
    )

    valid_gps_rows = int(valid_gps.sum())

    if valid_gps_rows > 0:
        latitude_min = float(
            latitude[valid_gps].min()
        )

        latitude_max = float(
            latitude[valid_gps].max()
        )

        longitude_min = float(
            longitude[valid_gps].min()
        )

        longitude_max = float(
            longitude[valid_gps].max()
        )

    else:
        latitude_min = None
        latitude_max = None
        longitude_min = None
        longitude_max = None

    # -----------------------------------------------------
    # FLIGHT VALUES
    # -----------------------------------------------------

    altitude = pd.to_numeric(
        df["altitude_m"],
        errors="coerce",
    )

    horizontal_speed = pd.to_numeric(
        df["horizontal_speed_ms"],
        errors="coerce",
    )

    vertical_speed = pd.to_numeric(
        df["velocity_z_ms"],
        errors="coerce",
    )

    max_altitude_m = float(
        altitude.max()
    )

    max_horizontal_speed_ms = float(
        horizontal_speed.max()
    )

    max_vertical_speed_ms = float(
        vertical_speed.abs().max()
    )

    # -----------------------------------------------------
    # FLIGHT STATES
    # -----------------------------------------------------

    flight_states = (
        df["flight_state"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    flight_state_counts = {
        str(k): int(v)
        for k, v in flight_states.value_counts().to_dict().items()
    }

    # Flight activity is considered present when telemetry
    # contains evidence of movement or positive altitude.
    flight_activity_present = bool(
        (horizontal_speed.fillna(0) > 0).any()
        or (altitude.fillna(0) > 0).any()
    )

    # -----------------------------------------------------
    # DETERMINISTIC CHECKS
    # -----------------------------------------------------

    checks = {
        "check_no_backwards_time":
            backwards_timestamp_rows == 0,

        "check_gps_available":
            valid_gps_rows > 0,

        "check_flight_activity_present":
            flight_activity_present,
    }

    # -----------------------------------------------------
    # TAMPERING ASSESSMENT
    # -----------------------------------------------------
    #
    # This layer is deterministic.
    # It does NOT read experimental ground-truth labels.
    #
    # The AI examiner receives these findings later and
    # explains them; it does not create the forensic result.
    # -----------------------------------------------------

    tamper = assess_telemetry(
        df,
        allow_numeric_time=allow_numeric_time,
    )

    tamper_measurements = (
        tamper.get(
            "measurements",
            {},
        )
    )

    tamper_thresholds = (
        tamper.get(
            "thresholds",
            {},
        )
    )

    tamper_checks = (
        tamper.get(
            "checks",
            {},
        )
    )

    # -----------------------------------------------------
    # OUTPUT
    # -----------------------------------------------------

    results = {
        "total_rows": int(len(df)),
        "valid_gps_rows": valid_gps_rows,

        "duplicate_timestamp_rows":
            duplicate_timestamp_rows,

        "backwards_timestamp_rows":
            backwards_timestamp_rows,

        "median_sample_interval_s":
            median_sample_interval_s,

        "max_sample_gap_s":
            max_sample_gap_s,

        "time_start":
            time_start,

        "time_end":
            time_end,

        "latitude_min":
            latitude_min,

        "latitude_max":
            latitude_max,

        "longitude_min":
            longitude_min,

        "longitude_max":
            longitude_max,

        "max_altitude_m":
            max_altitude_m,

        "max_horizontal_speed_ms":
            max_horizontal_speed_ms,

        "max_vertical_speed_ms":
            max_vertical_speed_ms,

        "flight_state_counts":
            flight_state_counts,

        # Existing structural / recovery checks.
        **checks,

        # ---------------------------------------------
        # DroneTrace Tampering Assessment
        # ---------------------------------------------

        "tamper_assessment":
            tamper.get(
                "assessment"
            ),

        "tamper_method_version":
            tamper.get(
                "method_version"
            ),

        "tamper_applicable_rule_count":
            tamper.get(
                "applicable_rule_count",
                0,
            ),

        "tamper_flagged_rule_count":
            tamper.get(
                "flagged_rule_count",
                0,
            ),

        "tamper_applicable_rules":
            tamper.get(
                "applicable_rules",
                [],
            ),

        "tamper_flagged_rules":
            tamper.get(
                "flagged_rules",
                [],
            ),

        "tamper_families_flagged":
            tamper.get(
                "families_flagged",
                [],
            ),

        "tamper_high_severity_families":
            tamper.get(
                "high_severity_families",
                [],
            ),

        "tamper_findings":
            tamper.get(
                "findings",
                [],
            ),

        # Scalar evidence values are deliberately exposed
        # individually so the AI/citation layer can reference
        # exact deterministic measurements.
        **tamper_measurements,

        **tamper_thresholds,

        **tamper_checks,
    }

    output_json.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # Flatten nested structures for CSV output.
    csv_row = results.copy()

    for key in [
        "flight_state_counts",
        "tamper_applicable_rules",
        "tamper_flagged_rules",
        "tamper_families_flagged",
        "tamper_high_severity_families",
        "tamper_findings",
    ]:
        csv_row[key] = json.dumps(
            csv_row.get(
                key
            )
        )

    pd.DataFrame(
        [csv_row]
    ).to_csv(
        output_csv,
        index=False,
    )

    results["results_json"] = str(
        output_json.relative_to(PROJECT_ROOT)
    )

    results["results_csv"] = str(
        output_csv.relative_to(PROJECT_ROOT)
    )

    return results
