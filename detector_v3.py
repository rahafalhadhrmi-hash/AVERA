from pathlib import Path
import re
import numpy as np
import pandas as pd

DATASET = Path("drone_temparing_dataset_v2")

# Provisional deterministic forensic thresholds.
# We will evaluate these and document/tune them later.
MAX_GPS_SPEED = 25.0       # m/s
MAX_ACCEL = 20.0           # m/s²
MAX_CLIMB = 15.0           # m/s
MAX_SPEED_MISMATCH = 15.0  # m/s
MAX_GAP_RATIO = 10.0
SAME_TIME_JUMP = 5.0       # metres


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    return 2 * R * np.arcsin(np.sqrt(a))


def safe_max(series):
    x = pd.to_numeric(series, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)

    if x.notna().any():
        return float(x.max())

    return np.nan


def row_of_max(df, column):
    x = pd.to_numeric(df[column], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)

    if not x.notna().any():
        return np.nan

    idx = x.idxmax()
    return int(df.loc[idx, "row_idx"])


def analyse_case(file_path):
    case_dir = file_path.parent

    profile = file_path.parents[3].name
    replicate = file_path.parents[2].name
    case_folder = case_dir.name

    match = re.search(r"case_(\d+)", case_folder)
    case_number = match.group(1) if match else "unknown"

    rep_clean = replicate.replace("_", "")

    # IMPORTANT: safe ID does not reveal tamper type.
    evidence_id = f"{profile}_{rep_clean}_case{case_number}"

    df = pd.read_csv(file_path)
    df = df.reset_index().rename(columns={"index": "row_idx"})

    total_rows = len(df)

    # Mixed timestamp formats exist in this dataset.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
        format="mixed"
    )

    # Count but exclude clearly invalid/out-of-era timestamps.
    valid_year = df["timestamp"].dt.year >= 2000
    out_of_era_rows = int((~valid_year).sum())

    df = df[valid_year].copy()

    if len(df) < 2:
        return None, None, None

    # Time difference.
    df["dt_s"] = df["timestamp"].diff().dt.total_seconds()

    # GPS distance between sequential records.
    df["distance_m"] = haversine_m(
        df["latitude"].shift(),
        df["longitude"].shift(),
        df["latitude"],
        df["longitude"]
    )

    # GPS-derived speed only when time actually advances.
    df["gps_speed_m_s"] = np.where(
        df["dt_s"] > 0,
        df["distance_m"] / df["dt_s"],
        np.nan
    )

    # Same-timestamp movement is handled separately.
    same_time = df["dt_s"] == 0
    same_time_jump_m = safe_max(
        df.loc[same_time, "distance_m"]
    )

    # Time backwards.
    time_backwards = int((df["dt_s"] < 0).sum())

    # Typical and largest positive time gaps.
    positive_dt = df.loc[df["dt_s"] > 0, "dt_s"]

    median_dt = (
        float(positive_dt.median())
        if len(positive_dt)
        else np.nan
    )

    max_dt = (
        float(positive_dt.max())
        if len(positive_dt)
        else np.nan
    )

    if (
        pd.notna(median_dt)
        and median_dt > 0
        and pd.notna(max_dt)
    ):
        time_gap_ratio = max_dt / median_dt
    else:
        time_gap_ratio = np.nan

    # Maximum GPS-derived speed.
    max_gps_speed = safe_max(df["gps_speed_m_s"])
    max_gps_speed_row = row_of_max(df, "gps_speed_m_s")

    # Recorded-speed acceleration.
    recorded_speed = pd.to_numeric(
        df["speed"],
        errors="coerce"
    ).abs()

    df["recorded_accel"] = np.where(
        df["dt_s"] > 0,
        recorded_speed.diff().abs() / df["dt_s"],
        np.nan
    )

    max_accel = safe_max(df["recorded_accel"])
    max_accel_row = row_of_max(df, "recorded_accel")

    # Altitude climb/descent rate.
    altitude = pd.to_numeric(
        df["altitude"],
        errors="coerce"
    )

    df["climb_rate"] = np.where(
        df["dt_s"] > 0,
        altitude.diff().abs() / df["dt_s"],
        np.nan
    )

    # The dataset initializes altitude from 0 to its first valid
    # altitude reading at startup. This is sensor initialization,
    # not physical climbing, so exclude that one transition.
    nonzero_altitude = altitude[altitude != 0]

    if not nonzero_altitude.empty:
        first_altitude_idx = nonzero_altitude.index[0]
        df.loc[first_altitude_idx, "climb_rate"] = np.nan

    max_climb = safe_max(df["climb_rate"])
    max_climb_row = row_of_max(df, "climb_rate")

    # Difference between recorded speed and GPS-derived speed.
    df["speed_mismatch"] = (
        df["gps_speed_m_s"] - recorded_speed
    ).abs()

    max_speed_mismatch = safe_max(df["speed_mismatch"])
    speed_mismatch_row = row_of_max(df, "speed_mismatch")

    # Deterministic rule outputs.
    flag_time_backwards = time_backwards > 0

    flag_same_time_jump = (
        pd.notna(same_time_jump_m)
        and same_time_jump_m > SAME_TIME_JUMP
    )

    flag_time_gap = (
        pd.notna(time_gap_ratio)
        and time_gap_ratio > MAX_GAP_RATIO
    )

    flag_max_gps_speed = (
        pd.notna(max_gps_speed)
        and max_gps_speed > MAX_GPS_SPEED
    )

    flag_max_accel = (
        pd.notna(max_accel)
        and max_accel > MAX_ACCEL
    )

    flag_max_climb = (
        pd.notna(max_climb)
        and max_climb > MAX_CLIMB
    )

    flag_speed_mismatch = (
        pd.notna(max_speed_mismatch)
        and max_speed_mismatch > MAX_SPEED_MISMATCH
    )

    predicted = any([
        flag_time_backwards,
        flag_same_time_jump,
        flag_time_gap,
        flag_max_gps_speed,
        flag_max_accel,
        flag_max_climb,
        flag_speed_mismatch,
    ])

    features = {
        "evidence_id": evidence_id,
        "profile": profile,
        "replicate": replicate,
        "case_id": case_number,
        "total_rows": total_rows,
        "analysed_rows": len(df),
        "out_of_era_rows": out_of_era_rows,

        "time_backwards": time_backwards,
        "median_dt_s": median_dt,
        "time_gap_ratio": time_gap_ratio,

        "same_time_jump_m": same_time_jump_m,

        "max_gps_speed": max_gps_speed,
        "max_gps_speed_row": max_gps_speed_row,

        "max_accel": max_accel,
        "max_accel_row": max_accel_row,

        "max_climb": max_climb,
        "max_climb_row": max_climb_row,

        "speed_mismatch": max_speed_mismatch,
        "speed_mismatch_row": speed_mismatch_row,
    }

    results = {
        "evidence_id": evidence_id,

        "threshold_same_time_jump_m": SAME_TIME_JUMP,
        "threshold_time_gap_ratio": MAX_GAP_RATIO,
        "threshold_max_gps_speed": MAX_GPS_SPEED,
        "threshold_max_accel": MAX_ACCEL,
        "threshold_max_climb": MAX_CLIMB,
        "threshold_speed_mismatch": MAX_SPEED_MISMATCH,

        "flag_time_backwards": flag_time_backwards,
        "flag_same_time_jump": flag_same_time_jump,
        "flag_time_gap": flag_time_gap,
        "flag_max_gps_speed": flag_max_gps_speed,
        "flag_max_accel": flag_max_accel,
        "flag_max_climb": flag_max_climb,
        "flag_speed_mismatch": flag_speed_mismatch,

        "predicted": predicted,
    }

    # Ground truth is stored SEPARATELY.
    # DroneTrace agent must never receive this file.
    label_path = case_dir / "labels.csv"

    actual_tampered = np.nan
    labelled_rows = np.nan

    if label_path.exists():
        labels = pd.read_csv(label_path)

        if "label" in labels.columns:
            actual_tampered = bool(
                pd.to_numeric(
                    labels["label"],
                    errors="coerce"
                ).fillna(0).max() == 1
            )

            labelled_rows = int(
                (
                    pd.to_numeric(
                        labels["label"],
                        errors="coerce"
                    ).fillna(0)
                    == 1
                ).sum()
            )

    # Tamper type is evaluation-only.
    prefix = f"case_{case_number}_"
    if case_folder.startswith(prefix):
        tamper_type = case_folder[len(prefix):]
    else:
        tamper_type = "unknown"

    ground_truth = {
        "evidence_id": evidence_id,
        "actual_tampered": actual_tampered,
        "tamper_type": tamper_type,
        "labelled_rows": labelled_rows,
    }

    return features, results, ground_truth


def main():
    files = sorted(
        f for f in DATASET.rglob("decoded_flightlog.csv")
        if not f.name.startswith("._")
    )

    print(f"Case files found: {len(files)}")

    feature_rows = []
    result_rows = []
    truth_rows = []

    for i, file_path in enumerate(files, start=1):
        try:
            features, results, truth = analyse_case(file_path)

            if features is not None:
                feature_rows.append(features)
                result_rows.append(results)
                truth_rows.append(truth)

        except Exception as e:
            print(f"ERROR: {file_path}")
            print(f"       {e}")

        if i % 50 == 0:
            print(f"Processed {i}/{len(files)}")

    features_df = pd.DataFrame(feature_rows)
    results_df = pd.DataFrame(result_rows)
    truth_df = pd.DataFrame(truth_rows)

    features_df.to_csv(
        "feasibility_v3_features.csv",
        index=False
    )

    results_df.to_csv(
        "feasibility_v3_results.csv",
        index=False
    )

    truth_df.to_csv(
        "feasibility_v3_ground_truth.csv",
        index=False
    )

    print("\n=== FILES WRITTEN ===")
    print("feasibility_v3_features.csv")
    print("feasibility_v3_results.csv")
    print("feasibility_v3_ground_truth.csv")

    # Evaluation happens only after detection.
    evaluation = results_df.merge(
        truth_df,
        on="evidence_id",
        how="inner"
    )

    evaluation = evaluation[
        evaluation["actual_tampered"].notna()
    ].copy()

    evaluation["actual_tampered"] = (
        evaluation["actual_tampered"].astype(bool)
    )

    tp = int(
        (
            evaluation["predicted"]
            & evaluation["actual_tampered"]
        ).sum()
    )

    fn = int(
        (
            ~evaluation["predicted"]
            & evaluation["actual_tampered"]
        ).sum()
    )

    fp = int(
        (
            evaluation["predicted"]
            & ~evaluation["actual_tampered"]
        ).sum()
    )

    tn = int(
        (
            ~evaluation["predicted"]
            & ~evaluation["actual_tampered"]
        ).sum()
    )

    print("\n=== V3 EVALUATION ===")
    print(f"True positives : {tp}")
    print(f"False negatives: {fn}")
    print(f"False positives: {fp}")
    print(f"True negatives : {tn}")

    if tp + fn:
        print(
            f"Tampered recall: "
            f"{100 * tp / (tp + fn):.1f}%"
        )

    if fp + tn:
        print(
            f"Normal false-positive rate: "
            f"{100 * fp / (fp + tn):.1f}%"
        )

    print("\n=== BY TAMPER TYPE ===")

    summary = (
        evaluation
        .groupby("tamper_type")
        .agg(
            cases=("evidence_id", "count"),
            detected=("predicted", "sum")
        )
    )

    summary["detection_rate"] = (
        100 * summary["detected"] / summary["cases"]
    ).round(1)

    print(summary.to_string())


if __name__ == "__main__":
    main()
