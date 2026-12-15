
from __future__ import annotations

from pathlib import Path
import hashlib
import json
from typing import Iterable

import numpy as np
import pandas as pd


METHOD_VERSION = "AVERA Communication Analyzer v3 (experimental)"

DEFAULT_HIDDEN_COLUMNS = ("label",)

RULE_COLUMNS = [
    "flag_comm_time_backwards",
    "flag_comm_time_large_gap",
    "flag_comm_latency_spike",
    "flag_comm_packet_burst",
    "flag_comm_rssi_discontinuity",
    "flag_comm_gps_jump",
    "flag_comm_replay_pattern",
    "flag_comm_rssi_sustained_low",
    "flag_comm_gps_excursion",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _robust_location_scale(series: pd.Series) -> tuple[float, float]:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if values.empty:
        return float("nan"), float("nan")

    median = float(values.median())
    mad = float((values - median).abs().median())
    scale = 1.4826 * mad

    if not np.isfinite(scale) or scale <= 1e-12:
        q25 = float(values.quantile(0.25))
        q75 = float(values.quantile(0.75))
        iqr_scale = (q75 - q25) / 1.349 if q75 >= q25 else 0.0
        scale = iqr_scale

    if not np.isfinite(scale) or scale <= 1e-12:
        std = float(values.std(ddof=0))
        scale = std

    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1e-9

    return median, float(scale)


def _haversine_step_m(
    latitude: pd.Series,
    longitude: pd.Series,
) -> pd.Series:
    lat = pd.to_numeric(latitude, errors="coerce").astype(float)
    lon = pd.to_numeric(longitude, errors="coerce").astype(float)

    lat1 = np.radians(lat.shift(1).to_numpy())
    lat2 = np.radians(lat.to_numpy())
    dlat = np.radians((lat - lat.shift(1)).to_numpy())
    dlon = np.radians((lon - lon.shift(1)).to_numpy())

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    distance = 6371000.0 * 2.0 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1.0 - a),
    )

    return pd.Series(
        distance,
        index=latitude.index,
        dtype=float,
    )


def _confirm_runs(
    mask: pd.Series,
    minimum_run: int,
) -> pd.Series:
    mask = mask.fillna(False).astype(bool)

    if not mask.any():
        return mask

    group_id = mask.ne(mask.shift(fill_value=False)).cumsum()
    run_size = mask.groupby(group_id).transform("sum")

    return mask & (run_size >= int(minimum_run))


def _detect_replay_pattern(
    df: pd.DataFrame,
    *,
    max_lag: int = 60,
    minimum_run: int = 3,
) -> tuple[pd.Series, pd.Series]:
    index = df.index
    replay_flag = pd.Series(False, index=index, dtype=bool)
    replay_lag = pd.Series(pd.NA, index=index, dtype="Int64")

    if not {"rssi", "latency"}.issubset(df.columns):
        return replay_flag, replay_lag

    rssi = pd.to_numeric(df["rssi"], errors="coerce")
    latency = pd.to_numeric(df["latency"], errors="coerce")

    for lag in range(1, int(max_lag) + 1):
        rssi_match = np.isclose(
            rssi.to_numpy(dtype=float),
            rssi.shift(lag).to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-12,
            equal_nan=False,
        )

        latency_match = np.isclose(
            latency.to_numpy(dtype=float),
            latency.shift(lag).to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-12,
            equal_nan=False,
        )

        raw_match = pd.Series(
            rssi_match & latency_match,
            index=index,
            dtype=bool,
        )

        confirmed = _confirm_runs(
            raw_match,
            minimum_run,
        )

        new_hits = confirmed & ~replay_flag

        replay_flag.loc[new_hits] = True
        replay_lag.loc[new_hits] = lag

    return replay_flag, replay_lag



def _sustained_low_rssi(
    rssi: pd.Series,
    threshold: float,
    minimum_run: int = 5,
    bridge_gap: int = 15,
) -> pd.Series:
    """Flag sustained low signal, bridging only bounded internal gaps."""
    values = pd.to_numeric(rssi, errors="coerce")
    low = (values < threshold).fillna(False).to_numpy(dtype=bool)
    result = np.zeros(len(low), dtype=bool)
    starts = np.flatnonzero(low & ~np.r_[False, low[:-1]])
    ends = np.flatnonzero(low & ~np.r_[low[1:], False])
    valid = [(int(a), int(b)) for a, b in zip(starts, ends)
             if b - a + 1 >= minimum_run]
    if not valid:
        return pd.Series(result, index=rssi.index)
    start, end = valid[0]
    for a, b in valid[1:]:
        if a - end - 1 <= bridge_gap:
            end = b
        else:
            result[start:end + 1] = True
            start, end = a, b
    result[start:end + 1] = True
    return pd.Series(result, index=rssi.index)


def _gps_return_excursions(
    latitude: pd.Series,
    longitude: pd.Series,
    step_m: pd.Series,
    jump_threshold_m: float,
    max_span_rows: int = 180,
    return_tolerance_m: float = 100.0,
    time: pd.Series | None = None,
    max_speed_m_s: float = 30.0,
) -> pd.Series:
    """Flag candidate out-and-back GPS intervals, not proven spoofing.

    Two large jumps must be separated by a positive time interval. The
    displacement between the position before entry and after exit must
    be feasible at the configured maximum speed, plus GPS tolerance.
    Neither labels nor known attack positions are used.
    """
    lat = pd.to_numeric(latitude, errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(longitude, errors="coerce").to_numpy(dtype=float)
    if time is None:
        times = np.arange(len(lat), dtype=float)
    else:
        times = pd.to_numeric(time, errors="coerce").to_numpy(dtype=float)
    jumps = np.flatnonzero(
        step_m.to_numpy(dtype=float) > float(jump_threshold_m)
    )
    flags = np.zeros(len(lat), dtype=bool)
    consumed_until = -1
    for i, entry in enumerate(jumps):
        if entry <= consumed_until or entry == 0:
            continue
        if not np.isfinite(lat[entry - 1] + lon[entry - 1] + times[entry]):
            continue
        for exit_row in jumps[i + 1:]:
            if exit_row - entry > int(max_span_rows):
                break
            duration = times[exit_row] - times[entry]
            if not np.isfinite(duration) or duration <= 0:
                continue
            if not np.isfinite(lat[exit_row] + lon[exit_row]):
                continue
            dlat = np.radians(lat[exit_row] - lat[entry - 1])
            dlon = np.radians(lon[exit_row] - lon[entry - 1])
            a = (np.sin(dlat / 2) ** 2
                 + np.cos(np.radians(lat[entry - 1]))
                 * np.cos(np.radians(lat[exit_row]))
                 * np.sin(dlon / 2) ** 2)
            displacement = 6371000.0 * 2 * np.arcsin(
                np.sqrt(np.clip(a, 0, 1))
            )
            if displacement <= max_speed_m_s * duration + return_tolerance_m:
                flags[entry:exit_row] = True
                consumed_until = int(exit_row)
                break
    return pd.Series(flags, index=latitude.index)


def _replay_continuation(
    replay_flag: pd.Series,
    continuation_rows: int = 30,
) -> pd.Series:
    """Context-only suspected continuation; not a confirmed replay match."""
    replay = replay_flag.to_numpy(dtype=bool)
    result = np.zeros(len(replay), dtype=bool)
    ends = np.flatnonzero(replay & ~np.r_[replay[1:], False])
    for end in ends:
        result[end + 1:min(len(replay), end + 1 + continuation_rows)] = True
    result &= ~replay
    return pd.Series(result, index=replay_flag.index)


def _group_alert_events(
    findings: pd.DataFrame,
    *,
    merge_gap_rows: int = 10,
    context_rows: int = 5,
) -> pd.DataFrame:
    alert_positions = np.flatnonzero(
        findings["predicted_anomaly"].to_numpy(dtype=bool)
    )

    event_columns = [
        "evidence_id",
        "alert_start_row",
        "alert_end_row",
        "context_start_row",
        "context_end_row",
        "start_time",
        "end_time",
        "alert_rows",
        "rule_ids",
        "max_rule_count",
        "assessment",
        "max_latency",
        "min_rssi",
        "max_packets",
        "max_gps_step_m",
        "replay_lags",
    ]

    if len(alert_positions) == 0:
        return pd.DataFrame(columns=event_columns)

    groups: list[tuple[int, int]] = []

    start = previous = int(alert_positions[0])

    for position in alert_positions[1:]:
        position = int(position)

        if position - previous <= int(merge_gap_rows):
            previous = position
            continue

        groups.append((start, previous))
        start = previous = position

    groups.append((start, previous))

    rows = []
    last_index = len(findings) - 1

    for event_number, (start, end) in enumerate(groups, start=1):
        context_start = max(0, start - int(context_rows))
        context_end = min(last_index, end + int(context_rows))

        alert_slice = findings.iloc[start : end + 1]
        context_slice = findings.iloc[context_start : context_end + 1]

        active_rule_ids = [
            rule
            for rule in RULE_COLUMNS
            if bool(alert_slice[rule].any())
        ]

        replay_lags = sorted(
            {
                int(value)
                for value in alert_slice["replay_lag"].dropna().tolist()
            }
        )

        max_rule_count = int(
            alert_slice["rule_count"].max()
        )

        assessment = (
            "SUSPICIOUS"
            if (
                max_rule_count >= 2
                or "flag_comm_replay_pattern" in active_rule_ids
            )
            else "ANOMALY_DETECTED"
        )

        def _numeric_aggregate(column: str, op: str):
            if column not in context_slice.columns:
                return None
            values = pd.to_numeric(
                context_slice[column],
                errors="coerce",
            ).dropna()
            if values.empty:
                return None
            if op == "max":
                return float(values.max())
            if op == "min":
                return float(values.min())
            return None

        rows.append(
            {
                "evidence_id": f"NET{event_number:03d}",
                "alert_start_row": int(start),
                "alert_end_row": int(end),
                "context_start_row": int(context_start),
                "context_end_row": int(context_end),
                "start_time": (
                    alert_slice["time"].iloc[0]
                    if "time" in alert_slice.columns
                    else int(start)
                ),
                "end_time": (
                    alert_slice["time"].iloc[-1]
                    if "time" in alert_slice.columns
                    else int(end)
                ),
                "alert_rows": int(
                    alert_slice["predicted_anomaly"].sum()
                ),
                "rule_ids": json.dumps(
                    active_rule_ids,
                    sort_keys=True,
                ),
                "max_rule_count": max_rule_count,
                "assessment": assessment,
                "max_latency": _numeric_aggregate(
                    "latency",
                    "max",
                ),
                "min_rssi": _numeric_aggregate(
                    "rssi",
                    "min",
                ),
                "max_packets": _numeric_aggregate(
                    "packets",
                    "max",
                ),
                "max_gps_step_m": _numeric_aggregate(
                    "gps_step_m",
                    "max",
                ),
                "replay_lags": json.dumps(replay_lags),
            }
        )

    return pd.DataFrame(rows, columns=event_columns)


def analyze_communication_csv(
    csv_path,
    output_dir,
    *,
    hidden_columns: Iterable[str] = DEFAULT_HIDDEN_COLUMNS,
    latency_z: float = 8.0,
    packets_z: float = 8.0,
    rssi_min_jump: float = 25.0,
    rssi_step_z: float = 10.0,
    gps_min_jump_m: float = 250.0,
    gps_step_z: float = 10.0,
    time_gap_ratio: float = 10.0,
    replay_max_lag: int = 60,
    replay_min_run: int = 3,
    merge_gap_rows: int = 10,
    context_rows: int = 5,
    low_rssi_threshold: float | None = 75.0,
    low_rssi_min_run: int = 5,
    low_rssi_bridge_gap: int = 15,
    gps_excursion_max_rows: int = 180,
    gps_return_tolerance_m: float = 100.0,
    replay_continuation_rows: int = 30,
    gps_excursion_max_speed_m_s: float = 30.0,
):
    """
    Blind deterministic examination of UAV/ground-station communication CSV.

    Hidden columns are excluded by name at CSV-read time. Their values are
    never loaded into the analyzer dataframe. Labels may only be read later
    by a separate evaluation stage.
    """

    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    header = pd.read_csv(
        csv_path,
        nrows=0,
    )

    hidden_lookup = {
        str(name).strip().lower()
        for name in hidden_columns
    }

    hidden_present = [
        column
        for column in header.columns
        if str(column).strip().lower() in hidden_lookup
    ]

    evidence = pd.read_csv(
        csv_path,
        usecols=lambda column: (
            str(column).strip().lower()
            not in hidden_lookup
        ),
    )

    if any(
        str(column).strip().lower() in hidden_lookup
        for column in evidence.columns
    ):
        raise RuntimeError(
            "Blinding failure: a hidden column entered the analyzer dataframe."
        )

    if evidence.empty:
        raise ValueError(
            "The communication CSV contains no examinable rows."
        )

    findings = evidence.copy()
    findings.insert(
        0,
        "row_index",
        np.arange(len(findings), dtype=int),
    )

    thresholds: dict[str, float | int | None] = {}

    # -----------------------------------------------------
    # TIME CONSISTENCY
    # -----------------------------------------------------

    if "time" in findings.columns:
        time_values = pd.to_numeric(
            findings["time"],
            errors="coerce",
        )
        dt = time_values.diff()
        positive_dt = dt[dt > 0]

        median_dt = (
            float(positive_dt.median())
            if not positive_dt.empty
            else None
        )

        findings[
            "flag_comm_time_backwards"
        ] = (dt < 0).fillna(False)

        if (
            median_dt is not None
            and np.isfinite(median_dt)
            and median_dt > 0
        ):
            findings[
                "flag_comm_time_large_gap"
            ] = (
                dt
                > (
                    float(time_gap_ratio)
                    * median_dt
                )
            ).fillna(False)

            thresholds[
                "time_median_interval"
            ] = median_dt

            thresholds[
                "time_large_gap_ratio"
            ] = float(time_gap_ratio)

        else:
            findings[
                "flag_comm_time_large_gap"
            ] = False
            thresholds[
                "time_median_interval"
            ] = None
            thresholds[
                "time_large_gap_ratio"
            ] = float(time_gap_ratio)

    else:
        findings[
            "flag_comm_time_backwards"
        ] = False
        findings[
            "flag_comm_time_large_gap"
        ] = False
        thresholds[
            "time_median_interval"
        ] = None
        thresholds[
            "time_large_gap_ratio"
        ] = float(time_gap_ratio)

    # -----------------------------------------------------
    # LATENCY SPIKE
    # -----------------------------------------------------

    if "latency" in findings.columns:
        latency = pd.to_numeric(
            findings["latency"],
            errors="coerce",
        )

        median, scale = _robust_location_scale(
            latency
        )

        threshold = (
            median
            + float(latency_z) * scale
        )

        findings[
            "flag_comm_latency_spike"
        ] = (latency > threshold).fillna(False)

        thresholds[
            "latency_baseline_median"
        ] = median
        thresholds[
            "latency_robust_scale"
        ] = scale
        thresholds[
            "latency_upper_threshold"
        ] = threshold
        thresholds[
            "latency_z"
        ] = float(latency_z)

    else:
        findings[
            "flag_comm_latency_spike"
        ] = False

    # -----------------------------------------------------
    # PACKET BURST
    # -----------------------------------------------------

    if "packets" in findings.columns:
        packets = pd.to_numeric(
            findings["packets"],
            errors="coerce",
        )

        median, scale = _robust_location_scale(
            packets
        )

        threshold = (
            median
            + float(packets_z) * scale
        )

        findings[
            "flag_comm_packet_burst"
        ] = (packets > threshold).fillna(False)

        thresholds[
            "packets_baseline_median"
        ] = median
        thresholds[
            "packets_robust_scale"
        ] = scale
        thresholds[
            "packets_upper_threshold"
        ] = threshold
        thresholds[
            "packets_z"
        ] = float(packets_z)

    else:
        findings[
            "flag_comm_packet_burst"
        ] = False

    # -----------------------------------------------------
    # RSSI DISCONTINUITY
    # -----------------------------------------------------

    if "rssi" in findings.columns:
        rssi = pd.to_numeric(
            findings["rssi"],
            errors="coerce",
        )

        rssi_step = rssi.diff().abs()

        median, scale = _robust_location_scale(
            rssi_step
        )

        adaptive_threshold = (
            median
            + float(rssi_step_z) * scale
        )

        threshold = max(
            float(rssi_min_jump),
            float(adaptive_threshold),
        )

        findings[
            "rssi_step_abs"
        ] = rssi_step

        findings[
            "flag_comm_rssi_discontinuity"
        ] = (
            rssi_step > threshold
        ).fillna(False)

        thresholds[
            "rssi_step_median"
        ] = median
        thresholds[
            "rssi_step_robust_scale"
        ] = scale
        thresholds[
            "rssi_jump_threshold"
        ] = threshold
        thresholds[
            "rssi_min_jump"
        ] = float(rssi_min_jump)
        thresholds[
            "rssi_step_z"
        ] = float(rssi_step_z)

    else:
        findings[
            "rssi_step_abs"
        ] = np.nan
        findings[
            "flag_comm_rssi_discontinuity"
        ] = False

    # -----------------------------------------------------
    # GPS DISCONTINUITY
    # -----------------------------------------------------

    if {
        "latitude",
        "longitude",
    }.issubset(findings.columns):
        gps_step = _haversine_step_m(
            findings["latitude"],
            findings["longitude"],
        )

        median, scale = _robust_location_scale(
            gps_step
        )

        adaptive_threshold = (
            median
            + float(gps_step_z) * scale
        )

        threshold = max(
            float(gps_min_jump_m),
            float(adaptive_threshold),
        )

        findings[
            "gps_step_m"
        ] = gps_step

        findings[
            "flag_comm_gps_jump"
        ] = (
            gps_step > threshold
        ).fillna(False)

        thresholds[
            "gps_step_median_m"
        ] = median
        thresholds[
            "gps_step_robust_scale_m"
        ] = scale
        thresholds[
            "gps_jump_threshold_m"
        ] = threshold
        thresholds[
            "gps_min_jump_m"
        ] = float(gps_min_jump_m)
        thresholds[
            "gps_step_z"
        ] = float(gps_step_z)

    else:
        findings[
            "gps_step_m"
        ] = np.nan
        findings[
            "flag_comm_gps_jump"
        ] = False

    # -----------------------------------------------------
    # CANDIDATE GPS RETURN EXCURSION
    # -----------------------------------------------------
    if {"latitude", "longitude"}.issubset(findings.columns):
        findings["flag_comm_gps_excursion"] = _gps_return_excursions(
            findings["latitude"],
            findings["longitude"],
            findings["gps_step_m"],
            float(gps_min_jump_m),
            max_span_rows=gps_excursion_max_rows,
            return_tolerance_m=gps_return_tolerance_m,
            time=findings["time"] if "time" in findings.columns else None,
            max_speed_m_s=gps_excursion_max_speed_m_s,
        )
    else:
        findings["flag_comm_gps_excursion"] = False
    thresholds["gps_excursion_max_rows"] = int(gps_excursion_max_rows)
    thresholds["gps_return_tolerance_m"] = float(gps_return_tolerance_m)
    thresholds["gps_excursion_max_speed_m_s"] = float(gps_excursion_max_speed_m_s)

    # -----------------------------------------------------
    # SUSTAINED LOW RSSI (DATASET-SPECIFIC EXPERIMENTAL RULE)
    # -----------------------------------------------------
    if "rssi" in findings.columns and low_rssi_threshold is not None:
        findings["flag_comm_rssi_sustained_low"] = _sustained_low_rssi(
            findings["rssi"],
            float(low_rssi_threshold),
            minimum_run=low_rssi_min_run,
            bridge_gap=low_rssi_bridge_gap,
        )
    else:
        findings["flag_comm_rssi_sustained_low"] = False
    thresholds["low_rssi_threshold"] = low_rssi_threshold
    thresholds["low_rssi_min_run"] = int(low_rssi_min_run)
    thresholds["low_rssi_bridge_gap"] = int(low_rssi_bridge_gap)

    # -----------------------------------------------------
    # REPLAY-LIKE REPEATED SEQUENCE
    # -----------------------------------------------------

    replay_flag, replay_lag = (
        _detect_replay_pattern(
            findings,
            max_lag=replay_max_lag,
            minimum_run=replay_min_run,
        )
    )

    findings[
        "flag_comm_replay_pattern"
    ] = replay_flag

    findings[
        "replay_lag"
    ] = replay_lag

    thresholds[
        "replay_max_lag"
    ] = int(replay_max_lag)

    thresholds[
        "replay_min_run"
    ] = int(replay_min_run)

    # Suspected replay continuation is context, not confirmed evidence.
    # It does not contribute to rule_count or predicted_anomaly.
    findings["flag_comm_replay_suspected_continuation"] = (
        _replay_continuation(replay_flag, replay_continuation_rows)
    )
    thresholds["replay_continuation_rows"] = int(replay_continuation_rows)

    # -----------------------------------------------------
    # DETERMINISTIC ASSESSMENT
    # -----------------------------------------------------

    for rule in RULE_COLUMNS:
        findings[rule] = (
            findings[rule]
            .fillna(False)
            .astype(bool)
        )

    findings[
        "rule_count"
    ] = (
        findings[RULE_COLUMNS]
        .sum(axis=1)
        .astype(int)
    )

    findings[
        "predicted_anomaly"
    ] = (
        findings["rule_count"] > 0
    )

    findings[
        "communication_assessment"
    ] = np.where(
        (
            findings[
                "flag_comm_replay_pattern"
            ]
            | (
                findings[
                    "rule_count"
                ] >= 2
            )
        ),
        "SUSPICIOUS",
        np.where(
            findings[
                "predicted_anomaly"
            ],
            "ANOMALY_DETECTED",
            "NO_DETERMINISTIC_COMMUNICATION_ANOMALY",
        ),
    )

    events = _group_alert_events(
        findings,
        merge_gap_rows=merge_gap_rows,
        context_rows=context_rows,
    )

    row_findings_path = (
        output_dir
        / "communication_row_findings.csv"
    )

    events_path = (
        output_dir
        / "communication_events.csv"
    )

    summary_path = (
        output_dir
        / "communication_analysis_summary.json"
    )

    findings.to_csv(
        row_findings_path,
        index=False,
    )

    events.to_csv(
        events_path,
        index=False,
    )

    rule_counts = {
        rule: int(findings[rule].sum())
        for rule in RULE_COLUMNS
    }

    summary = {
        "method_version": METHOD_VERSION,
        "source_file": csv_path.name,
        "source_sha256": _sha256_file(
            csv_path
        ),
        "analysis_rows": int(len(findings)),
        "input_columns": [
            str(column)
            for column in header.columns
        ],
        "examiner_visible_columns": [
            str(column)
            for column in evidence.columns
        ],
        "hidden_columns": hidden_present,
        "hidden_values_loaded_by_analyzer": False,
        "rule_counts": rule_counts,
        "anomaly_row_count": int(
            findings[
                "predicted_anomaly"
            ].sum()
        ),
        "anomaly_row_fraction": float(
            findings[
                "predicted_anomaly"
            ].mean()
        ),
        "event_count": int(
            len(events)
        ),
        "thresholds": thresholds,
        "artifacts": {
            "row_findings_csv":
                str(row_findings_path),
            "events_csv":
                str(events_path),
        },
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # Hard audit guard: labels can never appear in derived evidence.
    hidden_lower = {
        str(column).lower()
        for column in hidden_present
    }

    for derived in (
        findings.columns,
        events.columns,
    ):
        leaked = [
            column
            for column in derived
            if str(column).lower() in hidden_lower
        ]
        if leaked:
            raise RuntimeError(
                "Blinding failure: hidden columns leaked "
                f"into derived output: {leaked}"
            )

    return {
        "summary": summary,
        "summary_path": str(summary_path),
        "row_findings_path": str(
            row_findings_path
        ),
        "events_path": str(
            events_path
        ),
        "findings": findings,
        "events": events,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Run blinded deterministic UAV-ground "
            "communication analysis."
        )
    )

    parser.add_argument(
        "csv_path",
        help="Input UAV communication CSV",
    )

    parser.add_argument(
        "--output-dir",
        default="communication_analysis",
        help="Directory for derived analysis artifacts",
    )

    args = parser.parse_args()

    result = analyze_communication_csv(
        args.csv_path,
        args.output_dir,
    )

    print(
        json.dumps(
            result["summary"],
            indent=2,
            default=str,
        )
    )
