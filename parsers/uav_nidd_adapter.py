from pathlib import Path
import hashlib

import pandas as pd

from core.examination_schema import EvidenceAnalysis


SIGNATURE_COLUMNS = {
    "frame.len",
    "frame.number",
    "radiotap.channel.freq",
    "wlan.fc.retry",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def is_uav_nidd_csv(path) -> bool:
    path = Path(path)

    # macOS AppleDouble files are not evidence CSVs.
    if path.name.startswith("._"):
        return False

    try:
        header = pd.read_csv(
            path,
            nrows=0,
        )
    except Exception:
        return False

    names = {
        str(c).strip()
        for c in header.columns
    }

    matches = len(
        SIGNATURE_COLUMNS.intersection(names)
    )

    return matches >= 3 and "Label" in names


def _numeric(df, column):
    if column not in df.columns:
        return None

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def _choose_time_column(df):
    candidates = [
        "frame.time_relative",
        "frame.time_epoch",
        "frame.time_delta_displayed",
    ]

    scored = []

    for name in candidates:
        if name not in df.columns:
            continue

        values = pd.to_numeric(
            df[name],
            errors="coerce",
        )

        valid = values.dropna()

        if len(valid) < 2:
            continue

        diffs = valid.diff().dropna()

        monotonic_fraction = (
            float((diffs >= 0).mean())
            if len(diffs)
            else 0.0
        )

        median = float(valid.median())

        # Prefer epoch-like monotonic fields.
        epoch_like = 1 if median > 100_000_000 else 0

        scored.append(
            (
                epoch_like,
                monotonic_fraction,
                len(valid),
                name,
            )
        )

    if not scored:
        return None

    scored.sort(reverse=True)

    return scored[0][3]


def process_uav_nidd_csv(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    integrity = {
        "sha256": _sha256_file(evidence_path),
        "size_bytes": evidence_path.stat().st_size,
    }

    try:
        header = pd.read_csv(
            evidence_path,
            nrows=0,
        )

        all_columns = list(header.columns)

        ground_truth_present = (
            "Label" in all_columns
        )

        # IMPORTANT:
        # Label is deliberately NOT included here.
        wanted = [
            "frame.len",
            "frame.number",
            "frame.time_delta_displayed",
            "frame.time_epoch",
            "frame.time_relative",
            "radiotap.dbm_antsignal",
            "wlan.fc.retry",
            "wlan_radio.signal_dbm",
            "udp.length",
        ]

        usecols = [
            c for c in wanted
            if c in all_columns
        ]

        df = pd.read_csv(
            evidence_path,
            usecols=usecols,
            low_memory=False,
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="network_telemetry",
            evidence_format="UAV_NIDD_NETWORK_CSV",
            status="failed",
            status_reason=(
                "UAV-NIDD network CSV parsing failed."
            ),
            integrity=integrity,
            error=str(exc),
            parser_name=(
                "DroneTrace UAV-NIDD Network Adapter v1"
            ),
        )

    total_rows = int(len(df))

    extracted = {
        "total_rows": total_rows,
        "column_count_loaded": int(
            len(df.columns)
        ),
        "ground_truth_column_present":
            bool(ground_truth_present),
        "hidden_values_loaded": False,
    }

    checks = {
        "check_network_analysis_available": True,
        "check_hidden_values_excluded": True,
    }

    limitations = [
        (
            "The dataset ground-truth Label column was "
            "excluded before forensic analysis."
        ),
        (
            "Deterministic packet or wireless anomalies "
            "do not independently establish a specific "
            "attack type, malicious intent, or actor."
        ),
        (
            "UAV-NIDD network evidence is examined as "
            "packet/wireless telemetry and is not treated "
            "as DJI flight telemetry."
        ),
    ]

    # --------------------------------------------------
    # TIME FIELD SELECTION
    # Some published UAV-NIDD column/value combinations
    # do not behave according to their names, so select
    # timing by observed semantics rather than filename.
    # --------------------------------------------------

    time_col = _choose_time_column(df)

    anomaly_mask = pd.Series(
        False,
        index=df.index,
    )

    if time_col:
        time_values = pd.to_numeric(
            df[time_col],
            errors="coerce",
        )

        valid_time = time_values.dropna()

        extracted["selected_time_field"] = time_col
        extracted["valid_timestamp_rows"] = int(
            valid_time.shape[0]
        )

        if len(valid_time) >= 2:
            diffs = time_values.diff()

            backwards = (
                diffs < 0
            ).fillna(False)

            positive = diffs[
                diffs > 0
            ]

            extracted[
                "backwards_timestamp_rows"
            ] = int(backwards.sum())

            anomaly_mask |= backwards

            if len(positive):
                median_gap = float(
                    positive.median()
                )

                max_gap = float(
                    positive.max()
                )

                gap_threshold = (
                    median_gap * 10.0
                    if median_gap > 0
                    else None
                )

                extracted[
                    "median_packet_interval_s"
                ] = median_gap

                extracted[
                    "max_packet_gap_s"
                ] = max_gap

                if gap_threshold is not None:
                    large_gap = (
                        diffs > gap_threshold
                    ).fillna(False)

                    extracted[
                        "large_time_gap_rows"
                    ] = int(
                        large_gap.sum()
                    )

                    extracted[
                        "large_gap_threshold_s"
                    ] = float(
                        gap_threshold
                    )

                    anomaly_mask |= large_gap

    # --------------------------------------------------
    # PACKET LENGTH
    # --------------------------------------------------

    packet_len = _numeric(
        df,
        "frame.len",
    )

    if packet_len is not None:
        valid_len = packet_len.dropna()

        if len(valid_len):
            median_len = float(
                valid_len.median()
            )

            mad = float(
                (
                    valid_len - median_len
                ).abs().median()
            )

            extracted[
                "packet_length_median"
            ] = median_len

            extracted[
                "packet_length_max"
            ] = float(
                valid_len.max()
            )

            if mad > 0:
                threshold = (
                    median_len
                    + 6.0 * 1.4826 * mad
                )

                packet_spike = (
                    packet_len > threshold
                ).fillna(False)

                extracted[
                    "packet_length_spike_rows"
                ] = int(
                    packet_spike.sum()
                )

                extracted[
                    "packet_length_spike_threshold"
                ] = float(
                    threshold
                )

                anomaly_mask |= packet_spike

    # --------------------------------------------------
    # SIGNAL DISCONTINUITY
    # --------------------------------------------------

    signal = None
    signal_name = None

    for candidate in [
        "radiotap.dbm_antsignal",
        "wlan_radio.signal_dbm",
    ]:
        values = _numeric(
            df,
            candidate,
        )

        if values is None:
            continue

        nonzero = (
            values.dropna() != 0
        ).sum()

        if nonzero > 0:
            signal = values
            signal_name = candidate
            break

    if signal is not None:
        signal_jump = (
            signal.diff().abs() > 25.0
        ).fillna(False)

        extracted[
            "selected_signal_field"
        ] = signal_name

        extracted[
            "signal_discontinuity_rows"
        ] = int(
            signal_jump.sum()
        )

        extracted[
            "signal_jump_threshold_db"
        ] = 25.0

        anomaly_mask |= signal_jump

    # --------------------------------------------------
    # RETRY OBSERVATIONS
    # --------------------------------------------------

    retry = _numeric(
        df,
        "wlan.fc.retry",
    )

    if retry is not None:
        retry_rows = (
            retry.fillna(0) > 0
        )

        extracted[
            "retry_rows"
        ] = int(
            retry_rows.sum()
        )

    anomaly_rows = int(
        anomaly_mask.sum()
    )

    extracted[
        "network_anomaly_row_count"
    ] = anomaly_rows

    extracted[
        "network_anomaly_row_fraction"
    ] = (
        float(anomaly_rows / total_rows)
        if total_rows
        else 0.0
    )

    extracted[
        "network_assessment"
    ] = (
        "ANOMALY_DETECTED"
        if anomaly_rows
        else
        "NO_DETERMINISTIC_NETWORK_ANOMALY"
    )

    checks[
        "check_no_network_anomaly"
    ] = anomaly_rows == 0

    capabilities = [
        "network_telemetry",
        "packet_metadata",
        "wireless_telemetry",
        "network_security",
    ]

    if time_col:
        capabilities.append(
            "timestamps"
        )

    return EvidenceAnalysis(
        evidence_id=evidence_id,
        source_file=evidence_path.name,
        extension=".csv",
        evidence_class="network_telemetry",
        evidence_format="UAV_NIDD_NETWORK_CSV",
        status="recovered",
        integrity=integrity,
        capabilities=capabilities,
        extracted=extracted,
        checks=checks,
        limitations=limitations,
        parser_name=(
            "DroneTrace UAV-NIDD Network Adapter v1"
        ),
    )
