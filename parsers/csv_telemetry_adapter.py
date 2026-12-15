from pathlib import Path
import hashlib

import pandas as pd

from core.examination_schema import EvidenceAnalysis
from core.deterministic_pipeline import analyze_normalized_telemetry


COLUMN_ALIASES = {
    "time": [
        "timestamp", "time", "datetime",
        "date_time", "time_s", "elapsed_time"
    ],
    "latitude": [
        "latitude", "lat"
    ],
    "longitude": [
        "longitude", "lon", "lng"
    ],
    "altitude": [
        "altitude", "altitude_m", "alt"
    ],

    "horizontal_speed": [
        "speed",
        "horizontal_speed",
        "horizontal_speed_ms",
        "speed_ms"
    ],

    "heading": [
        "heading",
        "yaw",
        "course"
    ],
    "rssi": [
        "rssi", "signal_strength"
    ],
    "latency": [
        "latency", "latency_ms"
    ],
    "battery": [
        "battery", "battery_level"
    ],
    "packets": [
        "packets", "packet_count"
    ],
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


def _find_column(df, aliases):
    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for alias in aliases:
        if alias.lower() in lookup:
            return lookup[alias.lower()]

    return None


def _numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def process_csv_telemetry(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    evidence_path = Path(evidence_path)
    case_dir = Path(case_dir)

    # Recovered RemoteGPS artifacts expose a source "speed" field,
    # but the source unit/semantics are not established here.
    # Do not automatically interpret that field as metres/second.
    remote_gps_source = (
        evidence_path.name.lower().startswith("remotegps_")
        and evidence_path.suffix.lower() == ".csv"
    )
    case_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        integrity = {
            "sha256":
                _sha256_file(evidence_path),
            "size_bytes":
                evidence_path.stat().st_size,
        }
    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format="CSV_TELEMETRY",
            status="failed",
            status_reason=(
                "Evidence integrity calculation failed."
            ),
            error=str(exc),
        )

    try:
        df = pd.read_csv(evidence_path)
    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".csv",
            evidence_class="telemetry",
            evidence_format="CSV_TELEMETRY",
            status="failed",
            status_reason="CSV parsing failed.",
            integrity=integrity,
            error=str(exc),
            parser_name="pandas_csv",
        )

    mapped = {}

    for field, aliases in COLUMN_ALIASES.items():
        column = _find_column(
            df,
            aliases,
        )

        if column is not None:
            mapped[field] = column

    # Some recovered RemoteGPS exports store timestamps in a
    # non-standard column. If no ordinary time column was mapped,
    # inspect column VALUES and require a strict timestamp pattern:
    # YYYYMMDD HH:MM:SS:mmm
    if "time" not in mapped:
        best_time_column = None
        best_match_fraction = 0.0

        for column in df.columns:
            candidate = (
                df[column]
                .astype(str)
                .str.strip()
            )

            match_fraction = (
                candidate
                .str.match(
                    r"^\d{8} \d{2}:\d{2}:\d{2}:\d{3,6}$",
                    na=False,
                )
                .mean()
                if len(candidate)
                else 0.0
            )

            if match_fraction > best_match_fraction:
                best_match_fraction = float(match_fraction)
                best_time_column = column

        if (
            best_time_column is not None
            and best_match_fraction >= 0.8
        ):
            mapped["time"] = best_time_column

    capabilities = ["telemetry"]
    limitations = []
    checks = {}

    extracted = {
        "total_rows": int(len(df)),
        "column_count": int(len(df.columns)),
        "mapped_fields": sorted(
            mapped.keys()
        ),
    }

    normalized = pd.DataFrame({
        "source_row": range(len(df))
    })
    # ----------------------------------
    # TIME
    # ----------------------------------

    if "time" in mapped:
        raw_time = df[mapped["time"]]

        # First preserve support for ordinary numeric telemetry time.
        numeric_time = pd.to_numeric(
            raw_time,
            errors="coerce",
        )

        numeric_fraction = (
            numeric_time.notna().mean()
            if len(raw_time)
            else 0
        )

        if numeric_fraction >= 0.8:
            time_values = numeric_time.astype(float)
            valid_time = time_values.dropna()

            normalized["timestamp"] = time_values
            capabilities.append("timestamps")

            extracted["valid_timestamp_rows"] = int(
                valid_time.shape[0]
            )

            if len(valid_time):
                extracted["time_start"] = float(
                    valid_time.iloc[0]
                )
                extracted["time_end"] = float(
                    valid_time.iloc[-1]
                )

                diffs = valid_time.diff()

                backwards = int(
                    (diffs < 0).sum()
                )

                duplicates = int(
                    valid_time.duplicated().sum()
                )

                extracted[
                    "backwards_timestamp_rows"
                ] = backwards

                extracted[
                    "duplicate_timestamp_rows"
                ] = duplicates

                checks[
                    "check_no_backwards_time"
                ] = backwards == 0

        else:
            # Mixed ISO-8601 support.
            # Example:
            # 2024-09-15T20:05:41.726000+00:00
            parsed_time = pd.to_datetime(
                raw_time,
                errors="coerce",
                utc=True,
                format="mixed",
            )

            # Recovered RemoteGPS CSVs may use:
            # YYYYMMDD HH:MM:SS:mmm
            # Example: 20170331 08:31:39:785
            if (
                len(raw_time)
                and parsed_time.notna().mean() < 0.8
            ):
                remote_time = pd.to_datetime(
                    raw_time.astype(str).str.strip(),
                    errors="coerce",
                    utc=True,
                    format="%Y%m%d %H:%M:%S:%f",
                )

                if (
                    remote_time.notna().mean()
                    > parsed_time.notna().mean()
                ):
                    parsed_time = remote_time

            # 1970 timestamps in these controlled datasets are
            # sentinel/uninitialized values, not valid flight time.
            valid_mask = (
                parsed_time.notna()
                & (parsed_time.dt.year >= 2000)
            )

            cleaned_time = parsed_time.where(valid_mask)
            valid_time = cleaned_time.dropna()

            normalized["timestamp"] = cleaned_time
            capabilities.append("timestamps")

            extracted["valid_timestamp_rows"] = int(
                valid_time.shape[0]
            )

            if len(valid_time):
                extracted["time_start"] = (
                    valid_time.min().isoformat()
                )
                extracted["time_end"] = (
                    valid_time.max().isoformat()
                )

                diffs = (
                    valid_time
                    .diff()
                    .dt.total_seconds()
                )

                backwards = int(
                    (diffs < 0).sum()
                )

                duplicates = int(
                    valid_time.duplicated().sum()
                )

                extracted[
                    "backwards_timestamp_rows"
                ] = backwards

                extracted[
                    "duplicate_timestamp_rows"
                ] = duplicates

                checks[
                    "check_no_backwards_time"
                ] = backwards == 0

    else:
        limitations.append(
            "No recognized timestamp column "
            "was recovered."
        )


    # ----------------------------------
    # GPS
    # ----------------------------------

    if (
        "latitude" in mapped
        and "longitude" in mapped
    ):
        lat = _numeric(
            df[mapped["latitude"]]
        )

        lon = _numeric(
            df[mapped["longitude"]]
        )

        zero_zero_gps = (
            (lat == 0)
            & (lon == 0)
        )

        valid_gps = (
            lat.between(-90, 90)
            & lon.between(-180, 180)
            & ~zero_zero_gps
        )

        # Keep invalid/sentinel coordinates out of downstream
        # deterministic analysis while preserving the source file.
        normalized["latitude"] = lat.where(valid_gps)
        normalized["longitude"] = lon.where(valid_gps)

        extracted[
            "zero_zero_gps_rows_excluded"
        ] = int(zero_zero_gps.sum())

        valid_gps_rows = int(
            valid_gps.sum()
        )

        extracted[
            "valid_gps_rows"
        ] = valid_gps_rows

        checks[
            "check_gps_available"
        ] = valid_gps_rows > 0

        if valid_gps_rows > 0:
            capabilities.append("gps")

            extracted["latitude_min"] = (
                float(lat[valid_gps].min())
            )
            extracted["latitude_max"] = (
                float(lat[valid_gps].max())
            )
            extracted["longitude_min"] = (
                float(lon[valid_gps].min())
            )
            extracted["longitude_max"] = (
                float(lon[valid_gps].max())
            )

            # Robust representative position for cross-artifact
            # spatial correlation. Median is preferred over a
            # single sample or extreme coordinate.
            extracted["latitude_median"] = (
                float(lat[valid_gps].median())
            )

            extracted["longitude_median"] = (
                float(lon[valid_gps].median())
            )

        else:
            limitations.append(
                "Latitude and longitude columns "
                "were found, but no valid GPS "
                "coordinates were recovered."
            )

    else:
        extracted["valid_gps_rows"] = 0

        limitations.append(
            "A complete latitude/longitude pair "
            "was not recovered."
        )

    # ----------------------------------
    # ALTITUDE
    # ----------------------------------

    if "altitude" in mapped:
        altitude = _numeric(
            df[mapped["altitude"]]
        )

        normalized[
            "altitude_m"
        ] = altitude

        valid_altitude = (
            altitude.dropna()
        )

        if len(valid_altitude):
            capabilities.append("altitude")

            extracted["min_altitude_m"] = (
                float(valid_altitude.min())
            )

            extracted["max_altitude_m"] = (
                float(valid_altitude.max())
            )


    # ----------------------------------
    # S3 GENERIC FLIGHT FIELDS
    # ----------------------------------

    if "horizontal_speed" in mapped:
        speed = _numeric(
            df[mapped["horizontal_speed"]]
        )

        valid_speed = speed.dropna()

        if remote_gps_source:
            # Preserve the source value without asserting that its
            # unit is metres/second. This prevents an unsupported
            # unit assumption from driving acceleration or recorded-
            # speed-vs-GPS deterministic rules.
            normalized[
                "horizontal_speed_ms"
            ] = float("nan")

            extracted[
                "source_speed_unit"
            ] = "UNESTABLISHED"

            extracted[
                "source_speed_interpretation"
            ] = "UNASSESSED"

            if len(valid_speed):
                extracted[
                    "source_speed_max_raw"
                ] = float(
                    valid_speed.abs().max()
                )

            limitations.append(
                "A source speed field was recovered, but its "
                "unit and semantics were not established. "
                "It was excluded from m/s-based deterministic "
                "speed and acceleration checks."
            )

        else:
            normalized[
                "horizontal_speed_ms"
            ] = speed

            if len(valid_speed):
                capabilities.append("speed")

                extracted[
                    "max_horizontal_speed_ms"
                ] = float(
                    valid_speed.abs().max()
                )

    else:
        normalized[
            "horizontal_speed_ms"
        ] = 0.0


    if "heading" in mapped:
        heading = _numeric(
            df[mapped["heading"]]
        )

        normalized["heading"] = heading


    # Derive vertical movement from altitude and time
    # when no recorded vertical-speed field exists.
    normalized["velocity_z_ms"] = float("nan")

    if (
        "altitude_m" in normalized.columns
        and "timestamp" in normalized.columns
    ):
        parsed_t = pd.to_datetime(
            normalized["timestamp"],
            errors="coerce",
            utc=True,
            format="mixed",
        )

        dt = (
            parsed_t
            .diff()
            .dt.total_seconds()
        )

        dz = (
            pd.to_numeric(
                normalized["altitude_m"],
                errors="coerce",
            )
            .diff()
        )

        valid_dt = dt.where(
            dt > 0
        )

        normalized[
            "velocity_z_ms"
        ] = dz / valid_dt


    # Generic CSV datasets do not expose a DJI
    # flight-state field. UNKNOWN is explicit
    # absence of that evidence, not an inferred state.
    normalized["flight_state"] = "UNKNOWN"

    # ----------------------------------
    # COMMUNICATION / SYSTEM TELEMETRY
    # ----------------------------------

    for field in [
        "rssi",
        "latency",
        "battery",
        "packets",
    ]:
        if field not in mapped:
            continue

        values = _numeric(
            df[mapped[field]]
        )

        normalized[field] = values

        valid = values.dropna()

        if not len(valid):
            continue

        extracted[f"{field}_min"] = (
            float(valid.min())
        )
        extracted[f"{field}_max"] = (
            float(valid.max())
        )
        extracted[f"{field}_mean"] = (
            float(valid.mean())
        )

    if any(
        field in mapped
        for field in [
            "rssi",
            "latency",
            "packets",
        ]
    ):
        capabilities.append(
            "communication_telemetry"
        )

    if "battery" in mapped:
        capabilities.append(
            "battery"
        )

    # ----------------------------------
    # SAVE NORMALIZED EXAMINER DATA
    #
    # Only recognized evidence fields are
    # written here. Unmapped columns such
    # as experiment labels do not enter
    # the normalized examiner payload.
    # ----------------------------------

    normalized_path = (
        case_dir
        / "telemetry_normalized.csv"
    )

    normalized.to_csv(
        normalized_path,
        index=False,
    )

    artifacts = {
        "normalized_telemetry_csv":
            str(normalized_path)
    }


    # ----------------------------------
    # S3 DETERMINISTIC HANDOFF
    # ----------------------------------

    deterministic_required = {
        "timestamp",
        "latitude",
        "longitude",
        "altitude_m",
        "horizontal_speed_ms",
        "velocity_z_ms",
        "flight_state",
    }

    if deterministic_required.issubset(
        set(normalized.columns)
    ):
        try:
            deterministic = (
                analyze_normalized_telemetry(
                    normalized_csv=normalized_path,
                    case_dir=case_dir,
                    derived_dir=(
                        case_dir
                        / "derived"
                        / evidence_id
                    ),
                )
            )

            if isinstance(
                deterministic,
                dict,
            ):
                deterministic_checks = (
                    deterministic.get(
                        "checks",
                        {}
                    )
                )

                if isinstance(
                    deterministic_checks,
                    dict,
                ):
                    checks.update(
                        deterministic_checks
                    )

                for key, value in (
                    deterministic.items()
                ):
                    if key == "checks":
                        continue

                    extracted[key] = value

                if (
                    "tamper_assessment"
                    in deterministic
                ):
                    capabilities.append(
                        "tamper_assessment"
                    )

        except Exception as exc:
            limitations.append(
                "Deterministic telemetry analysis "
                "could not be completed: "
                + str(exc)
            )


    return EvidenceAnalysis(
        evidence_id=evidence_id,
        source_file=evidence_path.name,
        extension=".csv",
        evidence_class="telemetry",
        evidence_format="CSV_TELEMETRY",
        status="recovered",
        integrity=integrity,
        capabilities=sorted(
            set(capabilities)
        ),
        extracted=extracted,
        checks=checks,
        artifacts=artifacts,
        limitations=limitations,
        parser_name="pandas_csv",
    )
