
"""Read-only flight context for the AVERA Investigator Assistant."""

import json
from pathlib import Path
from decimal import Decimal, InvalidOperation

import pandas as pd

from visualization.flight_reconstruction import (
    discover_recordings,
    load_telemetry,
    valid_gps,
)
from visualization.flight_context import load_context


def build_flight_context(case_dir):

    case_dir = Path(case_dir).resolve()
    manifest_path = case_dir / "evidence_manifest.json"

    if not manifest_path.is_file():
        return pd.DataFrame()

    manifest = json.loads(manifest_path.read_text())

    if manifest.get("case_id") != case_dir.name:
        raise ValueError("Case identity mismatch.")

    root = case_dir.parent.parent
    recordings = discover_recordings(root, manifest)

    rows = []

    for record in recordings:

        entry = {
            "evidence_id": "FLIGHTCTX_" + record["evidence_id"],
            "source_evidence_id": record["evidence_id"],
            "recording_filename": record["filename"],
            "context_type": "Descriptive recovered telemetry",
            "context_status": "AVAILABLE",
        }

        try:
            df = load_telemetry(record["path"])
            gps = valid_gps(df)

            entry["recorded_sample_count"] = len(df)
            entry["displayable_gps_count"] = len(gps)

            entry["normalized_source"] = str(
                record["path"].relative_to(case_dir)
            )

            findings = record.get("findings", {})

            for field in [
                "time_semantics",
                "time_start",
                "time_end",
            ]:
                value = findings.get(field)
                if value is not None:
                    entry[field] = str(value)

            if not gps.empty:

                for field in ["latitude", "longitude"]:
                    entry[field + "_min"] = str(gps[field].min())
                    entry[field + "_max"] = str(gps[field].max())
                    entry[field + "_first"] = str(gps[field].iloc[0])
                    entry[field + "_last"] = str(gps[field].iloc[-1])

            raw, source = load_context(record, df)

            entry["decoder_alignment_verified"] = raw is not None

            if raw is None:
                entry["decoder_context_limitation"] = source
                rows.append(entry)
                continue

            source_path = Path(source).resolve()

            if not source_path.is_relative_to(case_dir):
                raise ValueError("Decoder source outside current case.")

            entry["decoder_source"] = str(
                source_path.relative_to(case_dir)
            )

            if "GPS:dateTimeStamp" in raw:

                stamps = raw["GPS:dateTimeStamp"].dropna()

                stamps = stamps.astype(str).str.strip()

                stamps = stamps[
                    stamps.str.contains(
                        r"(?:Z|[+-][0-9]{2}:?[0-9]{2})$",
                        regex=True
                    )
                ]

                parsed = pd.to_datetime(
                    stamps,
                    errors="coerce",
                    utc=True
                ).dropna()

                if not parsed.empty:
                    entry["decoded_gps_first_utc"] = (
                        parsed.iloc[0].isoformat()
                    )
                    entry["decoded_gps_last_utc"] = (
                        parsed.iloc[-1].isoformat()
                    )
                    entry["decoded_gps_timestamp_count"] = len(parsed)
                    entry["decoded_gps_coverage_seconds"] = str(
                        (parsed.max() - parsed.min()).total_seconds()
                    )

            battery = "BatteryInfo:cap_per:D"

            if battery in raw:

                values = pd.to_numeric(
                    raw[battery], errors="coerce"
                )

                valid = values.where(values.between(0, 100))
                positive = valid[valid > 0]

                if not positive.empty:

                    entry["battery_first_nonzero_pct"] = str(
                        positive.iloc[0]
                    )

                    entry["battery_last_nonzero_pct"] = str(
                        positive.iloc[-1]
                    )

                    entry["battery_min_nonzero_pct"] = str(
                        positive.min()
                    )

                    entry["battery_first_nonzero_source_row"] = int(
                        raw.loc[positive.index[0], "source_row"]
                    )

                    entry["battery_last_nonzero_source_row"] = int(
                        raw.loc[positive.index[-1], "source_row"]
                    )

                changes = valid.diff()
                transitions = changes[changes >= 10]

                entry["battery_review_increase_count"] = len(transitions)

                # Bound the supplied event detail.
                # Preserve the total count separately.
                selected = transitions.nlargest(5).sort_index()

                entry["battery_review_events_supplied"] = len(selected)

                for n, idx in enumerate(selected.index, 1):

                    prefix = f"battery_event_{n}_"

                    entry[prefix + "source_row"] = int(
                        raw.loc[idx, "source_row"]
                    )

                    entry[prefix + "previous_pct"] = str(
                        valid.shift(1).loc[idx]
                    )

                    entry[prefix + "current_pct"] = str(
                        valid.loc[idx]
                    )

                    entry[prefix + "increase_points"] = str(
                        changes.loc[idx]
                    )

                    entry[prefix + "relative_time"] = str(
                        raw.loc[idx, "Clock:offsetTime"]
                    )

                    for source_field, output_field in [
                        ("GPS:dateTimeStamp", "decoded_gps_timestamp"),
                        ("GPS:rawDate", "raw_date"),
                        ("BatteryInfo:temp:D", "temperature_raw"),
                        ("osd_data:flightTime", "flight_counter_raw"),
                    ]:
                        if source_field in raw:
                            value = raw.loc[idx, source_field]
                            if pd.notna(value):
                                entry[prefix + output_field] = str(value)

        except Exception as exc:

            entry = {
                "evidence_id": "FLIGHTCTX_" + record["evidence_id"],
                "source_evidence_id": record["evidence_id"],
                "recording_filename": record["filename"],
                "context_status": "UNAVAILABLE",
                "context_limitation": type(exc).__name__,
            }

        rows.append(entry)

    return pd.DataFrame(rows)


def context_verification_table(context):

    def restore(value):

        if pd.isna(value):
            return None

        if str(value) == "True":
            return True

        if str(value) == "False":
            return False

        try:
            number = Decimal(str(value))
            return number if number.is_finite() else None
        except (InvalidOperation, ValueError):
            return str(value)

    result = context.copy()

    for column in result.columns:
        if column != "evidence_id":
            result[column] = result[column].map(restore)

    return result
