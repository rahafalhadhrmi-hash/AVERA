"""Read-only contextual examination of aligned DatCon telemetry."""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


FIELDS = {
    "BatteryInfo:cap_per:D": "Battery percentage (%)",
    "BatteryInfo:temp:D": "Battery temperature (raw)",
    "BatteryInfo:I:D": "Battery current (raw)",
    "BatteryInfo:vol_t:D": "Battery voltage field (raw)",
    "BatteryInfo:r_cap:D": "Remaining capacity (raw)",
    "BatteryInfo:f_cap:D": "Full capacity (raw)",
    "BatteryInfo:l_cell:D": "Cell voltage field (raw)",
    "osd_data:flightTime": "Flight-time counter (raw)"
}


def load_context(record, normalized):

    source = Path(record["path"]).resolve()
    eid = record["evidence_id"]

    candidates = []
    evidence_root = None

    for folder in source.parents:
        if folder.name != eid:
            continue

        evidence_root = folder.resolve()

        decoder_dirs = [
            folder / "datcon_decoder_outputs",
            folder / "derived" / eid / "datcon_decoder_outputs"
        ]

        for decoder in decoder_dirs:
            if decoder.is_dir():
                candidates.extend(
                    p.resolve()
                    for p in decoder.glob("artifact_*.csv")
                    if p.is_file()
                )

        break

    candidates = sorted(set(candidates))

    if evidence_root is None or len(candidates) != 1:
        return None, "Unique DatCon source unavailable."

    raw_path = candidates[0]

    if not raw_path.is_relative_to(evidence_root):
        return None, "Source path validation failed."

    columns = pd.read_csv(raw_path, nrows=0).columns

    wanted = [
        "Clock:offsetTime",
        "GPS:dateTimeStamp",
        "GPS:rawDate",
        "GPS:rawTime",
        "BatteryStatus:volVerylow",
        *FIELDS.keys()
    ]

    available = [c for c in wanted if c in columns]

    raw = pd.read_csv(
        raw_path,
        usecols=available,
        low_memory=False
    )

    required = {"source_row", "timestamp"}

    if not required.issubset(normalized.columns):
        return None, "Source-row references unavailable."

    if "Clock:offsetTime" not in raw:
        return None, "Decoder time reference unavailable."

    if len(raw) != len(normalized):
        return None, "Row count mismatch."

    aligned = (
        np.array_equal(
            normalized["source_row"].to_numpy(),
            np.arange(len(raw))
        )
        and np.allclose(
            pd.to_numeric(raw["Clock:offsetTime"], errors="coerce"),
            pd.to_numeric(normalized["timestamp"], errors="coerce"),
            atol=0.000001,
            rtol=0,
            equal_nan=True
        )
    )

    if not aligned:
        return None, "Source-row alignment failed."

    raw["source_row"] = normalized["source_row"].to_numpy()

    return raw, str(raw_path)


def render_flight_context(record, normalized, gps):

    st.subheader("Flight History & Context")

    findings = record["findings"]

    st.caption(
        "Evidence ID: " + record["evidence_id"]
    )

    st.write(
        "Time reference:",
        findings.get("time_semantics", "Not established")
    )

    a, b = st.columns(2)

    a.metric(
        "Recorded start",
        str(findings.get("time_start", "Unavailable"))
    )

    b.metric(
        "Recorded end",
        str(findings.get("time_end", "Unavailable"))
    )

    if not gps.empty:
        st.markdown("**Recorded geographic context**")

        a, b = st.columns(2)

        a.metric(
            "Mean latitude",
            f'{gps["latitude"].mean():.6f}'
        )

        b.metric(
            "Mean longitude",
            f'{gps["longitude"].mean():.6f}'
        )

        st.dataframe(
            pd.DataFrame([
                {
                    "Position": "First GPS sample",
                    "Latitude": gps.iloc[0]["latitude"],
                    "Longitude": gps.iloc[0]["longitude"]
                },
                {
                    "Position": "Last GPS sample",
                    "Latitude": gps.iloc[-1]["latitude"],
                    "Longitude": gps.iloc[-1]["longitude"]
                }
            ]),
            use_container_width=True
        )

        st.caption(
            "Satellite imagery is geographic context, "
            "not verified historical imagery."
        )

    raw, source = load_context(record, normalized)

    if raw is None:
        st.info(source)
        return

    st.caption("Decoder source: " + source)
    st.caption("Source-row and relative-time alignment verified.")

    if "GPS:dateTimeStamp" in raw:

        st.markdown("**Historical GPS timestamps**")

        timestamps = pd.to_datetime(
            raw["GPS:dateTimeStamp"],
            errors="coerce",
            utc=True
        ).dropna()

        if not timestamps.empty:

            a, b = st.columns(2)

            a.write("First decoded GPS timestamp")
            a.code(str(timestamps.iloc[0]))

            b.write("Last decoded GPS timestamp")
            b.code(str(timestamps.iloc[-1]))

            st.metric(
                "Timestamp coverage",
                str(timestamps.max() - timestamps.min())
            )

            st.caption(
                "Decoder-reported UTC timestamps. "
                "Not independently authenticated. "
                "Coverage is not airborne flight duration."
            )

        else:
            st.info("No usable decoded GPS timestamps.")

    if "GPS:rawDate" in raw:

        dates = raw["GPS:rawDate"].dropna()

        st.write(
            "Distinct raw GPS date values:",
            dates.unique().tolist()
        )

        st.caption(
            "Raw dates may contain initialization or "
            "invalid values. They are not automatically "
            "accepted as historical flight dates."
        )

    battery = "BatteryInfo:cap_per:D"

    if battery in raw:

        st.markdown("**Battery telemetry**")

        values = pd.to_numeric(
            raw[battery], errors="coerce"
        )

        valid = values[values.between(0, 100)]
        positive = valid[valid > 0]

        if not positive.empty:

            a, b, c = st.columns(3)

            a.metric(
                "First nonzero reading",
                f"{positive.iloc[0]:g}%"
            )

            b.metric(
                "Last nonzero reading",
                f"{positive.iloc[-1]:g}%"
            )

            c.metric(
                "Lowest nonzero reading",
                f"{positive.min():g}%"
            )

        st.caption(
            "Nonzero summaries exclude zero readings "
            "only for presentation. All raw readings "
            "remain visible in the charts."
        )

    available = [
        c for c in FIELDS
        if c in raw and raw[c].notna().any()
    ]

    if available:

        field = st.selectbox(
            "Operational telemetry",
            available,
            format_func=lambda c: FIELDS[c],
            key="context_field_" + record["evidence_id"]
        )

        fig = px.scatter(
            raw,
            x="Clock:offsetTime",
            y=field,
            labels={
                "Clock:offsetTime": "Relative recording time (s)",
                field: FIELDS[field]
            },
            hover_data=["source_row"]
        )

        fig.update_traces(marker=dict(size=3))
        fig.update_layout(height=350)

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Recorded samples only. No interpolation. "
            "Unconfirmed engineering units remain raw."
        )

    if battery in raw:

        st.markdown("**Battery reading transitions**")

        values = pd.to_numeric(
            raw[battery], errors="coerce"
        )

        change = values.diff()

        events = raw.loc[change >= 10].copy()

        if not events.empty:

            events["Previous battery (%)"] = (
                values.shift(1).loc[events.index]
            )

            events["Change (percentage points)"] = (
                change.loc[events.index]
            )

            display = [
                "source_row",
                "Clock:offsetTime",
                "Previous battery (%)",
                battery,
                "Change (percentage points)",
                "GPS:dateTimeStamp",
                "GPS:rawDate",
                "BatteryInfo:temp:D",
                "osd_data:flightTime"
            ]

            st.dataframe(
                events[[c for c in display if c in events]],
                use_container_width=True
            )

        else:
            st.info("No battery increases of 10 points or more.")

        st.caption(
            "Descriptive review filter only. "
            "Not a validated tamper detection rule. "
            "Transitions may include initialization, "
            "restart or battery replacement."
        )
