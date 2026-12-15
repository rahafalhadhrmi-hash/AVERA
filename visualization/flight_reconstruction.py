"""Read-only visualization of recovered UAV telemetry."""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


def discover_recordings(project_root, manifest):
    root = Path(project_root).resolve()
    case_dir = (root / "cases" / manifest["case_id"]).resolve()
    recordings = []

    for item in manifest.get("evidence_items", []):
        analysis = item.get("analysis", {})
        artifacts = analysis.get("artifacts", {})
        source = artifacts.get("normalized_telemetry_csv")

        if not source:
            continue

        path = Path(source)

        if not path.is_absolute():
            path = root / path

        path = path.resolve()

        if not path.is_relative_to(case_dir):
            continue

        if not path.is_file():
            continue

        recordings.append({
            "evidence_id": item["evidence_id"],
            "filename": item.get("original_filename", path.name),
            "path": path,
            "findings": analysis.get("extracted", {}),
        })

    return recordings


def load_telemetry(path):
    df = pd.read_csv(path)

    for col in [
        "latitude", "longitude", "altitude_m",
        "horizontal_speed_ms", "velocity_z_ms", "heading"
    ]:
        if col in df:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

    return df


def valid_gps(df):
    if not {"latitude", "longitude"}.issubset(df.columns):
        return df.iloc[0:0].copy()

    mask = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & ~(
            (df["latitude"] == 0)
            & (df["longitude"] == 0)
        )
    )

    return df.loc[mask].copy()


def render_flight_reconstruction(project_root, manifest):

    st.header("Flight Reconstruction")

    st.caption(
        "Interactive visualization of recovered telemetry. "
        "Recordings are displayed separately."
    )

    recordings = discover_recordings(project_root, manifest)

    if not recordings:
        st.info("No registered normalized telemetry is available.")
        return

    selected = st.selectbox(
        "Select recovered recording",
        range(len(recordings)),
        format_func=lambda i: (
            recordings[i]["filename"]
            + " | "
            + recordings[i]["evidence_id"]
        ),
        key="flight_recording_" + manifest["case_id"]
    )

    record = recordings[selected]
    df = load_telemetry(record["path"])
    gps = valid_gps(df)
    findings = record["findings"]

    a, b, c = st.columns(3)

    a.metric("Recovered recordings", len(recordings))
    b.metric("Telemetry rows", f"{len(df):,}")
    c.metric("Displayable GPS rows", f"{len(gps):,}")

    st.caption(
        "Evidence ID: " + record["evidence_id"]
    )

    st.write(
        "Deterministic assessment:",
        findings.get("tamper_assessment", "Unavailable")
    )

    with st.expander("Flight History & Context", expanded=False):
        try:
            from visualization.flight_context import render_flight_context
            render_flight_context(record, df, gps)
        except Exception as exc:
            st.warning(f"Context unavailable: {exc}")

    map_tab, three_d, telemetry, playback = st.tabs([
        "Flight Map",
        "3D Reconstruction",
        "Telemetry",
        "Flight Playback"
    ])

    with map_tab:

        if gps.empty:
            st.info(
                "No usable GPS coordinates. "
                "Geographic reconstruction is unavailable."
            )
        else:
            basemap = st.radio(
                "Map background",
                ["Offline", "Street map", "Satellite"],
                horizontal=True,
                key="basemap_" + manifest["case_id"]
            )

            styles = {
                "Offline": "white-bg",
                "Street map": "open-street-map",
                "Satellite": "white-bg"
            }

            if basemap != "Offline":
                st.caption(
                    "Online map tiles require internet access "
                    "and may disclose the viewed geographic area "
                    "to the map provider."
                )

            lat_span = gps["latitude"].max() - gps["latitude"].min()
            lon_span = gps["longitude"].max() - gps["longitude"].min()

            span = max(lat_span, lon_span, 0.00001)
            zoom = float(np.clip(
                np.log2(360 / span) - 3.2, 1, 18
            ))

            fig = px.scatter_map(
                gps,
                lat="latitude",
                lon="longitude",
                color=(
                    "altitude_m"
                    if "altitude_m" in gps
                    and gps["altitude_m"].notna().any()
                    else None
                ),
                color_continuous_scale="Turbo",
                center={
                    "lat": float((gps["latitude"].min() + gps["latitude"].max()) / 2),
                    "lon": float((gps["longitude"].min() + gps["longitude"].max()) / 2)
                },
                zoom=zoom,
                height=550,
                map_style=styles[basemap]
            )

            fig.update_traces(
                marker={"size": 6, "opacity": 0.85}
            )

            if basemap == "Satellite":
                fig.update_layout(
                    map_layers=[{
                        "below": "traces",
                        "sourcetype": "raster",
                        "maxzoom": 18,
                        "source": [
                            "https://server.arcgisonline.com/"
                            "ArcGIS/rest/services/World_Imagery/"
                            "MapServer/tile/{z}/{y}/{x}"
                        ],
                        "sourceattribution": "Esri World Imagery"
                    }]
                )

            for position, label, color in [
                (gps.iloc[0], "First GPS sample", "green"),
                (gps.iloc[-1], "Last GPS sample", "red")
            ]:
                fig.add_trace(go.Scattermap(
                    lat=[position["latitude"]],
                    lon=[position["longitude"]],
                    mode="markers",
                    marker=dict(size=15, color=color),
                    name=label
                ))

            fig.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                legend=dict(orientation="h")
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

            st.caption(
                "Markers represent recorded GPS samples. "
                "First and last GPS samples do not necessarily "
                "represent takeoff and landing."
            )

    with playback:
        try:
            from visualization.flight_playback import render_flight_playback
            render_flight_playback(record, df, gps)
        except Exception as exc:
            st.warning(f"Playback unavailable: {exc}")

    with three_d:

        if gps.empty or "altitude_m" not in gps:
            st.info("Insufficient GPS or altitude data.")
        else:
            spatial = gps.dropna(subset=["altitude_m"])

            if spatial.empty:
                st.info("No usable combined GPS and altitude.")
            else:
                lat0 = spatial["latitude"].iloc[0]
                lon0 = spatial["longitude"].iloc[0]

                east = (
                    (spatial["longitude"] - lon0 + 180)
                    % 360 - 180
                ) * 111320 * np.cos(np.radians(lat0))

                north = (
                    spatial["latitude"] - lat0
                ) * 111320

                fig = go.Figure(
                    go.Scatter3d(
                        x=east,
                        y=north,
                        z=spatial["altitude_m"],
                        mode="markers",
                        marker=dict(
                            size=2,
                            color=spatial["altitude_m"],
                            colorscale="Viridis",
                            colorbar=dict(title="Altitude (m)")
                        )
                    )
                )

                fig.update_layout(
                    height=600,
                    scene=dict(
                        xaxis_title="Approx. east (m)",
                        yaxis_title="Approx. north (m)",
                        zaxis_title="Recorded altitude (m)",
                        aspectmode="data"
                    )
                )

                st.plotly_chart(
                    fig, use_container_width=True
                )

                st.caption(
                    "Approximate local coordinate projection. "
                    "Altitude retains its source reference. "
                    "No missing positions are reconstructed."
                )

    with telemetry:

        plot_df = df.copy()
        plot_df["record_index"] = np.arange(len(df))

        for field, label in [
            ("altitude_m", "Recorded altitude (m)"),
            ("horizontal_speed_ms", "Horizontal speed (m/s)"),
            ("velocity_z_ms", "Vertical speed (m/s)"),
            ("heading", "Recorded heading")
        ]:
            if field not in plot_df:
                continue

            if not plot_df[field].notna().any():
                continue

            fig = px.line(
                plot_df,
                x="record_index",
                y=field,
                title=label
            )

            fig.update_traces(connectgaps=False)

            fig.update_layout(
                height=300,
                xaxis_title="Recording sample index",
                yaxis_title=label
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        if "flight_state" in df:
            st.subheader("Recorded flight states")
            st.dataframe(
                df["flight_state"].value_counts()
                .rename_axis("State")
                .reset_index(name="Samples"),
                use_container_width=True
            )

    st.caption(
        "Visualization is derived from recovered telemetry "
        "and does not modify original evidence or "
        "deterministic forensic findings."
    )
