
"""Read-only interactive UAV recording replay."""

import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from visualization.flight_context import load_context


def render_flight_playback(record, df, gps):

    st.subheader("Flight Replay")

    if df.empty:
        st.info("No telemetry available.")
        return

    raw, source = load_context(record, df)

    key = "replay_" + str(record["path"])

    background = st.radio(
        "Replay map background",
        ["Offline", "Street map", "Satellite"],
        horizontal=True,
        key=key + "_background"
    )

    if background != "Offline":
        st.caption(
            "Online map tiles may disclose the viewed "
            "geographic area to the map provider."
        )

    def clean(value):
        if pd.isna(value):
            return None
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    gps_indices = set(gps.index)
    samples = []

    for i, (idx, row) in enumerate(df.iterrows()):

        context = raw.iloc[i] if raw is not None else {}

        samples.append({
            "row": clean(row.get("source_row", i)),
            "time": clean(row.get("timestamp")),
            "lat": clean(row.get("latitude")) if idx in gps_indices else None,
            "lon": clean(row.get("longitude")) if idx in gps_indices else None,
            "alt": clean(row.get("altitude_m")),
            "speed": clean(row.get("horizontal_speed_ms")),
            "vertical": clean(row.get("velocity_z_ms")),
            "battery": clean(context.get("BatteryInfo:cap_per:D")),
            "gps_time": clean(context.get("GPS:dateTimeStamp"))
        })

    fig = go.Figure()

    if not gps.empty:

        center = {
            "lat": float((gps.latitude.min() + gps.latitude.max()) / 2),
            "lon": float((gps.longitude.min() + gps.longitude.max()) / 2)
        }

        span = max(
            gps.latitude.max() - gps.latitude.min(),
            gps.longitude.max() - gps.longitude.min(),
            0.00001
        )

        zoom = float(np.clip(np.log2(360 / span) - 3.2, 1, 19))

        fig.add_trace(go.Scattermap(
            lat=gps.latitude.tolist(),
            lon=gps.longitude.tolist(),
            mode="markers",
            marker=dict(size=4, color="#38a9ff", opacity=0.65),
            name="Recorded positions"
        ))

        fig.add_trace(go.Scattermap(
            lat=[],
            lon=[],
            mode="markers",
            marker=dict(size=20, color="#ff9f1c"),
            name="Selected position"
        ))

        map_config = dict(
            center=center,
            zoom=zoom,
            style=(
                "open-street-map"
                if background == "Street map"
                else "white-bg"
            )
        )

        if background == "Satellite":
            map_config["layers"] = [{
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    "https://server.arcgisonline.com/"
                    "ArcGIS/rest/services/World_Imagery/"
                    "MapServer/tile/{z}/{y}/{x}"
                ],
                "sourceattribution": "Esri World Imagery"
            }]

        fig.update_layout(
            map=map_config,
            margin=dict(l=0, r=0, t=0, b=0),
            height=460,
            showlegend=False
        )

    def safe_json(value):
        return json.dumps(
            value, ensure_ascii=True, allow_nan=False
        ).replace("<", "\\u003c")

    data_json = safe_json(samples)
    figure_json = fig.to_json().replace("<", "\\u003c")
    has_gps = "true" if not gps.empty else "false"

    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #111827;
    color: #f8fafc;
}
.panel { padding: 14px; }
.metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 12px;
}
.metric {
    background: #1f2937;
    border-radius: 8px;
    padding: 12px;
}
.label { color: #aebbd0; font-size: 12px; }
.value { font-size: 20px; margin-top: 7px; }
.details {
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 10px;
}
#map {
    width: 100%;
    height: 460px;
    background: #1f2937;
    border-radius: 8px;
    overflow: hidden;
}
.controls {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
    margin-top: 12px;
}
button, select {
    border: 1px solid #526078;
    border-radius: 6px;
    background: #263449;
    color: white;
    padding: 9px 13px;
    cursor: pointer;
}
button:disabled { opacity: 0.45; cursor: default; }
#timeline { width: 100%; margin-top: 16px; }
#status { color: #93c5fd; font-size: 12px; }
@media(max-width: 550px) {
    .metrics { grid-template-columns: repeat(2, 1fr); }
}
</style>
</head>
<body>
<div class="panel">
    <div class="metrics">
        <div class="metric">
            <div class="label">Altitude</div>
            <div class="value" id="alt">—</div>
        </div>
        <div class="metric">
            <div class="label">Horizontal speed</div>
            <div class="value" id="speed">—</div>
        </div>
        <div class="metric">
            <div class="label">Battery</div>
            <div class="value" id="battery">—</div>
        </div>
        <div class="metric">
            <div class="label">Recorded time</div>
            <div class="value" id="time">—</div>
        </div>
    </div>

    <div class="details">
        <div id="gpsTime"></div>
        <div id="position"></div>
        <div id="vertical"></div>
        <div id="sample"></div>
    </div>

    <div id="map"></div>

    <div class="controls">
        <button id="play">Play</button>
        <button id="pause">Pause</button>
        <button id="restart">Restart</button>
        <select id="rate">
            <option value="0.5">0.5×</option>
            <option value="1" selected>1×</option>
            <option value="2">2×</option>
            <option value="4">4×</option>
        </select>
        <span id="status">Paused</span>
    </div>

    <input id="timeline" type="range" min="0" value="0" step="1">
    <div id="counter" class="details"></div>
</div>

<script>
__PLOTLY__
</script>

<script>
const samples = __DATA__;
const figure = __FIGURE__;
const hasGPS = __HAS_GPS__;

const el = id => document.getElementById(id);

let index = 0;
let timer = null;
let mapReady = false;

const timeline = el("timeline");
timeline.max = samples.length - 1;

function format(value, unit="", digits=2) {
    if (value === null || value === undefined) return "—";
    if (typeof value === "number") {
        return Number(value.toFixed(digits)) + unit;
    }
    return String(value);
}

function renderSample(i) {

    index = Math.max(0, Math.min(samples.length - 1, i));
    const s = samples[index];

    timeline.value = index;

    el("alt").textContent = format(s.alt, " m");
    el("speed").textContent = format(s.speed, " m/s");
    el("battery").textContent = format(s.battery, "%");
    el("time").textContent = format(s.time, "", 3);

    el("gpsTime").textContent =
        "Decoded GPS timestamp: " + (s.gps_time ?? "Unavailable");

    el("vertical").textContent =
        "Vertical speed: " + format(s.vertical, " m/s");

    const valid = s.lat !== null && s.lon !== null;

    el("position").textContent = valid
        ? "GPS: " + format(s.lat, "", 6) + ", " + format(s.lon, "", 6)
        : "GPS unavailable at this sample";

    el("sample").textContent = "Source row: " + (s.row ?? "Unavailable");

    el("counter").textContent =
        "Sample " + (index + 1).toLocaleString() +
        " of " + samples.length.toLocaleString();

    if (hasGPS && mapReady) {
        Plotly.restyle("map", {
            lat: [valid ? [s.lat] : []],
            lon: [valid ? [s.lon] : []]
        }, [1]);
    }
}

function pause() {
    if (timer !== null) {
        clearInterval(timer);
        timer = null;
    }
    el("status").textContent = "Paused";
    el("play").disabled = false;
    el("pause").disabled = true;
}

function play() {
    if (timer !== null) return;

    if (index >= samples.length - 1) {
        renderSample(0);
    }

    el("status").textContent = "Playing";
    el("play").disabled = true;
    el("pause").disabled = false;

    timer = setInterval(() => {
        const rate = Number(el("rate").value);

        const step = Math.max(
            1, Math.round(samples.length / 400 * rate)
        );

        renderSample(Math.min(samples.length - 1, index + step));

        if (index >= samples.length - 1) pause();

    }, 150);
}

el("play").onclick = play;
el("pause").onclick = pause;

el("restart").onclick = () => {
    pause();
    renderSample(0);
};

timeline.oninput = () => {
    pause();
    renderSample(Number(timeline.value));
};

if (hasGPS) {
    Plotly.newPlot(
        "map",
        figure.data,
        figure.layout,
        {responsive: true, displaylogo: false}
    ).then(() => {
        mapReady = true;
        renderSample(index);
    }).catch(() => {
        el("map").textContent = "Map rendering unavailable.";
    });
} else {
    el("map").style.height = "70px";
    el("map").textContent = "No usable GPS coordinates.";
}

pause();
renderSample(0);

window.addEventListener("pagehide", pause);
</script>
</body>
</html>
"""

    if getattr(getattr(st.context, "theme", None), "type", None) == "light":
        import re
        palette = {"#111827": "#f8fafc", "#f8fafc": "#172033", "#1f2937": "#e8eef6", "#aebbd0": "#475569", "#263449": "#e2e8f0", "color: white;": "color: #172033;", "#93c5fd": "#2459a6"}
        html = re.sub("|".join(map(re.escape, palette)), lambda m: palette[m.group()], html)
    html = html.replace("__DATA__", data_json)
    html = html.replace("__FIGURE__", figure_json)
    html = html.replace("__HAS_GPS__", has_gps)
    html = html.replace("__PLOTLY__", get_plotlyjs())

    components.html(
        html,
        height=850 if not gps.empty else 460,
        scrolling=True
    )

    st.caption(
        "Replay uses recorded samples only. Playback rates "
        "are relative to the visualization speed, not real time. "
        "The timeline permits exact sample inspection. "
        "Missing GPS positions are not interpolated."
    )

    st.caption(
        "Decoded GPS timestamps are not independently "
        "authenticated. Satellite imagery is not verified "
        "historical imagery."
    )
