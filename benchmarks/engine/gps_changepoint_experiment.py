import numpy as np
import pandas as pd
import ruptures as rpt

DATASET = "Datasets testing/uav_ground_telemetry.csv"
OUTPUT = "gps_changepoint_candidates.csv"

df = pd.read_csv(DATASET)
required = ["time", "latitude", "longitude"]
if not set(required).issubset(df.columns):
    raise ValueError("Missing required GPS columns")

t = df["time"].to_numpy(dtype=float)
lat = np.radians(df["latitude"].to_numpy(dtype=float))
lon = np.radians(df["longitude"].to_numpy(dtype=float))

if not np.all(np.isfinite(t)) or not np.all(np.isfinite(lat)) or not np.all(np.isfinite(lon)):
    raise ValueError("Invalid GPS or timestamp values")

dt = np.diff(t)
if np.any(dt <= 0):
    raise ValueError("Timestamps must be strictly increasing")

# Haversine distance between consecutive GPS observations
dlat = np.diff(lat)
dlon = np.diff(lon)
a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
)
distance = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
speed = distance / dt

# Compress extreme speeds for numerical stability.
signal = np.log1p(speed).reshape(-1, 1)

# Published change-point detection algorithm: PELT.
# These are initial experimental settings, NOT validated thresholds.
model = rpt.Pelt(model="l2", min_size=10, jump=20).fit(signal)
breakpoints = model.predict(pen=20)

# ruptures returns the final signal length as an endpoint.
candidate_rows = [
    int(point)
    for point in breakpoints
    if 0 < point < len(signal)
]

result = pd.DataFrame({
    "row_index": candidate_rows,
    "time": df.iloc[candidate_rows]["time"].to_numpy(),
    "latitude": df.iloc[candidate_rows]["latitude"].to_numpy(),
    "longitude": df.iloc[candidate_rows]["longitude"].to_numpy(),
})

result.to_csv(OUTPUT, index=False)

print("Total telemetry rows:", len(df))
print("GPS speed observations:", len(speed))
print("Detected change-point candidates:", len(result))
print("Output:", OUTPUT)
print("\nFirst 20 candidates:")
print(result.head(20).to_string(index=False))
