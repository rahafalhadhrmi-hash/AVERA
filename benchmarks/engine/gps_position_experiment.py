import numpy as np
import pandas as pd
import ruptures as rpt

df = pd.read_csv("Datasets testing/uav_ground_telemetry.csv")

lat = df["latitude"].to_numpy(dtype=float)
lon = df["longitude"].to_numpy(dtype=float)

# Convert geographic coordinates to local metre offsets.
lat0 = np.radians(np.median(lat))
x = (lon - np.median(lon)) * 111320 * np.cos(lat0)
y = (lat - np.median(lat)) * 111320

signal = np.column_stack((x, y))

# Coarse exploratory segmentation, not validated parameters.
model = rpt.Pelt(model="l2", min_size=20, jump=20).fit(signal)
breakpoints = model.predict(pen=100000)

points = [int(p) for p in breakpoints if p < len(df)]

print("Rows:", len(df))
print("Position change points:", len(points))
print("First 30:", points[:30])

pd.DataFrame({
    "row_index": points,
    "time": df.iloc[points]["time"].to_numpy()
}).to_csv("gps_position_candidates.csv", index=False)
