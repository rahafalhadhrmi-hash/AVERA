import numpy as np
import pandas as pd

DATA = "Datasets testing/uav_ground_telemetry.csv"
OUTPUT = "gps_excursion_candidates.csv"

# Exploratory parameters; not validated.
MAX_SPEED = 100.0       # metres/second
MAX_DURATION = 300      # seconds
MIN_DURATION = 10       # seconds
MAX_RESIDUAL = 0.10     # relative jump cancellation error

df = pd.read_csv(DATA)
required = {"time", "latitude", "longitude"}

if not required.issubset(df.columns):
    raise ValueError("Missing GPS or timestamp columns")

t = df.time.to_numpy(dtype=float)
lat = df.latitude.to_numpy(dtype=float)
lon = df.longitude.to_numpy(dtype=float)

if not (
    np.isfinite(t).all()
    and np.isfinite(lat).all()
    and np.isfinite(lon).all()
    and np.all(np.diff(t) > 0)
):
    raise ValueError("Invalid coordinates or timestamps")

lat0 = np.radians(np.median(lat))

x = (lon - np.median(lon)) * 111320 * np.cos(lat0)
y = (lat - np.median(lat)) * 111320

position = np.column_stack([x, y])
step = np.diff(position, axis=0)
speed = np.linalg.norm(step, axis=1) / np.diff(t)

# Row index of the second observation in each jump.
jump_rows = np.flatnonzero(speed > MAX_SPEED) + 1

candidates = []

for i, start in enumerate(jump_rows):
    entry = step[start - 1]
    entry_norm = np.linalg.norm(entry)

    for end in jump_rows[i + 1:]:
        duration = t[end] - t[start]

        if duration > MAX_DURATION:
            break

        if duration < MIN_DURATION:
            continue

        exit_jump = step[end - 1]
        exit_norm = np.linalg.norm(exit_jump)

        if entry_norm == 0 or exit_norm == 0:
            continue

        opposition = np.dot(entry, exit_jump) / (
            entry_norm * exit_norm
        )

        cancellation_error = (
            np.linalg.norm(entry + exit_jump) / entry_norm
        )

        if opposition < -0.95 and cancellation_error < MAX_RESIDUAL:
            candidates.append({
                "start_row": int(start),
                "end_row_exclusive": int(end),
                "duration_seconds": float(duration),
                "entry_jump_m": float(entry_norm),
                "exit_jump_m": float(exit_norm),
                "opposition": float(opposition),
                "cancellation_error": float(cancellation_error),
            })

            # First matching return only.
            break

result = pd.DataFrame(
    candidates,
    columns=[
        "start_row",
        "end_row_exclusive",
        "duration_seconds",
        "entry_jump_m",
        "exit_jump_m",
        "opposition",
        "cancellation_error",
    ],
)

result.to_csv(OUTPUT, index=False)

print("Telemetry rows:", len(df))
print("Extreme GPS jumps:", len(jump_rows))
print("Candidate excursion intervals:", len(result))
print("\nCandidates:")
print(result.to_string(index=False))
print("\nSaved:", OUTPUT)
