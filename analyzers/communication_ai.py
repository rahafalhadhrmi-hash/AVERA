"""Experimental AI-assisted UAV communication anomaly detection.

Independent of deterministic forensic conclusions.
Ground-truth labels are never model inputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


FEATURES = [
    "rssi",
    "latency",
    "packets",
    "rssi_change",
    "latency_change",
    "packet_change",
    "rssi_rolling_std",
    "latency_rolling_std",
    "packet_rolling_std",
    "rssi_baseline_deviation",
    "latency_baseline_deviation",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct numerical features without using evaluation labels."""
    required = ["rssi", "latency", "packets"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing communication columns: {missing}")

    data = df[required].apply(pd.to_numeric, errors="coerce")

    features = data.copy()

    for col, prefix in [
        ("rssi", "rssi"),
        ("latency", "latency"),
        ("packets", "packet"),
    ]:
        series = data[col]

        features[f"{prefix}_change"] = series.diff().abs()

        features[f"{prefix}_rolling_std"] = (
            series.rolling(20, min_periods=5).std()
        )

    for col in ["rssi", "latency"]:
        baseline = (
            data[col]
            .shift(1)
            .rolling(100, min_periods=20)
            .median()
        )

        features[f"{col}_baseline_deviation"] = (
            data[col] - baseline
        ).abs()

    return features[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )


def analyze_communication_ai(
    csv_path,
    output_dir,
    *,
    training_csv_path=None,
    contamination=0.01,
    random_state=42,
):
    """Run experimental AI detection.

    A separate training CSV is mandatory to avoid training
    on the benchmark being evaluated.
    """
    if training_csv_path is None:
        raise ValueError(
            "Provide a separate, representative training CSV. "
            "Training on the evaluation CSV is disabled."
        )

    csv_path = Path(csv_path).resolve()
    training_csv_path = Path(training_csv_path).resolve()
    output_dir = Path(output_dir)

    if csv_path == training_csv_path:
        raise ValueError(
            "Training and evaluation files must be different."
        )

    if not (0 < contamination < 0.5):
        raise ValueError("contamination must be between 0 and 0.5")

    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation = pd.read_csv(csv_path)
    training = pd.read_csv(training_csv_path)

    # Explicit feature allowlist: labels and metadata are excluded.
    x_train = build_features(training)
    x_test = build_features(evaluation)

    if len(x_train) < 100:
        raise ValueError(
            "At least 100 training observations are required."
        )

    medians = x_train.median().fillna(0)

    x_train = x_train.fillna(medians)
    x_test = x_test.fillna(medians)

    scaler = RobustScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(x_train_scaled)

    scores = -model.decision_function(x_test_scaled)
    flags = model.predict(x_test_scaled) == -1

    findings = pd.DataFrame({
        "row_index": np.arange(len(evaluation)),
        "ai_anomaly_score": scores,
        "ai_suspected_anomaly": flags,
        "ai_model": "IsolationForest",
    })

    path = output_dir / "communication_ai_findings.csv"
    findings.to_csv(path, index=False)

    return {
        "status": "experimental",
        "model": "IsolationForest",
        "rows_analyzed": len(findings),
        "ai_suspected_rows": int(flags.sum()),
        "findings_path": str(path),
    }
