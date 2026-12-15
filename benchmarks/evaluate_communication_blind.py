
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


import os
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BENCHMARK_DIR / "engine"

sys.path.insert(0, str(ENGINE_DIR))

DATASETS_ROOT = Path(os.environ.get(
    "AVERA_DATASETS",
    str(BENCHMARK_DIR.parent.parent / "AVERA_Datasets")
)).expanduser().resolve()

ORIGINAL_DATASETS = DATASETS_ROOT / "Original_Datasets"
SYNTHETIC_DATASETS = DATASETS_ROOT / "Synthetic_Tampering"

RUN_ROOT = Path(os.environ.get(
    "AVERA_BENCHMARK_OUTPUT",
    str(BENCHMARK_DIR / "runs")
)).expanduser().resolve()

from communication_analyzer import (
    analyze_communication_csv,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def _safe_div(
    numerator: int,
    denominator: int,
):
    if denominator == 0:
        return None
    return numerator / denominator


def _segments_from_binary(
    mask: pd.Series,
):
    values = (
        mask.fillna(False)
        .astype(bool)
        .to_numpy()
    )

    segments = []
    start = None

    for index, value in enumerate(values):

        if value and start is None:
            start = index

        if (
            not value
            and start is not None
        ):
            segments.append(
                (
                    start,
                    index - 1,
                )
            )
            start = None

    if start is not None:
        segments.append(
            (
                start,
                len(values) - 1,
            )
        )

    return segments


def _multiclass_attack_segments(
    labels: pd.Series,
    normal_label=0,
):
    values = labels.to_numpy()

    segments = []

    start = None
    current_label = None

    for index, value in enumerate(values):

        if value == normal_label:

            if start is not None:
                segments.append(
                    {
                        "label":
                            current_label,
                        "start_row":
                            start,
                        "end_row":
                            index - 1,
                    }
                )

                start = None
                current_label = None

            continue

        if start is None:

            start = index
            current_label = value
            continue

        if value != current_label:

            segments.append(
                {
                    "label":
                        current_label,
                    "start_row":
                        start,
                    "end_row":
                        index - 1,
                }
            )

            start = index
            current_label = value

    if start is not None:
        segments.append(
            {
                "label":
                    current_label,
                "start_row":
                    start,
                "end_row":
                    len(values) - 1,
            }
        )

    return segments


def evaluate_blind(
    csv_path,
    output_dir,
    *,
    label_column="label",
    normal_label=0,
):
    """
    Two-phase protocol.

    Phase 1:
      Run the analyzer without loading label values and lock predictions.

    Phase 2:
      Only after predictions are saved and hashed, load the label column
      for evaluation.
    """

    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis_dir = (
        output_dir
        / "blind_analysis"
    )

    # -----------------------------------------------------
    # PHASE 1 — LABEL-BLIND ANALYSIS
    # -----------------------------------------------------

    result = analyze_communication_csv(
        csv_path,
        analysis_dir,
        hidden_columns=(label_column,),
    )

    row_findings_path = Path(
        result[
            "row_findings_path"
        ]
    )

    events_path = Path(
        result[
            "events_path"
        ]
    )

    prediction_sha256 = _sha256_file(
        row_findings_path
    )

    event_sha256 = _sha256_file(
        events_path
    )

    findings = pd.read_csv(
        row_findings_path
    )

    predictions = (
        findings[
            "predicted_anomaly"
        ]
        .astype(bool)
        .copy()
    )

    # Explicitly freeze the prediction vector before label loading.
    locked_predictions = predictions.to_numpy(
        dtype=bool,
        copy=True,
    )

    # -----------------------------------------------------
    # PHASE 2 — LABELS MAY NOW BE LOADED
    # -----------------------------------------------------

    header = pd.read_csv(
        csv_path,
        nrows=0,
    )

    if label_column not in header.columns:
        raise ValueError(
            f"Label column not found: {label_column}"
        )

    labels = pd.read_csv(
        csv_path,
        usecols=[
            label_column,
        ],
    )[label_column]

    if len(labels) != len(
        locked_predictions
    ):
        raise ValueError(
            "Prediction and label row counts differ."
        )

    actual_attack = (
        labels != normal_label
    ).to_numpy(dtype=bool)

    predicted_attack = (
        locked_predictions
    )

    tp = int(
        np.sum(
            predicted_attack
            & actual_attack
        )
    )

    fp = int(
        np.sum(
            predicted_attack
            & ~actual_attack
        )
    )

    tn = int(
        np.sum(
            ~predicted_attack
            & ~actual_attack
        )
    )

    fn = int(
        np.sum(
            ~predicted_attack
            & actual_attack
        )
    )

    precision = _safe_div(
        tp,
        tp + fp,
    )

    recall = _safe_div(
        tp,
        tp + fn,
    )

    specificity = _safe_div(
        tn,
        tn + fp,
    )

    accuracy = _safe_div(
        tp + tn,
        len(labels),
    )

    f1 = (
        None
        if (
            precision is None
            or recall is None
            or precision + recall == 0
        )
        else (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )
    )

    fpr = _safe_div(
        fp,
        fp + tn,
    )

    # -----------------------------------------------------
    # PER-LABEL ROW DETECTION
    # -----------------------------------------------------

    per_label_rows = []

    for value in sorted(
        labels.dropna().unique().tolist()
    ):

        mask = (
            labels == value
        ).to_numpy()

        total = int(
            np.sum(mask)
        )

        flagged = int(
            np.sum(
                predicted_attack
                & mask
            )
        )

        per_label_rows.append(
            {
                "label":
                    value,
                "row_count":
                    total,
                "flagged_rows":
                    flagged,
                "row_detection_rate":
                    _safe_div(
                        flagged,
                        total,
                    ),
                "is_normal_label":
                    bool(
                        value
                        == normal_label
                    ),
            }
        )

    per_label_df = pd.DataFrame(
        per_label_rows
    )

    per_label_path = (
        output_dir
        / "communication_per_label_results.csv"
    )

    per_label_df.to_csv(
        per_label_path,
        index=False,
    )

    # -----------------------------------------------------
    # EVENT-LEVEL EVALUATION
    # -----------------------------------------------------

    predicted_events = pd.read_csv(
        events_path
    )

    true_segments = (
        _multiclass_attack_segments(
            labels,
            normal_label=normal_label,
        )
    )

    true_event_rows = []

    for event_number, segment in enumerate(
        true_segments,
        start=1,
    ):

        start = int(
            segment[
                "start_row"
            ]
        )

        end = int(
            segment[
                "end_row"
            ]
        )

        detected_by = []

        for _, predicted_event in (
            predicted_events.iterrows()
        ):

            predicted_start = int(
                predicted_event[
                    "context_start_row"
                ]
            )

            predicted_end = int(
                predicted_event[
                    "context_end_row"
                ]
            )

            overlaps = not (
                predicted_end < start
                or predicted_start > end
            )

            if overlaps:
                detected_by.append(
                    str(
                        predicted_event[
                            "evidence_id"
                        ]
                    )
                )

        true_event_rows.append(
            {
                "true_event_id":
                    f"ATTACK{event_number:03d}",
                "label":
                    segment[
                        "label"
                    ],
                "start_row":
                    start,
                "end_row":
                    end,
                "row_count":
                    end - start + 1,
                "detected":
                    bool(detected_by),
                "detected_by":
                    json.dumps(
                        detected_by
                    ),
            }
        )

    true_event_df = pd.DataFrame(
        true_event_rows
    )

    true_events_path = (
        output_dir
        / "communication_true_event_results.csv"
    )

    true_event_df.to_csv(
        true_events_path,
        index=False,
    )

    predicted_event_rows = []

    for _, predicted_event in (
        predicted_events.iterrows()
    ):

        start = int(
            predicted_event[
                "context_start_row"
            ]
        )

        end = int(
            predicted_event[
                "context_end_row"
            ]
        )

        overlapping_true_ids = []

        for true_row in true_event_rows:

            overlaps = not (
                end
                < int(
                    true_row[
                        "start_row"
                    ]
                )
                or start
                > int(
                    true_row[
                        "end_row"
                    ]
                )
            )

            if overlaps:
                overlapping_true_ids.append(
                    true_row[
                        "true_event_id"
                    ]
                )

        predicted_event_rows.append(
            {
                "evidence_id":
                    predicted_event[
                        "evidence_id"
                    ],
                "context_start_row":
                    start,
                "context_end_row":
                    end,
                "overlaps_attack_event":
                    bool(
                        overlapping_true_ids
                    ),
                "overlapping_true_events":
                    json.dumps(
                        overlapping_true_ids
                    ),
            }
        )

    predicted_event_eval_df = pd.DataFrame(
        predicted_event_rows
    )

    predicted_event_eval_path = (
        output_dir
        / "communication_predicted_event_results.csv"
    )

    predicted_event_eval_df.to_csv(
        predicted_event_eval_path,
        index=False,
    )

    true_event_count = int(
        len(true_event_df)
    )

    true_event_detected = int(
        true_event_df[
            "detected"
        ].sum()
    ) if true_event_count else 0

    predicted_event_count = int(
        len(
            predicted_event_eval_df
        )
    )

    predicted_event_supported = int(
        predicted_event_eval_df[
            "overlaps_attack_event"
        ].sum()
    ) if predicted_event_count else 0

    event_recall = _safe_div(
        true_event_detected,
        true_event_count,
    )

    event_precision = _safe_div(
        predicted_event_supported,
        predicted_event_count,
    )

    summary = {
        "protocol": (
            "Predictions were generated and hashed before "
            "the label column was loaded for evaluation."
        ),
        "label_column":
            label_column,
        "normal_label":
            normal_label,
        "analyzer_hidden_values_loaded":
            result[
                "summary"
            ][
                "hidden_values_loaded_by_analyzer"
            ],
        "prediction_artifact_sha256":
            prediction_sha256,
        "event_artifact_sha256":
            event_sha256,
        "rows":
            int(
                len(labels)
            ),
        "actual_attack_rows":
            int(
                actual_attack.sum()
            ),
        "predicted_anomaly_rows":
            int(
                predicted_attack.sum()
            ),
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "false_positive_rate": fpr,
        },
        "event_metrics": {
            "true_attack_events":
                true_event_count,
            "detected_attack_events":
                true_event_detected,
            "predicted_anomaly_events":
                predicted_event_count,
            "predicted_events_overlapping_attack":
                predicted_event_supported,
            "event_recall":
                event_recall,
            "event_precision":
                event_precision,
        },
        "artifacts": {
            "blind_analysis_summary":
                result[
                    "summary_path"
                ],
            "row_findings":
                str(
                    row_findings_path
                ),
            "communication_events":
                str(
                    events_path
                ),
            "per_label_results":
                str(
                    per_label_path
                ),
            "true_event_results":
                str(
                    true_events_path
                ),
            "predicted_event_results":
                str(
                    predicted_event_eval_path
                ),
        },
    }

    summary_path = (
        output_dir
        / "communication_blind_evaluation.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return {
        "summary": summary,
        "summary_path": str(
            summary_path
        ),
        "per_label": per_label_df,
        "true_events": true_event_df,
        "predicted_events": (
            predicted_event_eval_df
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Blindly analyze UAV communication telemetry, "
            "then evaluate against a hidden label column."
        )
    )

    parser.add_argument(
        "csv_path",
    )

    parser.add_argument(
        "--output-dir",
        default="communication_evaluation",
    )

    parser.add_argument(
        "--label-column",
        default="label",
    )

    parser.add_argument(
        "--normal-label",
        default="0",
    )

    args = parser.parse_args()

    normal_label = args.normal_label

    try:
        normal_label = int(
            normal_label
        )
    except ValueError:
        try:
            normal_label = float(
                normal_label
            )
        except ValueError:
            pass

    result = evaluate_blind(
        args.csv_path,
        args.output_dir,
        label_column=args.label_column,
        normal_label=normal_label,
    )

    print(
        json.dumps(
            result[
                "summary"
            ],
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
