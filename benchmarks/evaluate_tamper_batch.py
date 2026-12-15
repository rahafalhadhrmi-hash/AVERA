from pathlib import Path
import json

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

from tamper_assessment import assess_telemetry


DATASET = SYNTHETIC_DATASETS

OUTPUT_DIR = RUN_ROOT / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def assessment_to_binary(assessment):
    """
    Primary evaluation mapping.

    True  = DroneTrace predicts tampering/suspicion.
    False = DroneTrace does not predict tampering.
    None  = insufficient evidence; excluded from
            binary confusion-matrix metrics.
    """

    if assessment in {
        "SUSPICIOUS",
        "STRONGLY_SUSPICIOUS",
    }:
        return True

    if assessment in {
        "NO_DETERMINISTIC_TAMPER_INDICATORS",
        "ANOMALY_DETECTED",
    }:
        return False

    return None


def read_ground_truth(label_path):
    """
    Ground truth is read ONLY AFTER the DroneTrace
    prediction has already been generated.
    """

    labels = pd.read_csv(
        label_path
    )

    if "label" not in labels.columns:
        return None, None

    values = pd.to_numeric(
        labels["label"],
        errors="coerce",
    ).fillna(0)

    tampered = bool(
        (values != 0).any()
    )

    tampered_rows = int(
        (values != 0).sum()
    )

    return (
        tampered,
        tampered_rows,
    )


def safe_divide(a, b):
    return (
        a / b
        if b
        else None
    )


def main():

    telemetry_files = sorted(
        DATASET.rglob(
            "decoded_flightlog.csv"
        )
    )

    print(
        f"Found {len(telemetry_files)} cases."
    )

    predictions = []

    # -------------------------------------------------
    # STAGE 1:
    # EXAMINATION WITHOUT GROUND TRUTH
    # -------------------------------------------------

    for index, telemetry_path in enumerate(
        telemetry_files,
        start=1,
    ):

        try:

            df = pd.read_csv(
                telemetry_path
            )

            result = assess_telemetry(
                df,
                allow_numeric_time=False,
            )

            assessment = result[
                "assessment"
            ]

            predicted_tampered = (
                assessment_to_binary(
                    assessment
                )
            )

            predictions.append(
                {
                    "telemetry_path":
                        str(
                            telemetry_path
                        ),

                    "assessment":
                        assessment,

                    "predicted_tampered":
                        predicted_tampered,

                    "flagged_rule_count":
                        result.get(
                            "flagged_rule_count"
                        ),

                    "families_flagged":
                        json.dumps(
                            result.get(
                                "families_flagged",
                                [],
                            )
                        ),

                    "high_severity_families":
                        json.dumps(
                            result.get(
                                "high_severity_families",
                                [],
                            )
                        ),

                    "error":
                        None,
                }
            )

        except Exception as exc:

            predictions.append(
                {
                    "telemetry_path":
                        str(
                            telemetry_path
                        ),

                    "assessment":
                        "ERROR",

                    "predicted_tampered":
                        None,

                    "flagged_rule_count":
                        None,

                    "families_flagged":
                        "[]",

                    "high_severity_families":
                        "[]",

                    "error":
                        str(exc),
                }
            )

        if (
            index % 50 == 0
            or index == len(
                telemetry_files
            )
        ):
            print(
                f"Examined {index}/"
                f"{len(telemetry_files)}"
            )

    # -------------------------------------------------
    # PREDICTIONS ARE NOW LOCKED IN MEMORY.
    #
    # ONLY NOW DO WE READ GROUND TRUTH.
    # -------------------------------------------------

    rows = []

    for prediction in predictions:

        telemetry_path = Path(
            prediction[
                "telemetry_path"
            ]
        )

        label_path = (
            telemetry_path.parent
            / "labels.csv"
        )

        actual_tampered = None
        tampered_rows = None

        if label_path.exists():

            (
                actual_tampered,
                tampered_rows,
            ) = read_ground_truth(
                label_path
            )

        row = dict(
            prediction
        )

        row[
            "actual_tampered"
        ] = actual_tampered

        row[
            "tampered_rows"
        ] = tampered_rows

        if (
            prediction[
                "predicted_tampered"
            ] is None
            or actual_tampered
            is None
        ):

            outcome = (
                "EXCLUDED"
            )

        elif (
            prediction[
                "predicted_tampered"
            ]
            and actual_tampered
        ):

            outcome = "TP"

        elif (
            prediction[
                "predicted_tampered"
            ]
            and not actual_tampered
        ):

            outcome = "FP"

        elif (
            not prediction[
                "predicted_tampered"
            ]
            and not actual_tampered
        ):

            outcome = "TN"

        else:

            outcome = "FN"

        row[
            "outcome"
        ] = outcome

        rows.append(
            row
        )

    evaluation = pd.DataFrame(
        rows
    )

    tp = int(
        (
            evaluation[
                "outcome"
            ] == "TP"
        ).sum()
    )

    fp = int(
        (
            evaluation[
                "outcome"
            ] == "FP"
        ).sum()
    )

    tn = int(
        (
            evaluation[
                "outcome"
            ] == "TN"
        ).sum()
    )

    fn = int(
        (
            evaluation[
                "outcome"
            ] == "FN"
        ).sum()
    )

    excluded = int(
        (
            evaluation[
                "outcome"
            ] == "EXCLUDED"
        ).sum()
    )

    errors = int(
        (
            evaluation[
                "assessment"
            ] == "ERROR"
        ).sum()
    )

    evaluated = (
        tp + fp + tn + fn
    )

    accuracy = safe_divide(
        tp + tn,
        evaluated,
    )

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    false_positive_rate = (
        safe_divide(
            fp,
            fp + tn,
        )
    )

    f1 = (
        safe_divide(
            2
            * precision
            * recall,
            precision
            + recall,
        )
        if (
            precision is not None
            and recall is not None
            and (
                precision
                + recall
            ) > 0
        )
        else None
    )

    summary = {
        "total_cases_found":
            len(
                telemetry_files
            ),

        "evaluated_cases":
            evaluated,

        "excluded_cases":
            excluded,

        "errors":
            errors,

        "TP":
            tp,

        "FP":
            fp,

        "TN":
            tn,

        "FN":
            fn,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "specificity":
            specificity,

        "f1_score":
            f1,

        "false_positive_rate":
            false_positive_rate,

        "binary_mapping": {
            "positive": [
                "SUSPICIOUS",
                "STRONGLY_SUSPICIOUS",
            ],

            "negative": [
                "NO_DETERMINISTIC_TAMPER_INDICATORS",
                "ANOMALY_DETECTED",
            ],

            "excluded": [
                "INSUFFICIENT",
                "ERROR",
            ],
        },
    }

    csv_path = (
        OUTPUT_DIR
        / "tamper_batch_results.csv"
    )

    json_path = (
        OUTPUT_DIR
        / "tamper_batch_summary.json"
    )

    evaluation.to_csv(
        csv_path,
        index=False,
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n=== FINAL BATCH SUMMARY ==="
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\nResults:"
    )

    print(
        csv_path
    )

    print(
        json_path
    )


if __name__ == "__main__":
    main()
