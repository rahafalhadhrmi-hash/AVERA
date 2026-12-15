
from __future__ import annotations

from pathlib import Path
import argparse
import json

import pandas as pd


RULE_COLUMNS = [
    "flag_comm_time_backwards",
    "flag_comm_time_large_gap",
    "flag_comm_latency_spike",
    "flag_comm_packet_burst",
    "flag_comm_rssi_discontinuity",
    "flag_comm_gps_jump",
    "flag_comm_replay_pattern",
]


def prepare_agent_inputs(
    analysis_dir,
    output_dir=None,
):
    """
    Convert label-blind communication analysis into the two generic
    DataFrames consumed by DroneTrace's existing AI examiner.

    This function never opens the original CSV and therefore has no
    path by which the hidden label values can enter the agent input.
    """

    analysis_dir = Path(analysis_dir)

    if output_dir is None:
        output_dir = analysis_dir

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        analysis_dir
        / "communication_analysis_summary.json"
    )

    events_path = (
        analysis_dir
        / "communication_events.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            summary_path
        )

    if not events_path.exists():
        raise FileNotFoundError(
            events_path
        )

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    events = pd.read_csv(
        events_path
    )

    feature_rows = [
        {
            "evidence_id":
                "NET000",
            "evidence_class":
                "communication_summary",
            "evidence_format":
                "UAV_GROUND_TELEMETRY_CSV",
            "source_file":
                summary.get(
                    "source_file"
                ),
            "method_version":
                summary.get(
                    "method_version"
                ),
            "analysis_rows":
                summary.get(
                    "analysis_rows"
                ),
            "anomaly_row_count":
                summary.get(
                    "anomaly_row_count"
                ),
            "anomaly_row_fraction":
                summary.get(
                    "anomaly_row_fraction"
                ),
            "event_count":
                summary.get(
                    "event_count"
                ),
            "latency_upper_threshold":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "latency_upper_threshold"
                ),
            "packets_upper_threshold":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "packets_upper_threshold"
                ),
            "rssi_jump_threshold":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "rssi_jump_threshold"
                ),
            "gps_jump_threshold_m":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "gps_jump_threshold_m"
                ),
            "replay_max_lag":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "replay_max_lag"
                ),
            "replay_min_run":
                summary.get(
                    "thresholds",
                    {},
                ).get(
                    "replay_min_run"
                ),
        }
    ]

    result_rows = [
        {
            "evidence_id":
                "NET000",
            "check_communication_analysis_available":
                True,
        }
    ]

    for _, event in events.iterrows():

        evidence_id = str(
            event[
                "evidence_id"
            ]
        )

        rule_ids = []

        try:
            rule_ids = json.loads(
                event.get(
                    "rule_ids",
                    "[]",
                )
            )
        except Exception:
            rule_ids = []

        feature_rows.append(
            {
                "evidence_id":
                    evidence_id,
                "evidence_class":
                    "communication_anomaly_event",
                "evidence_format":
                    "UAV_GROUND_TELEMETRY_EVENT",
                "source_file":
                    summary.get(
                        "source_file"
                    ),
                "alert_start_row":
                    event.get(
                        "alert_start_row"
                    ),
                "alert_end_row":
                    event.get(
                        "alert_end_row"
                    ),
                "context_start_row":
                    event.get(
                        "context_start_row"
                    ),
                "context_end_row":
                    event.get(
                        "context_end_row"
                    ),
                "start_time":
                    event.get(
                        "start_time"
                    ),
                "end_time":
                    event.get(
                        "end_time"
                    ),
                "alert_rows":
                    event.get(
                        "alert_rows"
                    ),
                "rule_ids":
                    event.get(
                        "rule_ids"
                    ),
                "max_rule_count":
                    event.get(
                        "max_rule_count"
                    ),
                "communication_assessment":
                    event.get(
                        "assessment"
                    ),
                "max_latency":
                    event.get(
                        "max_latency"
                    ),
                "min_rssi":
                    event.get(
                        "min_rssi"
                    ),
                "max_packets":
                    event.get(
                        "max_packets"
                    ),
                "max_gps_step_m":
                    event.get(
                        "max_gps_step_m"
                    ),
                "replay_lags":
                    event.get(
                        "replay_lags"
                    ),
            }
        )

        result_row = {
            "evidence_id":
                evidence_id,
        }

        for rule in RULE_COLUMNS:
            result_row[rule] = (
                rule in rule_ids
            )

        result_row[
            "predicted_communication_anomaly"
        ] = True

        result_rows.append(
            result_row
        )

    features = pd.DataFrame(
        feature_rows
    )

    results = pd.DataFrame(
        result_rows
    )

    forbidden_names = {
        "label",
        "attack",
        "attack_type",
        "target",
        "class",
        "actual_tampered",
        "ground_truth",
    }

    leaked_feature_columns = [
        column
        for column in features.columns
        if str(column).lower()
        in forbidden_names
    ]

    leaked_result_columns = [
        column
        for column in results.columns
        if str(column).lower()
        in forbidden_names
    ]

    if (
        leaked_feature_columns
        or leaked_result_columns
    ):
        raise RuntimeError(
            "Ground-truth field leaked into communication "
            "examiner input."
        )

    features_path = (
        output_dir
        / "communication_examiner_features.csv"
    )

    results_path = (
        output_dir
        / "communication_examiner_results.csv"
    )

    features.to_csv(
        features_path,
        index=False,
    )

    results.to_csv(
        results_path,
        index=False,
    )

    return {
        "features":
            features,
        "results":
            results,
        "features_path":
            str(
                features_path
            ),
        "results_path":
            str(
                results_path
            ),
        "evidence_ids":
            features[
                "evidence_id"
            ].astype(str).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare label-blind communication anomaly events "
            "for the DroneTrace AI examiner."
        )
    )

    parser.add_argument(
        "analysis_dir",
        help=(
            "Directory produced by communication_analyzer.py "
            "or the blind_analysis directory produced by "
            "evaluate_communication_blind.py"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=None,
    )

    args = parser.parse_args()

    result = prepare_agent_inputs(
        args.analysis_dir,
        args.output_dir,
    )

    print(
        json.dumps(
            {
                "features_path":
                    result[
                        "features_path"
                    ],
                "results_path":
                    result[
                        "results_path"
                    ],
                "evidence_count":
                    len(
                        result[
                            "evidence_ids"
                        ]
                    ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
