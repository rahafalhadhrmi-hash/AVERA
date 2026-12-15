# AVERA Blinded UAV Communication Analyzer

This bundle adds a label-blind deterministic communication-security analysis path for `uav_ground_telemetry.csv`.

## Files

- `communication_analyzer.py` — analyzes UAV/ground-station telemetry without loading hidden label values.
- `evaluate_communication_blind.py` — runs the analyzer first, hashes/locks predictions, then loads `label` only for evaluation.
- `prepare_communication_agent_inputs.py` — converts detected communication events into label-free AVERA AI examiner feature/result tables.

## Deterministic checks

The analyzer currently checks:

- backwards or unusually large time gaps
- robust latency spikes
- robust packet bursts
- abrupt RSSI discontinuities
- GPS position discontinuities
- repeated RSSI/latency sequences consistent with replay-like behavior

These checks identify anomalies; they do not by themselves prove malicious intent or a particular attack type.

## Blinding guarantee

`communication_analyzer.py` excludes `label` at CSV-read time using `usecols`, so label values are never loaded into the analyzer dataframe. Derived row findings, event files, and agent input tables contain no `label` field.

`evaluate_communication_blind.py` follows a two-phase protocol:

1. Run the label-blind analyzer and write/hash prediction artifacts.
2. Only after predictions are locked, load the `label` column for evaluation.

## Run

Place the three Python files in the AVERA project root, then:

```bash
python evaluate_communication_blind.py /path/to/uav_ground_telemetry.csv   --output-dir communication_evaluation
```

Prepare label-free AI examiner inputs:

```bash
python prepare_communication_agent_inputs.py   communication_evaluation/blind_analysis
```

The resulting examiner tables are:

- `communication_examiner_features.csv`
- `communication_examiner_results.csv`

## Methodology note

If the same dataset is inspected during rule development, any resulting metrics should be reported as development-stage performance rather than final unseen generalisation performance.
