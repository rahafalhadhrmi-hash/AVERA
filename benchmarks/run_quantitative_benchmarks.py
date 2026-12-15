from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import json
import math
import shutil
import sys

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

from evidence_processor import process_evidence
from communication_analyzer import analyze_communication_csv


PROJECT = RUN_ROOT
TAMPER_ROOT = SYNTHETIC_DATASETS
OUTPUT_DIR = PROJECT / 'benchmark_final'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TAMPER_OUT = PROJECT / 'tamper_benchmark_results.csv'
COMM_OUT = PROJECT / 'comm_benchmark_results.csv'
TAMPER_LOCKED = OUTPUT_DIR / 'tamper_predictions_locked.csv'
COMM_BLIND_DIR = OUTPUT_DIR / 'communication_blind'

TAMPERED_ASSESSMENTS = {'SUSPICIOUS', 'STRONGLY_SUSPICIOUS'}
CLEAN_ASSESSMENTS = {'NO_DETERMINISTIC_TAMPER_INDICATORS', 'ANOMALY_DETECTED'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def print_metrics(tp: int, fp: int, tn: int, fn: int, prefix: str = '') -> dict:
    accuracy = safe_div(tp + tn, tp + fp + tn + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    fpr = safe_div(fp, fp + tn)

    print(f'{prefix}TP = {tp}')
    print(f'{prefix}FP = {fp}')
    print(f'{prefix}TN = {tn}')
    print(f'{prefix}FN = {fn}')
    print()
    print(f'{prefix}Accuracy  = (TP + TN) / (TP + FP + TN + FN) = {accuracy:.6f} ({accuracy:.2%})')
    print(f'{prefix}Precision = TP / (TP + FP)                 = {precision:.6f} ({precision:.2%})')
    print(f'{prefix}Recall    = TP / (TP + FN)                 = {recall:.6f} ({recall:.2%})')
    print(f'{prefix}F1        = 2PR / (P + R)                  = {f1:.6f} ({f1:.2%})')
    print(f'{prefix}FPR       = FP / (FP + TN)                 = {fpr:.6f} ({fpr:.4%})')

    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'accuracy': accuracy, 'precision': precision,
        'recall': recall, 'f1': f1, 'fpr': fpr,
    }


def neutral_flight_id(case_dir: Path) -> str:
    group = case_dir.parents[2].name
    repetition = case_dir.parent.parent.name
    case_number = case_dir.name.split('_')[1]
    return f'{group}_{repetition}_case_{case_number}'


def run_tamper_benchmark() -> dict:
    print('\n' + '=' * 78)
    print('PART 1 — TAMPER DETECTION DEVELOPMENT BENCHMARK')
    print('=' * 78)
    print('Decision rule LOCKED before scoring:')
    print('  TAMPERED <- SUSPICIOUS or STRONGLY_SUSPICIOUS')
    print('  CLEAN    <- NO_DETERMINISTIC_TAMPER_INDICATORS or ANOMALY_DETECTED')
    print('Ground truth is not read during the prediction phase.\n')

    if not TAMPER_ROOT.exists():
        raise FileNotFoundError(f'Tamper dataset not found: {TAMPER_ROOT}')

    case_dirs = sorted(
        p for p in TAMPER_ROOT.glob('*/*/cases/case_*')
        if p.is_dir()
    )
    if len(case_dirs) != 720:
        raise RuntimeError(f'Expected 720 case folders, found {len(case_dirs)} in {TAMPER_ROOT}')

    blind_root = OUTPUT_DIR / 'tamper_blind_work'
    if blind_root.exists():
        shutil.rmtree(blind_root)
    blind_root.mkdir(parents=True)

    predictions = []

    # ---------------- BLIND PREDICTION PHASE ----------------
    for i, case_dir in enumerate(case_dirs):
        src = case_dir / 'decoded_flightlog.csv'
        if not src.exists():
            raise FileNotFoundError(src)

        flight_id = neutral_flight_id(case_dir)
        work_dir = blind_root / flight_id
        work_dir.mkdir(parents=True, exist_ok=True)
        neutral_src = work_dir / f'{flight_id}.csv'
        shutil.copy2(src, neutral_src)

        result = process_evidence(neutral_src, work_dir, 'E001')
        x = result.extracted or {}
        valid_ts = int(x.get('valid_timestamp_rows') or 0)
        if valid_ts <= 0:
            raise RuntimeError(
                f'{flight_id}: valid_timestamp_rows={valid_ts}; refusing to score a non-firing parser version.'
            )

        assessment = str(x.get('tamper_assessment') or '').strip()
        if assessment in TAMPERED_ASSESSMENTS:
            predicted = 'tampered'
        elif assessment in CLEAN_ASSESSMENTS:
            predicted = 'clean'
        else:
            raise RuntimeError(f'{flight_id}: unexpected tamper assessment {assessment!r}')

        predictions.append({
            'flight_id': flight_id,
            'tamper_assessment': assessment,
            'predicted_label': predicted,
        })

        if (i + 1) % 60 == 0:
            print(f'Predicted {i + 1}/720 flights...')

    # Lock predictions BEFORE labels are revealed.
    with TAMPER_LOCKED.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['flight_id', 'tamper_assessment', 'predicted_label'],
        )
        writer.writeheader()
        writer.writerows(predictions)

    lock_hash = sha256_file(TAMPER_LOCKED)
    print(f'\nBlind predictions locked: {TAMPER_LOCKED}')
    print(f'Locked-prediction SHA-256: {lock_hash}')

    # ---------------- LABEL REVEAL / SCORING PHASE ----------------
    # Only now use the source case names as the development-set answer key.
    truth = {}
    for case_dir in case_dirs:
        flight_id = neutral_flight_id(case_dir)
        truth[flight_id] = 'clean' if case_dir.name.endswith('_normal') else 'tampered'

    clean_count = sum(v == 'clean' for v in truth.values())
    tampered_count = sum(v == 'tampered' for v in truth.values())
    print(f'Ground truth revealed after lock: clean={clean_count}, tampered={tampered_count}')
    if (clean_count, tampered_count) != (64, 656):
        raise RuntimeError(
            f'Unexpected development-set composition: clean={clean_count}, tampered={tampered_count}'
        )

    final_rows = []
    for row in predictions:
        final_rows.append({
            'flight_id': row['flight_id'],
            'true_label': truth[row['flight_id']],
            'tamper_assessment': row['tamper_assessment'],
            'predicted_label': row['predicted_label'],
        })

    with TAMPER_OUT.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['flight_id', 'true_label', 'tamper_assessment', 'predicted_label'],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    tp = sum(r['true_label'] == 'tampered' and r['predicted_label'] == 'tampered' for r in final_rows)
    fp = sum(r['true_label'] == 'clean' and r['predicted_label'] == 'tampered' for r in final_rows)
    tn = sum(r['true_label'] == 'clean' and r['predicted_label'] == 'clean' for r in final_rows)
    fn = sum(r['true_label'] == 'tampered' and r['predicted_label'] == 'clean' for r in final_rows)

    print('\nConfusion matrix and metrics:')
    metrics = print_metrics(tp, fp, tn, fn)
    print('\nDEVELOPMENT BENCHMARK ONLY: these rules were developed/refined on this same 720-flight dataset.')
    print('No detector threshold or rule was changed during this benchmark run.')
    print(f'CSV written: {TAMPER_OUT}')
    return metrics


def find_comm_source() -> Path:
    candidates = [
        ORIGINAL_DATASETS / 'uav_ground_telemetry.csv',
        ORIGINAL_DATASETS / 'uav_ground_telemetry.csv',
    ]
    for p in candidates:
        if p.exists():
            return p

    roots = [DATASETS_ROOT, ORIGINAL_DATASETS]
    found = []
    for root in roots:
        if root.exists():
            found.extend(root.rglob('uav_ground_telemetry.csv'))
    if not found:
        raise FileNotFoundError('Could not locate uav_ground_telemetry.csv')

    # Prefer a source outside generated case/report folders.
    found = sorted(found, key=lambda p: ('cases' in p.parts or 'reports' in p.parts, len(p.parts)))
    return found[0]


def as_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)
    return series.astype(str).str.strip().str.lower().isin({'true', '1', 'yes', 'y'})


def label_to_attack(value) -> bool:
    s = str(value).strip().lower()
    benign = {
        '0', '0.0', 'false', 'benign', 'normal', 'clean', 'none',
        'no attack', 'no_attack', 'no-attack', 'background',
    }
    return s not in benign


def contiguous_true_windows(mask: list[bool]) -> list[tuple[int, int]]:
    windows = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            windows.append((start, i - 1))
            start = None
    if start is not None:
        windows.append((start, len(mask) - 1))
    return windows


def choose_event_cols(events: pd.DataFrame) -> tuple[str, str]:
    lookup = {str(c).lower(): c for c in events.columns}
    start_candidates = ['alert_start_row', 'start_row', 'event_start_row', 'start_index', 'start_idx', 'row_start']
    end_candidates = ['alert_end_row', 'end_row', 'event_end_row', 'end_index', 'end_idx', 'row_end']
    start_col = next((lookup[x] for x in start_candidates if x in lookup), None)
    end_col = next((lookup[x] for x in end_candidates if x in lookup), None)
    if start_col is None or end_col is None:
        raise RuntimeError(f'Could not identify event start/end columns. Columns: {list(events.columns)}')
    return start_col, end_col


def run_comm_benchmark() -> dict:
    print('\n' + '=' * 78)
    print('PART 2 — 50,000-ROW COMMUNICATION DEVELOPMENT BENCHMARK')
    print('=' * 78)

    src = find_comm_source()
    print(f'Source: {src}')

    if COMM_BLIND_DIR.exists():
        shutil.rmtree(COMM_BLIND_DIR)
    COMM_BLIND_DIR.mkdir(parents=True)

    # ---------------- BLIND PREDICTION PHASE ----------------
    result = analyze_communication_csv(
        src,
        COMM_BLIND_DIR,
        hidden_columns=('label',),
    )

    row_path = Path(result['row_findings_path'])
    event_path = Path(result['events_path']) if 'events_path' in result else COMM_BLIND_DIR / 'communication_events.csv'
    summary_path = Path(result['summary_path']) if 'summary_path' in result else COMM_BLIND_DIR / 'communication_analysis_summary.json'

    rows = pd.read_csv(row_path)
    if any(str(c).strip().lower() == 'label' for c in rows.columns):
        raise RuntimeError('BLINDING FAILURE: label column appeared in communication row findings.')

    flag_cols = [c for c in rows.columns if str(c).startswith('flag_comm_')]
    if not flag_cols:
        raise RuntimeError(f'No flag_comm_* columns found in {row_path}')

    predicted_anomaly = pd.Series(False, index=rows.index)
    for col in flag_cols:
        predicted_anomaly = predicted_anomaly | as_bool_series(rows[col])

    events = pd.read_csv(event_path)

    # Lock both row and event predictions before reading the label column.
    locked_rows = OUTPUT_DIR / 'comm_predictions_locked.csv'
    lock_df = pd.DataFrame({
        'row_index': range(len(rows)),
        'predicted_anomaly': predicted_anomaly.astype(bool),
    })
    lock_df.to_csv(locked_rows, index=False)

    row_hash = sha256_file(locked_rows)
    event_hash = sha256_file(event_path)
    print(f'Blind row predictions locked: {locked_rows}')
    print(f'Row-prediction SHA-256: {row_hash}')
    print(f'Blind event predictions: {event_path}')
    print(f'Event-prediction SHA-256: {event_hash}')

    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        print('Hidden values loaded by analyzer:', summary.get('hidden_values_loaded_by_analyzer'))
        if summary.get('hidden_values_loaded_by_analyzer') is not False:
            raise RuntimeError('BLINDING FAILURE: analyzer summary does not confirm hidden labels were excluded.')
        expected_anomaly_count = summary.get('anomaly_row_count')
        if expected_anomaly_count is not None and int(predicted_anomaly.sum()) != int(expected_anomaly_count):
            raise RuntimeError(
                f'Row flag reconstruction mismatch: OR(flag_comm_*)={int(predicted_anomaly.sum())}, '
                f'summary anomaly_row_count={expected_anomaly_count}'
            )

    # ---------------- LABEL REVEAL / SCORING PHASE ----------------
    header = pd.read_csv(src, nrows=0)
    label_col = next((c for c in header.columns if str(c).strip().lower() == 'label'), None)
    if label_col is None:
        raise RuntimeError(f'No label column found in communication source. Columns: {list(header.columns)}')

    labels = pd.read_csv(src, usecols=[label_col])[label_col]
    if len(labels) != len(rows):
        raise RuntimeError(f'Row count mismatch: labels={len(labels)}, predictions={len(rows)}')

    true_attack = labels.map(label_to_attack).astype(bool)
    attack_rows = int(true_attack.sum())
    print(f'Ground truth revealed after lock. Attack rows: {attack_rows}; benign rows: {len(labels) - attack_rows}')
    if len(labels) != 50000:
        raise RuntimeError(f'Expected 50,000 communication rows, got {len(labels)}')
    if attack_rows != 3003:
        raise RuntimeError(
            f'Expected 3,003 attack rows from the established 50k benchmark, got {attack_rows}. '
            'Do not guess the benign/attack label mapping; inspect the dataset README/labels.'
        )

    tp = int((predicted_anomaly & true_attack).sum())
    fp = int((predicted_anomaly & ~true_attack).sum())
    tn = int((~predicted_anomaly & ~true_attack).sum())
    fn = int((~predicted_anomaly & true_attack).sum())

    comm_df = pd.DataFrame({
        'row_index': range(len(labels)),
        'predicted_anomaly': predicted_anomaly.astype(bool),
        'true_label': labels,
        'true_attack': true_attack.astype(bool),
    })
    comm_df.to_csv(COMM_OUT, index=False)

    print('\nRow-level confusion matrix and metrics:')
    metrics = print_metrics(tp, fp, tn, fn)

    # Event-level recall: a true attack window is detected if any predicted event overlaps it.
    true_windows = contiguous_true_windows(true_attack.tolist())
    start_col, end_col = choose_event_cols(events)
    pred_windows = [
        (int(a), int(b))
        for a, b in zip(events[start_col], events[end_col])
        if pd.notna(a) and pd.notna(b)
    ]

    def overlap(a, b):
        return a[0] <= b[1] and b[0] <= a[1]

    detected_true_events = sum(any(overlap(t, p) for p in pred_windows) for t in true_windows)
    overlapping_pred_events = sum(any(overlap(p, t) for t in true_windows) for p in pred_windows)
    event_recall = safe_div(detected_true_events, len(true_windows))
    event_precision = safe_div(overlapping_pred_events, len(pred_windows))

    print('\nEvent-level metrics:')
    print(f'True attack windows = {len(true_windows)}')
    print(f'Attack windows detected = {detected_true_events}')
    print(f'Event recall = detected attack windows / true attack windows = {event_recall:.6f} ({event_recall:.2%})')
    print(f'Predicted events = {len(pred_windows)}')
    print(f'Predicted events overlapping a true attack window = {overlapping_pred_events}')
    print(f'Event precision = overlapping predicted events / predicted events = {event_precision:.6f} ({event_precision:.2%})')

    unique_labels = sorted({str(v) for v in labels.dropna().unique()})
    print('\nGround-truth label values present:', unique_labels)
    named = {'benign', 'dos', 'replay', 'evil twin', 'evil_twin', 'fdi'}
    normalized_unique = {str(v).strip().lower() for v in labels.dropna().unique()}
    if not (normalized_unique & named):
        print(
            'NOTE: This 50,000-row dataset does not expose the named Benign/DoS/Replay/Evil Twin/FDI classes '
            'in the label values used here. Do not assign those attack names without an official mapping. '
            'Use Dataset_T-ITS.csv (54,783 rows) for the named-class benchmark.'
        )

    print('\nDEVELOPMENT BENCHMARK ONLY: this communication dataset was inspected during detector development.')
    print('No communication detector threshold or rule was changed during this benchmark run.')
    print(f'CSV written: {COMM_OUT}')

    return {
        **metrics,
        'true_attack_events': len(true_windows),
        'detected_attack_events': detected_true_events,
        'event_recall': event_recall,
        'predicted_events': len(pred_windows),
        'overlapping_predicted_events': overlapping_pred_events,
        'event_precision': event_precision,
    }


def main():
    print('DroneTrace quantitative benchmark — frozen-rule blind evaluation')
    print('No AI examiner is invoked by this benchmark script.')
    print('No detector thresholds or rules are modified.\n')

    tamper = run_tamper_benchmark()
    comm = run_comm_benchmark()

    summary_path = OUTPUT_DIR / 'benchmark_metrics.json'
    summary_path.write_text(json.dumps({'tamper': tamper, 'communication': comm}, indent=2))

    print('\n' + '=' * 78)
    print('DONE')
    print('=' * 78)
    print(f'Tamper CSV:        {TAMPER_OUT}')
    print(f'Communication CSV: {COMM_OUT}')
    print(f'Metrics JSON:      {summary_path}')


if __name__ == '__main__':
    main()
