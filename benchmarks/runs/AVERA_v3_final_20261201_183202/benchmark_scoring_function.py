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

    flag_cols = list(RULE_COLUMNS)
    assert all(c in rows.columns for c in flag_cols)
    assert 'predicted_anomaly' in rows.columns
    if not flag_cols:
        raise RuntimeError(f'No flag_comm_* columns found in {row_path}')

    predicted_anomaly = pd.Series(False, index=rows.index)
    for col in flag_cols:
        predicted_anomaly = predicted_anomaly | as_bool_series(rows[col])

    authoritative = as_bool_series(rows['predicted_anomaly'])
    if not predicted_anomaly.equals(authoritative):
        raise RuntimeError('Authoritative prediction mismatch')
    print('PASS: Nine-rule reconstruction matches authoritative predictions')
    print('Confirmed anomaly rows:', int(predicted_anomaly.sum()))
    print('Context-only replay continuation excluded')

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
