from pathlib import Path
from datetime import datetime
import sys
import csv
import json
import hashlib
import shutil
import inspect
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.evidence_processor import process_evidence

DATASET = ROOT.parent / "AVERA_Datasets" / "Synthetic_Tampering"

RUN = ROOT / "benchmarks" / "runs" / (
    "AVERA_final_tamper_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

RUN.mkdir(parents=True, exist_ok=False)

TAMPERED = {"SUSPICIOUS", "STRONGLY_SUSPICIOUS"}
CLEAN = {
    "NO_DETERMINISTIC_TAMPER_INDICATORS",
    "ANOMALY_DETECTED"
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def source_manifest():
    paths = []
    for folder in ("core", "parsers", "analyzers"):
        paths.extend((ROOT / folder).rglob("*.py"))
    paths.extend(ROOT.glob("*.py"))
    return {
        str(p.relative_to(ROOT)): sha256(p)
        for p in sorted(paths)
        if not p.name.startswith("._")
    }

before = source_manifest()

(RUN / "source_hashes_before.json").write_text(
    json.dumps(before, indent=2)
)

processor = Path(inspect.getfile(process_evidence)).resolve()

assert processor == ROOT / "core" / "evidence_processor.py"

cases = sorted(
    p for p in DATASET.glob("*/*/cases/case_*")
    if p.is_dir()
)

assert len(cases) == 720, f"Found {len(cases)} cases"

print("ACTIVE PROCESSOR:", processor)
print("OUTPUT:", RUN)
print("FLIGHTS:", len(cases))
print("AI TRIAGE: OFF")
print("DETECTOR THRESHOLDS: UNCHANGED")
print("STARTING BLIND PREDICTION PHASE", flush=True)

predictions = []
start = time.time()

for i, case in enumerate(cases, 1):

    flight_id = f"flight_{i:04d}"
    work = RUN / "work" / flight_id
    work.mkdir(parents=True)

    src = case / "decoded_flightlog.csv"
    neutral = work / f"{flight_id}.csv"

    shutil.copy2(src, neutral)

    source_hash = sha256(src)
    assert source_hash == sha256(neutral)

    result = process_evidence(
        neutral,
        work,
        "E001",
        triage_mode="off"
    )

    if result.status != "recovered":
        raise RuntimeError(
            f"{flight_id}: status={result.status}"
        )

    extracted = result.extracted or {}

    valid_ts = int(
        extracted.get("valid_timestamp_rows") or 0
    )

    if valid_ts <= 0:
        raise RuntimeError(
            f"{flight_id}: no valid timestamps"
        )

    deterministic_path = (
        work / "derived" / "E001"
        / "deterministic_results.json"
    )

    if not deterministic_path.is_file():
        raise RuntimeError(
            f"{flight_id}: missing deterministic output"
        )

    deterministic = json.loads(
        deterministic_path.read_text()
    )

    assessment = deterministic.get("tamper_assessment")

    returned = extracted.get("tamper_assessment")

    if returned and returned != assessment:
        raise RuntimeError(
            f"{flight_id}: assessment disagreement"
        )

    if assessment in TAMPERED:
        predicted = "tampered"
    elif assessment in CLEAN:
        predicted = "clean"
    else:
        raise RuntimeError(
            f"{flight_id}: unexpected assessment {assessment!r}"
        )

    assert source_hash == sha256(neutral)

    predictions.append({
        "flight_id": flight_id,
        "input_sha256": source_hash,
        "valid_timestamp_rows": valid_ts,
        "tamper_assessment": assessment,
        "predicted_label": predicted,
        "deterministic_sha256": sha256(deterministic_path),
        "assessment_returned_by_adapter": bool(returned)
    })

    if i == 1 or i % 20 == 0:
        print(
            f"Processed {i}/720 | "
            f"Elapsed: {(time.time()-start)/60:.1f} min",
            flush=True
        )

assert len(predictions) == 720

locked = RUN / "tamper_predictions_locked.csv"

with locked.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(predictions[0])
    )
    writer.writeheader()
    writer.writerows(predictions)

lock_hash = sha256(locked)

(RUN / "prediction_lock_sha256.txt").write_text(
    lock_hash + "\n"
)

print("\nPREDICTIONS LOCKED:", lock_hash)
print("REVEALING GROUND TRUTH")

rows = []

for case, prediction in zip(cases, predictions):

    truth = (
        "clean" if case.name.endswith("_normal")
        else "tampered"
    )

    rows.append({
        **prediction,
        "true_label": truth,
        "source_case": str(case.relative_to(DATASET))
    })

assert sum(r["true_label"] == "clean" for r in rows) == 64
assert sum(r["true_label"] == "tampered" for r in rows) == 656

tp = sum(
    r["true_label"] == "tampered"
    and r["predicted_label"] == "tampered"
    for r in rows
)

tn = sum(
    r["true_label"] == "clean"
    and r["predicted_label"] == "clean"
    for r in rows
)

fp = 64 - tn
fn = 656 - tp

def div(a, b):
    return a / b if b else 0.0

precision = div(tp, tp + fp)
recall = div(tp, tp + fn)

after = source_manifest()

(RUN / "source_hashes_after.json").write_text(
    json.dumps(after, indent=2)
)

assert before == after, "Application source changed"
assert sha256(locked) == lock_hash

metrics = {
    "flights": len(rows),
    "tp": tp,
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "accuracy": div(tp + tn, 720),
    "precision": precision,
    "recall": recall,
    "f1": div(2 * precision * recall, precision + recall),
    "fpr": div(fp, fp + tn),
    "application_source_unchanged": True,
    "active_processor": str(processor),
    "ai_triage": "off",
    "dataset_type": "development",
    "prediction_lock_sha256": lock_hash,
    "adapter_assessment_missing_count": sum(
        not r["assessment_returned_by_adapter"]
        for r in rows
    ),
    "elapsed_seconds": time.time() - start
}

with (RUN / "tamper_benchmark_results.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

(RUN / "final_tamper_metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

shutil.copy2(
    Path(__file__),
    RUN / "benchmark_runner.py"
)

print("\n" + "=" * 65)
print("FINAL AVERA TAMPER BENCHMARK COMPLETED")
print("=" * 65)
print(json.dumps(metrics, indent=2))
print("\nRESULTS SAVED:", RUN)
