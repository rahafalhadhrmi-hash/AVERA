"""Case metadata and documented evidence handling for AVERA."""

import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_case_profile(case_dir, profile):
    """Save examiner-provided case and ownership information."""
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    path = case_dir / "case_profile.json"
    if path.exists():
        raise FileExistsError(f"Case profile already exists: {path}")

    record = {
        "schema_version": "1.0",
        "created_at_utc": utc_now(),
        "information_source": "examiner_provided",
        "case_id": profile.get("case_id", ""),
        "case_name": profile.get("case_name", ""),
        "examiner": profile.get("examiner", ""),
        "drone": {
            "manufacturer": profile.get("manufacturer", ""),
            "model": profile.get("model", ""),
            "claimed_serial_number": profile.get("serial_number", ""),
        },
        "ownership_status": profile.get(
            "ownership_status", "Unknown / Not provided"
        ),
        "ownership_claim": {
            "claimed_owner": profile.get("claimed_owner", ""),
            "source": profile.get("ownership_source", ""),
            "notes": profile.get("ownership_notes", ""),
            "verification_status": "not_examined",
        },
    }

    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    return path


def append_custody_event(case_dir, event):
    """Append a documented custody event as a JSONL record."""
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    path = case_dir / "chain_of_custody.jsonl"

    record = {
        "recorded_at_utc": utc_now(),
        "event_time_utc": event.get("event_time_utc"),
        "evidence_id": event.get("evidence_id", ""),
        "event_type": event.get("event_type", ""),
        "from_custodian": event.get("from_custodian", ""),
        "to_custodian": event.get("to_custodian", ""),
        "location": event.get("location", ""),
        "reason": event.get("reason", ""),
        "recorded_by": event.get("recorded_by", ""),
        "record_source": "examiner_entered",
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return record


def load_custody_events(case_dir):
    path = Path(case_dir) / "chain_of_custody.jsonl"

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def list_saved_cases(project_root):
    root = Path(project_root) / "cases"

    if not root.exists():
        return []

    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir()
        and not p.is_symlink()
        and (p / "evidence_manifest.json").is_file()
    )


def load_saved_case(project_root, case_id):
    """Restore saved examination results without reprocessing."""
    root = Path(project_root).resolve()
    cases_root = (root / "cases").resolve()
    case_dir = (cases_root / case_id).resolve()

    if case_dir.parent != cases_root:
        raise ValueError("Invalid case directory")

    def read_path(value):
        p = Path(value)
        if not p.is_absolute():
            p = root / p
        p = p.resolve()

        if not p.is_relative_to(case_dir):
            raise ValueError("Artifact outside selected case")

        return p

    manifest = json.loads(
        read_path(case_dir / "evidence_manifest.json")
        .read_text(encoding="utf-8")
    )

    if manifest.get("case_id") != case_id:
        raise ValueError("Case identifier mismatch")

    restored = {
        "current_case": manifest,
        "evidence_analyses": [
            item["analysis"]
            for item in manifest["evidence_items"]
        ]
    }

    ai = manifest.get("ai_examiner")

    if ai:
        result = dict(ai)
        result["ai_status"] = ai.get("status")
        result["ai_error"] = ai.get("error_type")
        result["report"] = ""
        result["verification"] = {}

        if ai.get("report_path"):
            p = read_path(ai["report_path"])
            if p.is_file():
                result["report"] = p.read_text(
                    encoding="utf-8"
                )

        if ai.get("verification_path"):
            p = read_path(ai["verification_path"])
            if p.is_file():
                result["verification"] = json.loads(
                    p.read_text(encoding="utf-8")
                )

        if result["ai_status"] == "verified":
            if (
                not result["report"]
                or not result["verification"].get("all_valid")
            ):
                raise ValueError(
                    "Saved AI verification is incomplete"
                )

        restored["examiner_result"] = result

    report = manifest.get("report")

    if report and report.get("report_path"):
        p = read_path(report["report_path"])

        if p.is_file():
            restored["report_result"] = report

    return restored
