"""Optional, bounded Claude evidence triage before deterministic parser dispatch.

Triage is advisory: the router remains authoritative. Only minimal metadata is
sent to the provider; no evidence bytes, absolute paths, or ground-truth labels.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from core.evidence_router import identify_evidence

TRIAGE_VERSION = "AVERA evidence triage 0.1"
ALLOWED_PRIORITIES = {"high", "normal", "low"}
MAX_REASON_LENGTH = 500

SYSTEM_PROMPT = """You are AVERA's evidence triage planner, not a forensic examiner.
You receive a deterministic file inventory. Suggest an examination priority and
an approved parser. Do not infer file contents, compromise, intent, authenticity,
or tampering from filenames. Do not request raw evidence or external tools.
Return ONLY JSON with keys: recommended_format, priority, reason, limitations.
recommended_format must equal one of the supplied allowed_formats; limitations
must be an array of short strings. All artifacts must remain eligible for
examination regardless of priority. No code, commands, or additional fields.
"""


def make_inventory(evidence_path, evidence_id="E001"):
    path = Path(evidence_path)
    route = identify_evidence(path.name, evidence_id=evidence_id)
    return {
        "evidence_id": evidence_id,
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "deterministic_format": route.evidence_format,
        "deterministic_status": route.status,
        "allowed_formats": [route.evidence_format],
        "signature_verified": False,
        "note": "Extension-based routing only; file contents not inspected by triage.",
    }


def _parse_response(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    return json.loads(text)


def validate_plan(plan, inventory):
    if not isinstance(plan, dict):
        raise ValueError("AI plan must be a JSON object")
    if set(plan) != {"recommended_format", "priority", "reason", "limitations"}:
        raise ValueError("Unexpected or missing plan fields")
    if plan["recommended_format"] not in inventory["allowed_formats"]:
        raise ValueError("AI recommended a parser outside the deterministic allow-list")
    if plan["priority"] not in ALLOWED_PRIORITIES:
        raise ValueError("Invalid priority")
    if not isinstance(plan["reason"], str) or not 1 <= len(plan["reason"]) <= MAX_REASON_LENGTH:
        raise ValueError("Invalid reason")
    if (not isinstance(plan["limitations"], list)
            or len(plan["limitations"]) > 8
            or any(not isinstance(s, str) or len(s) > 300 for s in plan["limitations"])):
        raise ValueError("Invalid limitations")
    return {key: plan[key] for key in ("recommended_format", "priority", "reason", "limitations")}


def triage_evidence(evidence_path, evidence_id="E001", *, mode="off", client=None, model=None):
    """Return a safe plan. mode='off' makes no external requests.

    mode='claude' requires ANTHROPIC_API_KEY or an injected client. Any error
    falls back to deterministic routing, never to a different parser.
    """
    if mode not in {"off", "claude"}:
        raise ValueError("mode must be 'off' or 'claude'")
    inventory = make_inventory(evidence_path, evidence_id)
    fallback = {
        "recommended_format": inventory["deterministic_format"],
        "priority": "normal",
        "reason": "Deterministic extension-based routing; AI triage not applied.",
        "limitations": ["File signature and contents not examined by triage."],
    }
    record = {
        "version": TRIAGE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory,
        "requested_mode": mode,
        "effective_mode": "deterministic",
        "plan": fallback,
        "validation": "fallback",
        "error_type": None,
    }
    if mode == "off":
        return record
    try:
        selected_model = model or os.getenv("ANTHROPIC_MODEL")
        if not selected_model:
            raise RuntimeError("ANTHROPIC_MODEL not configured")
        if client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY not configured")
            from anthropic import Anthropic
            client = Anthropic(timeout=20.0, max_retries=0)
        response = client.messages.create(
            model=selected_model,
            max_tokens=350,
            temperature=0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(inventory, sort_keys=True)}],
        )
        blocks = getattr(response, "content", [])
        response_text = "".join(getattr(block, "text", "") for block in blocks)
        record["plan"] = validate_plan(_parse_response(response_text), inventory)
        record["effective_mode"] = "claude"
        record["validation"] = "accepted"
    except Exception as exc:
        # Do not persist exception messages: SDK errors may include sensitive data.
        record["error_type"] = type(exc).__name__
        record["validation"] = "fallback"
    return record


def save_triage_record(record, case_dir, evidence_id):
    """Write an append-only audit record outside the original evidence directory."""
    directory = Path(case_dir) / "triage_audit"
    directory.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(evidence_id))[:80]
    path = directory / f"{safe_id}_{uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
    return path
