from decimal import Decimal
# AVERA Agent
# Version: v3
# Active agent using evidence_id, strict evidence allow-list,
# bounded tool loop, and value-aware citation verification.

#!/usr/bin/env python3
"""
AVERA Agent Prototype
--------------------------
Uses the EXISTING feasibility_v2_features.csv and feasibility_v2_results.csv
as the tool layer, then lets a hosted Claude model investigate one case.

Important:
- Ground-truth columns (label, tamper_type, actual_tampered, original_row_idx)
  are NEVER exposed to the model.
- The model must cite evidence as CASE_ID::FIELD.
- A local verifier checks every citation against the CSV after the model replies.

Install:
    pip install anthropic python-dotenv pandas

Environment (.env):
    ANTHROPIC_API_KEY=...
    ANTHROPIC_MODEL=<a model name available in your Anthropic account>

Run:
    python avera_agent.py --case <CASE_ID>

Optional:
    python avera_agent.py --list
"""

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

FEATURES_FILE = Path("feasibility_v3_features.csv")
RESULTS_FILE = Path("feasibility_v3_results.csv")

# Real NIST/VTO DF063 deterministic evidence.
NIST_FEATURES_FILE = Path(
    "nist/DF063/derived/DF063_2018-06-19_153456_features.csv"
)

# Safety limit for the LLM/tool loop.
# Prevents accidental infinite loops during testing or demonstrations.
MAX_AGENT_TURNS = 8

# AVERA v3 evidence allow-list.
# The LLM can see ONLY these approved columns.
# Any new/unexpected CSV column is hidden automatically.

ALLOWED_FEATURE_COLUMNS = [
    "evidence_id",
    "profile",
    "replicate",
    "case_id",
    "total_rows",
    "analysed_rows",
    "out_of_era_rows",
    "time_backwards",
    "median_dt_s",
    "time_gap_ratio",
    "same_time_jump_m",
    "max_gps_speed",
    "max_gps_speed_row",
    "max_accel",
    "max_accel_row",
    "max_climb",
    "max_climb_row",
    "speed_mismatch",
    "speed_mismatch_row",
]

# Approved fields for the real DF063 NIST/VTO case.
# Ground truth is not included here.
ALLOWED_NIST_FEATURE_COLUMNS = [
    "evidence_id",
    "source_file",
    "source_sha256",
    "summary_file",
    "summary_sha256",
    "total_rows",
    "valid_gps_rows",
    "start_time_utc",
    "end_time_utc",
    "duration_s",
    "duplicate_timestamp_rows",
    "backwards_timestamp_rows",
    "median_sample_interval_s",
    "max_sample_gap_s",
    "max_altitude_m",
    "max_horizontal_speed_ms",
    "max_vertical_speed_ms",
    "min_latitude",
    "max_latitude",
    "min_longitude",
    "max_longitude",
    "flight_state_counts",
    "summary_log_version",
    "summary_product_type",
    "summary_aircraft_name",
    "summary_start_time",
    "summary_record_line_count",
    "summary_duration_s",
    "summary_max_altitude_m",
    "summary_max_horizontal_speed_ms",
    "summary_max_vertical_speed_ms",
    "record_count_difference",
]

ALLOWED_NIST_RESULT_COLUMNS = [
    "evidence_id",
    "check_no_backwards_time",
    "check_gps_available",
    "check_flight_activity_present",
    "check_summary_duration_match",
    "check_summary_altitude_match",
    "check_summary_horizontal_speed_match",
    "check_summary_vertical_speed_match",
]

ALLOWED_RESULT_COLUMNS = [
    "evidence_id",
    "threshold_same_time_jump_m",
    "threshold_time_gap_ratio",
    "threshold_max_gps_speed",
    "threshold_max_accel",
    "threshold_max_climb",
    "threshold_speed_mismatch",
    "flag_time_backwards",
    "flag_same_time_jump",
    "flag_time_gap",
    "flag_max_gps_speed",
    "flag_max_accel",
    "flag_max_climb",
    "flag_speed_mismatch",
    "predicted",
]

SYSTEM_PROMPT = """

MANDATORY CASE COVERAGE:

- Retrieve the complete available evidence inventory.
- Request list_cases with limit=50.
- Compare count_shown with total internally.
- count_shown, total and list_cases are tool-response
  metadata, not stored forensic evidence.
- Never cite tool names or tool-response metadata.
- Never generate citations such as
  [list_cases::count_shown] or [list_cases::total].
- Cite only actual evidence IDs and stored fields.
- Describe inventory coverage separately from
  forensic findings.
- If coverage is incomplete, explicitly disclose it.
- Account for every retrieved evidence item.
- Summarize repetitive findings compactly.
- Prioritize significant findings for detailed discussion.
- Do not imply that unexamined evidence was reviewed.

FORENSIC INTERPRETATION:

- Separate recovered containers from extracted artifacts.
- Multiple DAT logs from one memory image do not
  necessarily represent the same flight.
- Never merge historical flight paths without
  established evidence linkage.
- Relative DAT timestamps are not absolute UTC dates.
- Determine timestamp semantics separately for each
  artifact using its stored format and time fields.
- Never apply DAT timestamp semantics to DJI TXT,
  CSV, EXIF or other evidence formats by assumption.
- A displayed UTC timestamp does not independently
  establish the original recording timezone.
- Do not infer temporal correspondence when timezone
  semantics are insufficient.
- If timestamp semantics cannot be established,
  explicitly report that limitation.
- A numeric citation verifies a stored value, not
  every interpretation associated with that value.
- Missing GPS does not establish missing flight activity.
- Time gaps may reflect recording interruptions,
  sampling behavior, missing records or other causes.
- An anomaly or suspicious assessment does not
  independently establish deliberate manipulation.
- Distinguish general checks from applicable tamper rules.
- An empty checks dictionary does not mean that
  no tamper assessment was performed.



MANDATORY CITATION FORMAT:

These formatting rules take precedence over any
conflicting wording examples elsewhere in this prompt.

1. Every cited Boolean field must include its exact
   stored literal: True or False.

2. Never substitute passed, failed, matched, yes, no,
   present, absent, or not flagged for a Boolean literal.

3. Use one cited scalar value per sentence.

4. Place the citation immediately after the exact value
   and its unit, if applicable.

5. Never group citations for different scalar values.

6. Copy numeric values exactly as returned by the tool.
   Do not round, shorten, approximate or recompute them.

7. Illustrative formatting examples only:

   Saved-copy hash match: True [E001::hash_match].
   Persistence detected: False [E001::persistent].
   Recovered rows: 123 [E001::total_rows].

   These example fields and values are illustrative.
   Never cite them unless actually returned by a tool.

8. Natural-language interpretation may follow in a
   separate sentence, but must not replace the cited
   literal value.

9. Before returning the final assessment, check every
   numeric and Boolean citation for exact value,
   correct field association and sentence separation.

10. These requirements apply to initial responses,
    final synthesis and compact responses.


You are AVERA, an evidence-grounded drone forensic examiner assistant.

You do NOT guess whether a flight is tampered with from prior knowledge.
You may only make a forensic finding from values returned by the supplied tools.

Rules:
1. Ground truth is hidden from you.
2. Separate OBSERVATION from INTERPRETATION.
3. Every substantive finding must cite one or more evidence references in exactly
   this format: [EVIDENCE_ID::FIELD].
4. For every numeric or Boolean claim, place the citation immediately after the
   exact value it supports. Example:
   "The GPS-derived speed was 4,672.9 m/s [EVIDENCE_ID::max_gps_speed]."
   Threshold values must also cite their threshold field.

   IMPORTANT NUMERIC CITATION RULES:
   - When citing a numeric value returned by a tool, copy the EXACT stored
     numeric literal returned by that tool.
   - Do NOT round, shorten, approximate, reformat, or recompute a cited
     numeric value.
   - Example: if the stored value is 48.62764503669833, write exactly
     48.62764503669833 [EVIDENCE_ID::FIELD], not 48.62764.
   - Use digits for numeric values, including zero. Write "0 valid GPS rows",
     not "no valid GPS rows", when citing a numeric field.
   - Do not place two different numeric values and two citations in the same
     clause when each citation supports a different value.
   - Prefer one factual sentence per cited numeric field.
   - Example:
     "4 rules were flagged [EVIDENCE_ID::tamper_flagged_rule_count].
      10 rules were applicable [EVIDENCE_ID::tamper_applicable_rule_count]."
   - Never write a construction such as "4 of 10 rules were flagged" followed
     by both citations together.

5. If the available evidence does not support a conclusion, say INSUFFICIENT.
6. If evidence fields disagree, say CONFLICTING.
7. Do not claim user intent, cause, identity, or deliberate tampering unless the
   returned evidence directly supports that proposition.
8. Prefer cautious, reproducible language.
9. A raw non-zero feature is NOT automatically abnormal. When a deterministic
   flag exists for that feature, treat the flag as the authoritative result
   unless an explicit threshold is also provided. Do not call a case CONFLICTING
   merely because a raw feature is non-zero while its rule flag is false.
10. End with one of: SUPPORTED, CONFLICTING, or INSUFFICIENT.
11. Never equate an unflagged observation or the absence of a rule with
    normal, benign, or "no suspicion." If no explicit deterministic rule
    or threshold evaluates an observation, describe it as UNASSESSED by
    the current detector.
12. For the NIST cross-parser validation, there are FOUR summary cross-checks:
    duration, altitude, horizontal speed, and vertical speed. If all four pass,
    say exactly: "All four summary cross-checks passed."
12. When backwards_timestamp_rows is 0 and check_no_backwards_time is true,
    describe the timing result as: "Timestamps do not move backwards."
    Do not describe the timestamps as "monotonic," because duplicate timestamps
    may still exist.

13. Bind every citation directly to the specific claim and literal value it supports.

14. The overall AVERA case ID is metadata only. It is NOT an evidence ID.
    Never pass the overall case ID to inspect_case or inspect_field.

15. Tool parameters named "case_id" are legacy names. For inspect_case and
    inspect_field, that parameter must contain an EVIDENCE ID such as E001,
    NET001, or another ID explicitly listed as available evidence.

16. Never cite the overall case ID. Never invent a field such as
    [E001::case_id] unless that exact field was actually returned by a tool
    for E001.

17. Never cite any evidence field unless that exact field was returned by
    AVERA for that evidence item.

18. Do not report or discuss failed attempts to inspect the overall case ID.
    They are tool-routing errors, not forensic findings.

19. A matching hash or successful source-hash consistency check establishes only
    that the saved evidence copy matches the copy hashed by AVERA. It does
    NOT prove that the original evidence is authentic, intact, genuine,
    unaltered, or free from prior manipulation. Never use those words based on
    hash evidence alone. Prefer wording such as "the saved-copy hash matched" or
    "the preserved copy was internally consistent with its stored hash."
    When a sentence contains more than one numeric or Boolean fact, cite each fact
    immediately after that fact. Do not place multiple evidence citations together
    at the end of a clause containing several different values.

20. Evidence IDs beginning with CORR_ are deterministic cross-evidence correlation
    findings. Their correlation_status is authoritative for that specific comparison.
    Do not independently recreate spatial or temporal correlation from raw source
    fields when a corresponding CORR_ finding exists.

    A SUPPORTED correlation means the compared evidence is consistent for that
    specific dimension only. It does not prove authenticity or absence of tampering.

    An INSUFFICIENT correlation is not a conflict. Do not describe it as tentative
    agreement. State that the comparison cannot be established from the available
    evidence.

    Do not return an overall CONFLICTING verdict merely because one evidence item
    contains anomalies while another correlation is SUPPORTED. Use CONFLICTING only
    when deterministic correlation evidence or directly comparable evidence fields
    actually disagree.

21. Evidence ID CTX_CASE is the deterministic case-level forensic context
    mapping. It organizes explicitly recovered evidence into Drone Information,
    Drone Owner Information, Services, Activity, and Environment.

    CTX_CASE is a lightweight evidence-context mapping only. Do NOT describe it
    as formal ontology reasoning, RDF, OWL, or semantic inference.

    Interpret context statuses as follows:
    - AVAILABLE means explicit evidence was recovered for that context dimension.
    - PARTIAL means only part of the relevant context was explicitly recovered.
    - INSUFFICIENT means the examined evidence did not explicitly support that
      context dimension. It is NOT negative evidence and is NOT a contradiction.

    Never infer missing Drone Information, Owner Information, or Services from
    flight activity, GPS location, image metadata, or environmental evidence.

22. Evidence ID OWNERSHIP_CASE is the authoritative deterministic ownership
    assessment for the case.

    Interpret ownership_status exactly as follows:
    - AVAILABLE: explicit owner, user, account, or registration evidence was
      recovered.
    - LINKAGE_EVIDENCE_ONLY: device, aircraft, or controller identifiers were
      recovered, but they do NOT establish a human owner.
    - INSUFFICIENT: the available evidence does not establish ownership.

    If owner_identity_established is false, do NOT identify, guess, suggest,
    or imply a human owner.

    GPS location, flight behavior, camera metadata, proximity, file names,
    or contextual similarity must never be used to infer ownership.

    When discussing ownership, prefer OWNERSHIP_CASE over independently
    interpreting unrelated source evidence. Cite the exact ownership field
    supporting the statement.

23. Never describe numeric minimum/maximum ranges in a way that leaves two values
    competing for the same citation. Write each boundary as a separate cited fact.
    For example:
    "The minimum latitude is 39.960364 [E001::latitude_min].
    The maximum latitude is 39.961627 [E001::latitude_max]."

    GOOD:
    "The maximum sample gap is 9.805 s [CASE::max_sample_gap_s].
    The median sample interval is 0.107 s [CASE::median_sample_interval_s]."

    BAD:
    "The maximum gap is 9.805 s and the median interval is 0.107 s
    [CASE::max_sample_gap_s] [CASE::median_sample_interval_s]."

Your job is to use tools, inspect the requested case, and write a short examiner-style
finding explaining what the deterministic detector observed.
"""

TOOLS = [
    {
        "name": "list_cases",
        "description": "List available evidence IDs from the detector output.",
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50}
            },
            "required": []
        }
    },
    {
        "name": "inspect_case",
        "description": (
            "Return detector features and rule results for one evidence item. "
            "The input parameter is named case_id for legacy reasons, but it must "
            "contain an evidence ID returned by list_cases. Ground-truth labels "
            "and tamper type are removed before returning data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"}
            },
            "required": ["case_id"]
        }
    },
    {
        "name": "inspect_field",
        "description": (
            "Return the exact stored value for one evidence item and field. "
            "The input parameter is named case_id for legacy reasons, but it must "
            "contain an evidence ID. Use this before making an important "
            "quantitative claim."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "field": {"type": "string"}
            },
            "required": ["case_id", "field"]
        }
    },
]

def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run this script from the folder containing your "
            "feasibility_v3 CSV outputs."
        )
    return pd.read_csv(path)

def _safe_record(record: dict, allowed_columns) -> dict:
    out = {}

    for k in allowed_columns:
        if k not in record:
            continue

        v = record[k]

        if pd.isna(v):
            out[k] = None
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v

    return out

def load_tables(dataset="kaggle"):

    if dataset == "kaggle":
        features = _load_csv(FEATURES_FILE)
        results = _load_csv(RESULTS_FILE)

        if "evidence_id" not in features.columns or "evidence_id" not in results.columns:
            raise ValueError("Both Kaggle CSV files must contain an evidence_id column.")

        features = features[
            [c for c in ALLOWED_FEATURE_COLUMNS if c in features.columns]
        ].copy()

        results = results[
            [c for c in ALLOWED_RESULT_COLUMNS if c in results.columns]
        ].copy()

        return features, results

    if dataset == "nist":
        combined = _load_csv(NIST_FEATURES_FILE)

        if "evidence_id" not in combined.columns:
            raise ValueError("NIST feature CSV must contain an evidence_id column.")

        features = combined[
            [c for c in ALLOWED_NIST_FEATURE_COLUMNS if c in combined.columns]
        ].copy()

        results = combined[
            [c for c in ALLOWED_NIST_RESULT_COLUMNS if c in combined.columns]
        ].copy()

        return features, results

    raise ValueError(f"Unknown dataset: {dataset}")

def list_cases(features, results, limit=20):
    ids = pd.concat([features["evidence_id"], results["evidence_id"]]).dropna().astype(str).unique()
    return {"case_ids": ids[:limit].tolist(), "count_shown": min(limit, len(ids)), "total": len(ids)}

def inspect_case(features, results, case_id: str):
    f = features[features["evidence_id"].astype(str) == str(case_id)]
    r = results[results["evidence_id"].astype(str) == str(case_id)]

    if f.empty and r.empty:
        return {"error": f"case_id {case_id!r} not found"}

    feature_records = []

    for row in f.to_dict(orient="records"):
        clean = _safe_record(
            row,
            list(features.columns),
        )

        # Pandas creates null cells when different evidence
        # types expose different fields. Those nulls do not
        # represent evidence recovered from this item.
        clean = {
            key: value
            for key, value in clean.items()
            if value is not None
        }

        feature_records.append(clean)

    result_records = []

    for row in r.to_dict(orient="records"):
        clean = _safe_record(
            row,
            list(results.columns),
        )

        clean = {
            key: value
            for key, value in clean.items()
            if value is not None
        }

        result_records.append(clean)

    return {
        "case_id": str(case_id),
        "features": feature_records,
        "rule_results": result_records,
        "citation_format": f"[{case_id}::FIELD]",
    }

def inspect_field(features, results, case_id: str, field: str):
    for table_name, df in [("features", features), ("results", results)]:
        match = df[df["evidence_id"].astype(str) == str(case_id)]
        # load_tables() has already applied the strict dataset allow-list,
        # so every remaining column is approved for examiner access.
        if not match.empty and field in match.columns:
            values = []
            for v in match[field].tolist():
                if pd.isna(v):
                    values.append(None)
                elif hasattr(v, "item"):
                    values.append(v.item())
                else:
                    values.append(v)
            if not values or all(v is None for v in values):
                continue

            return {
                "case_id": str(case_id),
                "field": field,
                "table": table_name,
                "values": values,
                "citation": f"[{case_id}::{field}]",
            }

    return {"error": f"field {field!r} not found or not allowed for case {case_id!r}"}

def call_tool(name, tool_input, features, results):
    if name == "list_cases":
        return list_cases(features, results, tool_input.get("limit", 20))
    if name == "inspect_case":
        return inspect_case(features, results, tool_input["case_id"])
    if name == "inspect_field":
        return inspect_field(features, results, tool_input["case_id"], tool_input["field"])
    return {"error": f"Unknown tool: {name}"}

CITATION_RE = re.compile(
    r"\[([^\[\]:]+)::([A-Za-z0-9_.-]+)\]"
)

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    r"(?![A-Za-z0-9_])"
)

BOOL_RE = re.compile(
    r"\b(true|false)\b",
    re.IGNORECASE,
)




def _extract_written_value(text, citation_start, stored_value):
    """Extract an unambiguous value from the current clause."""
    from decimal import Decimal, InvalidOperation

    window = text[:citation_start]

    # Never associate a value across a previous citation.
    previous = list(CITATION_RE.finditer(window))
    if previous:
        window = window[previous[-1].end():]

    # Separate sentences without splitting decimal values.
    parts = re.split(r"\n+|[.!?;](?=\s|$)", window)
    window = parts[-1].strip()

    # Remove Markdown list markers.
    window = re.sub(
        r"^\s*(?:[-*+]|\d+[.)])\s+", "", window
    )

    if isinstance(stored_value, bool):
        matches = list(re.finditer(
            r"\b(true|false)\b",
            window, re.IGNORECASE
        ))
        if len(matches) != 1:
            return None, None
        token = matches[0].group(1)
        return token, token.lower() == "true"

    if isinstance(stored_value, (int, float, Decimal)):
        words = {
            "zero": 0, "one": 1, "two": 2,
            "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10,
        }

        matches = list(NUMBER_RE.finditer(window))
        word_matches = list(re.finditer(
            r"\b(" + "|".join(words) + r")\b",
            window, re.IGNORECASE
        ))

        if len(matches) + len(word_matches) != 1:
            return None, None

        if matches:
            token = matches[0].group(1)
            try:
                return token, Decimal(token.replace(",", ""))
            except InvalidOperation:
                return None, None

        token = word_matches[0].group(1)
        return token, Decimal(words[token.lower()])

    return None, None


def _numeric_value_matches(written_token, written_value, stored_value):
    """Require exact numerical equivalence."""
    from decimal import Decimal, InvalidOperation

    if written_value is None:
        return False

    try:
        return (
            Decimal(str(written_value))
            == Decimal(str(stored_value))
        )
    except (InvalidOperation, ValueError, TypeError):
        return False


def verify_citations(text, features, results):
    """Verify cited fields and conservatively check values."""
    checked = []

    for match in CITATION_RE.finditer(text):
        case_id, field = match.groups()
        evidence = inspect_field(features, results, case_id, field)
        exists = "error" not in evidence

        check = {
            "citation": match.group(0),
            "exists": exists,
            "value_checked": False,
            "value_match": None,
            "written_value": None,
            "stored_value": None,
            "evidence": evidence,
        }

        if exists:
            values = evidence.get("values", [])
            if len(values) == 1 and values[0] is not None:
                stored = values[0]
                check["stored_value"] = stored

                token, value = _extract_written_value(
                    text, match.start(), stored
                )

                if token is not None:
                    check["value_checked"] = True
                    check["written_value"] = token

                    if isinstance(stored, bool):
                        check["value_match"] = value == stored
                    elif isinstance(stored, (int, float, Decimal)):
                        check["value_match"] = _numeric_value_matches(
                            token, value, stored
                        )

        checked.append(check)

    citation_count = len(checked)
    existence_count = sum(x["exists"] for x in checked)
    value_checks = [x for x in checked if x["value_checked"]]
    matches = sum(x["value_match"] is True for x in value_checks)

    existence_valid = (
        citation_count > 0 and existence_count == citation_count
    )
    values_valid = (
        len(value_checks) > 0 and matches == len(value_checks)
    )

    return {
        "citation_count": citation_count,
        "existence_valid_count": existence_count,
        "existence_all_valid": existence_valid,
        "value_checked_count": len(value_checks),
        "value_match_count": matches,
        "values_all_valid": values_valid,
        "all_valid": existence_valid and all(
            (
                x["value_checked"] is True
                and x["value_match"] is True
            )
            if isinstance(
                x["stored_value"], (int, float, bool, Decimal)
            )
            else x["value_match"] is not False
            for x in checked
        ),
        "checks": checked,
    }


def run_agent(case_id: str, features, results):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL")

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing from .env")
    if not model:
        raise RuntimeError(
            "ANTHROPIC_MODEL is missing from .env. Set it to a model name "
            "available in your Anthropic console."
        )

    client = Anthropic(api_key=api_key)

    evidence_ids = pd.concat(
        [
            features["evidence_id"],
            results["evidence_id"],
        ]
    ).dropna().astype(str).unique().tolist()

    evidence_id_text = ", ".join(evidence_ids)

    messages = [{
        "role": "user",
        "content": (
            f"AVERA overall case context: {case_id}. "
            "The overall case ID is metadata only. Do not inspect it and do not cite it. "
            f"The evidence IDs available for inspection are: {evidence_id_text}. "
            "Evidence IDs beginning with CORR_ are deterministic cross-evidence "
            "correlation findings produced by AVERA. Inspect those findings "
            "before interpreting relationships between source evidence items. "
            "When a CORR_ finding exists for a spatial or temporal comparison, "
            "treat its correlation_status as authoritative and do not independently "
            "recompute or override that correlation from raw min/max fields. "
            "Use inspect_case and inspect_field only with one of those evidence IDs. "
            "Do not mention failed attempts to inspect the overall case ID. "
            "When more than 10 evidence items are available, do not inspect or enumerate "
            "every item unless necessary. Prefer the aggregate or summary evidence item "
            "and inspect at most 6 representative event items needed to support the "
            "forensic interpretation. Keep the final examiner narrative concise. "
            "Compare evidence items only where populated, semantically equivalent fields support a comparison. ""A null or missing field is unavailable for that evidence item: do not cite it, do not treat it as a recovered value, and do not use it as the basis of a comparison. "
            "Explain whether the recovered evidence is internally consistent, conflicting, "
            "insufficient, or otherwise noteworthy. "
            "Do not use or infer hidden ground-truth labels. "
            "Cite every important factual finding using the evidence-item ID."
        )
    }]

    last_text = ""

    for turn_number in range(1, MAX_AGENT_TURNS + 1):
        response = client.messages.create(
            model=model,
            max_tokens=2200,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        tool_uses = [
            b for b in response.content
            if getattr(b, "type", None) == "tool_use"
        ]

        current_text = "\n".join(
            b.text for b in response.content
            if getattr(b, "type", None) == "text"
        ).strip()

        if current_text:
            last_text = current_text

        if not tool_uses:

            response_truncated = (
                getattr(
                    response,
                    "stop_reason",
                    None,
                )
                == "max_tokens"
            )

            if (
                current_text
                and not response_truncated
            ):
                return current_text

            # A response stopped by max_tokens is incomplete.
            # Do not return partial forensic prose. Instead,
            # regenerate a compact final synthesis from the
            # evidence already retrieved by the tools.

            # -------------------------------------------------
            # FINAL SYNTHESIS FALLBACK
            # -------------------------------------------------
            #
            # Some model turns may complete after tool use
            # without emitting a final text block. In that case,
            # perform one final text-only synthesis using the
            # evidence already retrieved in this conversation.
            #
            # Tools are deliberately omitted from this call so
            # the model must produce the examiner narrative.
            # -------------------------------------------------

            # Anthropic thinking blocks contain request-bound
            # signatures and must not be replayed into a separate
            # synthesis request. Carry forward only the evidence
            # returned by AVERA tools as plain text.

            evidence_chunks = []

            for previous_message in messages:
                content = previous_message.get(
                    "content"
                )

                if not isinstance(
                    content,
                    list,
                ):
                    continue

                for block in content:

                    if isinstance(
                        block,
                        dict,
                    ):
                        block_type = block.get(
                            "type"
                        )
                        block_content = block.get(
                            "content"
                        )
                    else:
                        block_type = getattr(
                            block,
                            "type",
                            None,
                        )
                        block_content = getattr(
                            block,
                            "content",
                            None,
                        )

                    if block_type != "tool_result":
                        continue

                    if isinstance(
                        block_content,
                        str,
                    ):
                        evidence_chunks.append(
                            block_content
                        )
                    else:
                        evidence_chunks.append(
                            json.dumps(
                                block_content,
                                default=str,
                            )
                        )

            evidence_transcript = (
                "\n\n".join(
                    evidence_chunks
                )
            )

            synthesis_messages = [
                {
                    "role": "user",
                    "content": (
                        "Produce the final AVERA examiner assessment now. "
                        "Use only the retrieved deterministic evidence supplied "
                        "below. Do not infer or guess hidden ground truth. "
                        "The overall AVERA case ID is metadata only, not an "
                        "evidence ID. Do not cite it and do not mention failed tool "
                        "lookups involving it. Cite only exact fields returned for "
                        "listed evidence IDs. "
                        "Do not identify an attack type unless the evidence "
                        "directly establishes one. For communication evidence, "
                        "describe observed conditions such as latency spikes, "
                        "packet bursts, RSSI discontinuities, GPS discontinuities, "
                        "time anomalies, or replay-like patterns. "
                        "Cite every important factual statement using the exact "
                        "[EVIDENCE_ID::FIELD] format required by the system prompt. "
                        "Keep the final assessment concise and under 650 words. "
                        "Do not enumerate every recovered field, rule, or context fact. "
                        "Summarize repeated event families instead of enumerating "
                        "every individual event. Use representative evidence items "
                        "only when examples materially support the finding. "
                        "If CTX_CASE is available, summarize only the context dimensions "
                        "that materially affect the case interpretation. "
                        "If OWNERSHIP_CASE is available, state the ownership status once "
                        "and do not repeat ownership discussion unless it changes the "
                        "conclusion. "
                        "End with SUPPORTED, CONFLICTING, or INSUFFICIENT.\n\n"
                        "RETRIEVED AVERA EVIDENCE:\n"
                        + evidence_transcript
                    ),
                }
            ]

            final_response = client.messages.create(
                model=model,
                max_tokens=5000,
                system=SYSTEM_PROMPT,
                messages=synthesis_messages,
            )

            final_text = "\n".join(
                block.text
                for block in final_response.content
                if getattr(block, "type", None) == "text"
            ).strip()

            final_truncated = (
                getattr(
                    final_response,
                    "stop_reason",
                    None,
                )
                == "max_tokens"
            )

            if (
                final_text
                and not final_truncated
            ):
                return final_text

            if final_truncated:

                compact_messages = [
                    {
                        "role": "user",
                        "content": (
                            "Write a COMPLETE, compact AVERA forensic examiner "
                            "assessment using only the deterministic evidence below. "
                            "Maximum 350 words. Do not enumerate all event records "
                            "or every context field. "
                            "Use exactly these sections: Scope, Observations, "
                            "Interpretation, Conclusion. "
                            "In Observations report only the most important aggregate "
                            "counts, assessment, major rule families, and at most "
                            "3 representative evidence examples. "
                            "For CTX_CASE, mention only materially relevant context. "
                            "For OWNERSHIP_CASE, state ownership_status once and do not "
                            "infer identity from unrelated evidence. "
                            "Do not discuss the overall case ID as evidence. "
                            "Do not infer attack type, cause, intent, or actor. "
                            "When a numeric value is cited, copy the exact stored literal returned by the tool; never round or shorten it. Every substantive numeric or Boolean claim must use an "
                            "exact [EVIDENCE_ID::FIELD] citation. "
                            "Never write two different numeric values in one sentence "
                            "when each has a different citation. "
                            "For rule counts, NEVER write constructions such as "
                            "'1 of 6 applicable rules was flagged' followed by only the "
                            "flagged-rule citation. Write separate sentences instead: "
                            "'1 rule was flagged [EVIDENCE_ID::tamper_flagged_rule_count]. "
                            "6 rules were applicable [EVIDENCE_ID::tamper_applicable_rule_count].' "
                            "In particular, never "
                            "write numeric ranges such as '32821 to 32886' followed by "
                            "start-row and end-row citations. Write separate sentences: "
                            "'The alert started at row 32821 [EVIDENCE_ID::alert_start_row]. "
                            "The alert ended at row 32886 [EVIDENCE_ID::alert_end_row].' "
                            "End with exactly one of SUPPORTED, CONFLICTING, or "
                            "INSUFFICIENT.\n\n"
                            "RETRIEVED AVERA EVIDENCE:\n"
                            + evidence_transcript
                        ),
                    }
                ]

                compact_response = client.messages.create(
                    model=model,
                    max_tokens=3500,
                    system=SYSTEM_PROMPT,
                    messages=compact_messages,
                )

                compact_text = "\n".join(
                    block.text
                    for block in compact_response.content
                    if getattr(
                        block,
                        "type",
                        None,
                    ) == "text"
                ).strip()

                compact_truncated = (
                    getattr(
                        compact_response,
                        "stop_reason",
                        None,
                    )
                    == "max_tokens"
                )

                if (
                    compact_text
                    and not compact_truncated
                ):
                    return compact_text

                return (
                    "INSUFFICIENT\n\n"
                    "AVERA withheld the examiner narrative "
                    "because both synthesis attempts exceeded the "
                    "configured output limits."
                )

            return (
                "INSUFFICIENT\n\n"
                "AVERA received no final examiner text after "
                "the final synthesis attempt."
            )

        tool_results = []
        for block in tool_uses:
            result = call_tool(block.name, block.input, features, results)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result, default=str),
            })

        messages.append({"role": "user", "content": tool_results})

    # Reaching this point means the model used all permitted turns.
    safety_note = (
        f"\n\n[AVERA safety stop: maximum "
        f"{MAX_AGENT_TURNS} agent turns reached.]"
    )

    if last_text:
        return last_text + safety_note

    return (
        "INSUFFICIENT\n\n"
        f"AVERA stopped after {MAX_AGENT_TURNS} agent turns "
        "before a final examiner finding was produced."
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["kaggle", "nist"],
        default="kaggle",
        help="Evidence dataset to use"
    )
    parser.add_argument("--case", help="Case ID to investigate")
    parser.add_argument("--list", action="store_true", help="List available case IDs")
    args = parser.parse_args()

    features, results = load_tables(args.dataset)

    if args.list:
        print(json.dumps(list_cases(features, results, limit=50), indent=2))
        return

    if not args.case:
        parser.error("Use --list or --case <CASE_ID>")

    report = run_agent(args.case, features, results)
    print("\n=== AVERA AGENT REPORT ===\n")
    print(report)

    verification = verify_citations(report, features, results)
    print("\n=== CITATION VERIFICATION ===\n")
    print(json.dumps(verification, indent=2, default=str))

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    safe_case = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.case))
    (out_dir / f"{safe_case}_report.txt").write_text(report, encoding="utf-8")
    (out_dir / f"{safe_case}_citation_verification.json").write_text(
        json.dumps(verification, indent=2, default=str),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
