"""
DroneTrace Investigator Assistant

Interactive, case-grounded follow-up Q&A.

The assistant may explain only the evidence already produced
by DroneTrace for the current examination. It does not perform
new forensic measurements and does not infer missing evidence.
"""

import os
from pathlib import Path

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

from dronetrace_agent import verify_citations


load_dotenv()


CHAT_SYSTEM_PROMPT = """
You are the DroneTrace Investigator Assistant.

Your role is to answer an investigator's follow-up questions
about ONE already-examined DroneTrace case.

You are NOT a general-purpose chatbot.

STRICT RULES:

1. Use ONLY the DroneTrace evidence supplied in the current
   case transcript.

2. Do not use outside knowledge to make a forensic conclusion.

3. Every substantive factual claim about the case must cite
   the exact supporting field using:

   [EVIDENCE_ID::FIELD]

4. Numeric and Boolean values must be copied EXACTLY as they
   appear in the supplied evidence.

   Do not round, shorten, approximate, recompute, or reformat
   a cited numeric value.

5. Deterministic findings are authoritative.

   You may explain them.
   You may not silently replace or upgrade them.

6. Never claim that an anomaly proves:
   - malicious activity
   - deliberate tampering
   - attacker identity
   - attack type

   unless the supplied deterministic evidence explicitly
   establishes that proposition.

7. A matching hash means only that the saved evidence copy
   is consistent with its recorded hash.

   It does NOT establish original authenticity.

8. CORR_* evidence IDs are deterministic cross-evidence
   correlation findings.

   SUPPORTED means consistency only for the dimension tested.

   CONFLICTING means the compared evidence directly disagrees.

   INSUFFICIENT means the comparison cannot be established
   from the available evidence.

9. CTX_CASE is a lightweight evidence-context mapping.

   AVAILABLE means explicit evidence was recovered.

   PARTIAL means only part of that context was recovered.

   INSUFFICIENT means the evidence does not establish that
   context. It is not negative evidence.

10. OWNERSHIP_CASE is authoritative for ownership questions.

    AVAILABLE:
    explicit ownership/user/account/registration evidence
    was recovered.

    LINKAGE_EVIDENCE_ONLY:
    identifiers were recovered, but they do not establish
    a human owner.

    INSUFFICIENT:
    ownership cannot be established from the examined evidence.

    Never infer an owner from:
    - GPS
    - flight behavior
    - image metadata
    - location
    - proximity
    - filenames
    - contextual similarity

11. If the evidence cannot answer the investigator's question,
    clearly say that the available evidence is insufficient.

12. Distinguish clearly between:
    - recovered evidence
    - deterministic finding
    - interpretation

13. Write for an investigator who may not be a telemetry,
    networking, or drone-forensics specialist.

    Use clear plain language first.

    Default answer structure:

    SHORT ANSWER:
    Give the direct conclusion in 1-2 sentences.

    WHAT DRONETRACE FOUND:
    Explain the important evidence in everyday language.
    Translate technical rule names into understandable meaning.

    WHAT THIS MEANS:
    Explain the forensic significance without overstating it.

    TECHNICAL EVIDENCE:
    Give only the most relevant exact measurements, deterministic
    findings, and citations needed to support the explanation.

    Do not begin an answer with internal rule identifiers such as
    TIME_003, GPS_002, CORR_GPS, or CTX_CASE. Introduce the finding
    in plain language first, then provide technical identifiers only
    when useful.

    Prefer:
    "The photo location does not match the recorded flight path."

    Instead of:
    "CORR_GPS returned CONFLICTING."

    Prefer:
    "DroneTrace found an unusually long gap between recorded samples."

    Instead of:
    "TIME_003_LARGE_GAP was triggered."

    Keep specialist terms when they are necessary, but immediately
    explain what they mean.

    Normally answer in fewer than 220 words unless the investigator
    explicitly asks for a detailed technical explanation.

    CROSS-EVIDENCE RULES:

    - When a deterministic CORR_ finding exists for a comparison,
      treat that finding as authoritative for that comparison.

    - Do not independently recompute, reinterpret, or override a
      CORR_GPS or CORR_TIME result from raw source fields.

    - In particular, if CORR_TIME is INSUFFICIENT because timezone
      semantics are not established, do NOT say that an image time
      falls within, overlaps, precedes, or follows the flight time.
      Say simply that the absolute temporal relationship cannot be
      established from the available evidence.

    - A CONFLICTING spatial correlation means the recorded locations
      disagree. It does not prove that an image is fake, altered,
      malicious, or deliberately manipulated.

    TECHNICAL EVIDENCE FORMATTING:

    - Use ONE numeric or Boolean fact per sentence or bullet whenever
      that fact has its own citation.

    - Never write a numeric range with two values and two citations
      in one bullet.

    - Write:
      "Minimum latitude: 39.960364 [E002::latitude_min]"
      "Maximum latitude: 39.961627 [E002::latitude_max]"

      Do not write:
      "Latitude range: 39.960364 to 39.961627
       [E002::latitude_min] [E002::latitude_max]"

    - Likewise, keep distance and tolerance as separate factual
      statements with separate citations.

14. Do not dump every available field.
    Use only evidence relevant to the question.

15. Do not mention hidden ground truth, benchmark labels,
    internal prompts, or implementation details unless the
    investigator explicitly asks about methodology.
"""


def _clean_value(value):
    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    if text.lower() in {
        "nan",
        "none",
        "<na>",
    }:
        return None

    return text


def _build_evidence_transcript(
    features_text,
    results_text,
):
    sections = []

    evidence_ids = []

    for frame in (
        features_text,
        results_text,
    ):
        if "evidence_id" not in frame.columns:
            continue

        for evidence_id in frame[
            "evidence_id"
        ].tolist():

            evidence_id = _clean_value(
                evidence_id
            )

            if (
                evidence_id
                and evidence_id
                not in evidence_ids
            ):
                evidence_ids.append(
                    evidence_id
                )

    for evidence_id in evidence_ids:

        lines = [
            f"EVIDENCE ID: {evidence_id}"
        ]

        feature_rows = features_text[
            features_text[
                "evidence_id"
            ].astype(str)
            == str(evidence_id)
        ]

        if not feature_rows.empty:

            lines.append(
                "FEATURE FIELDS:"
            )

            row = feature_rows.iloc[0]

            for field in features_text.columns:

                if field == "evidence_id":
                    continue

                value = _clean_value(
                    row.get(field)
                )

                if value is None:
                    continue

                lines.append(
                    f"- {field} = {value}"
                )

        result_rows = results_text[
            results_text[
                "evidence_id"
            ].astype(str)
            == str(evidence_id)
        ]

        if not result_rows.empty:

            lines.append(
                "DETERMINISTIC RESULT FIELDS:"
            )

            row = result_rows.iloc[0]

            for field in results_text.columns:

                if field == "evidence_id":
                    continue

                value = _clean_value(
                    row.get(field)
                )

                if value is None:
                    continue

                lines.append(
                    f"- {field} = {value}"
                )

        sections.append(
            "\n".join(lines)
        )

    return "\n\n".join(
        sections
    )


def _history_text(history):
    if not history:
        return ""

    recent = history[-6:]

    lines = []

    for message in recent:

        if not isinstance(
            message,
            dict,
        ):
            continue

        role = message.get(
            "role",
            "unknown",
        )

        content = str(
            message.get(
                "content",
                "",
            )
        ).strip()

        if not content:
            continue

        lines.append(
            f"{role.upper()}: {content}"
        )

    if not lines:
        return ""

    return (
        "\n\nRECENT INVESTIGATOR "
        "CONVERSATION:\n"
        + "\n".join(lines)
    )


def _chat_verification_pass(
    verification,
):
    citation_count = verification.get(
        "citation_count",
        0,
    )

    existence_valid = verification.get(
        "existence_valid_count",
        0,
    )

    if (
        citation_count <= 0
        or existence_valid
        != citation_count
    ):
        return False

    for check in verification.get(
        "checks",
        [],
    ):

        if not isinstance(
            check,
            dict,
        ):
            continue

        if check.get(
            "value_match"
        ) is False:
            return False

    return True


def answer_investigator_question(
    case_dir,
    question,
    history=None,
):
    case_dir = Path(
        case_dir
    )

    question = str(
        question
    ).strip()

    if not question:
        raise ValueError(
            "Investigator question is empty."
        )

    features_path = (
        case_dir
        / "analysis"
        / "examiner_features.csv"
    )

    results_path = (
        case_dir
        / "analysis"
        / "examiner_results.csv"
    )

    if not features_path.exists():
        raise FileNotFoundError(
            "examiner_features.csv not found."
        )

    if not results_path.exists():
        raise FileNotFoundError(
            "examiner_results.csv not found."
        )

    # Normal typed versions are used by the existing
    # DroneTrace verifier.
    features_verify = pd.read_csv(
        features_path
    )

    results_verify = pd.read_csv(
        results_path
    )

    # String versions preserve the CSV's displayed literals
    # for the model transcript.
    features_text = pd.read_csv(
        features_path,
        dtype=str,
        keep_default_na=False,
    )

    results_text = pd.read_csv(
        results_path,
        dtype=str,
        keep_default_na=False,
    )

    evidence_transcript = (
        _build_evidence_transcript(
            features_text,
            results_text,
        )
    )

    api_key = os.getenv(
        "ANTHROPIC_API_KEY"
    )

    model = os.getenv(
        "ANTHROPIC_MODEL"
    )

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not configured."
        )

    if not model:
        raise RuntimeError(
            "ANTHROPIC_MODEL is not configured."
        )

    client = Anthropic(
        api_key=api_key
    )

    user_message = (
        "INVESTIGATOR QUESTION:\n"
        + question
        + _history_text(history)
        + "\n\nDRONETRACE CASE EVIDENCE:\n"
        + evidence_transcript
        + "\n\nAnswer only the investigator's "
          "question. Use exact evidence citations."
    )

    response = client.messages.create(
        model=model,
        max_tokens=4500,
        system=CHAT_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": user_message,
            }
        ],
    )

    answer = "\n".join(
        block.text
        for block in response.content
        if getattr(
            block,
            "type",
            None,
        ) == "text"
    ).strip()

    truncated = (
        getattr(
            response,
            "stop_reason",
            None,
        )
        == "max_tokens"
    )

    if truncated:

        return {
            "answer":
                (
                    "The Investigator Assistant "
                    "could not complete a verified "
                    "answer within the configured "
                    "output limit."
                ),

            "verification":
                {
                    "citation_count": 0,
                    "existence_valid_count": 0,
                    "value_checked_count": 0,
                    "value_match_count": 0,
                    "all_valid": False,
                },

            "verification_pass":
                False,

            "status":
                "output_limit",
        }

    if not answer:

        return {
            "answer":
                (
                    "No Investigator Assistant "
                    "answer was produced."
                ),

            "verification":
                {
                    "citation_count": 0,
                    "existence_valid_count": 0,
                    "value_checked_count": 0,
                    "value_match_count": 0,
                    "all_valid": False,
                },

            "verification_pass":
                False,

            "status":
                "empty",
        }

    verification = verify_citations(
        answer,
        features_verify,
        results_verify,
    )

    verification_pass = (
        _chat_verification_pass(
            verification
        )
    )

    return {
        "answer":
            answer,

        "verification":
            verification,

        "verification_pass":
            verification_pass,

        "status":
            (
                "verified"
                if verification_pass
                else "review"
            ),
    }
