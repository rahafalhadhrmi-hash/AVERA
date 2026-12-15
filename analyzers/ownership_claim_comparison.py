"""
AVERA ownership claim comparison.

Compares examiner-provided aircraft serial numbers against
explicitly recovered aircraft serial identifiers.

A matching device identifier does not establish legal ownership.
"""

METHOD_VERSION = "AVERA Ownership Claim Comparison v2"

AIRCRAFT_SERIAL_FIELDS = {
    "serial_number",
    "aircraft_serial",
    "drone_serial",
}

UNKNOWN_VALUES = {
    "",
    "unknown",
    "n/a",
    "none",
    "not provided",
}


def normalize(value):
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if value.casefold() in UNKNOWN_VALUES:
        return ""
    return value.casefold()


def compare_ownership_claim(profile, ownership_evidence):
    profile = profile if isinstance(profile, dict) else {}
    evidence = (
        ownership_evidence
        if isinstance(ownership_evidence, dict)
        else {}
    )

    drone = profile.get("drone") or {}
    claim = profile.get("ownership_claim") or {}

    if not isinstance(drone, dict):
        drone = {}
    if not isinstance(claim, dict):
        claim = {}

    claimed_owner = normalize(claim.get("claimed_owner"))
    claimed_serial = normalize(
        drone.get("claimed_serial_number")
    )

    owner_facts = evidence.get("owner_facts", [])
    linkage_facts = evidence.get("linkage_facts", [])

    if not isinstance(owner_facts, list):
        owner_facts = []
    if not isinstance(linkage_facts, list):
        linkage_facts = []

    matches = []
    conflicts = []

    if claimed_serial:
        for fact in linkage_facts:
            if not isinstance(fact, dict):
                continue

            field = fact.get("field")
            if field not in AIRCRAFT_SERIAL_FIELDS:
                continue

            recovered = normalize(fact.get("value"))
            evidence_id = fact.get("evidence_id")

            # Only compare traceable, non-empty identifiers.
            if not recovered or not evidence_id:
                continue

            finding = {
                "field": field,
                "evidence_id": evidence_id,
                "claimed_value": drone.get(
                    "claimed_serial_number"
                ),
                "recovered_value": fact.get("value"),
            }

            if recovered == claimed_serial:
                matches.append(finding)
            else:
                conflicts.append(finding)

    if matches and conflicts:
        status = "CONFLICTING"
    elif conflicts:
        status = "CONFLICTING"
    elif matches:
        status = "CORROBORATED"
    else:
        status = "INCONCLUSIVE"

    summaries = {
        "CORROBORATED": (
            "The claimed aircraft serial number matches "
            "recovered device evidence. Legal ownership "
            "is not established."
        ),
        "CONFLICTING": (
            "Recovered aircraft serial identifiers conflict "
            "with the examiner-provided claim, or recovered "
            "identifiers disagree. Further examination "
            "is required."
        ),
        "INCONCLUSIVE": (
            "No comparable, traceable aircraft serial "
            "evidence was available to evaluate the claim."
        ),
    }

    return {
        "method_version": METHOD_VERSION,
        "status": status,
        "claimed_owner_provided": bool(claimed_owner),
        "claimed_serial_provided": bool(claimed_serial),
        "recovered_owner_fact_count": len(owner_facts),
        "recovered_linkage_fact_count": len(linkage_facts),
        "matches": matches,
        "conflicts": conflicts,
        "summary": summaries[status],
        "comparison_implemented": True,
        "comparison_scope": "aircraft_serial_only",
        "legal_ownership_established": False,
    }
