"""
DroneTrace ownership-evidence assessment.

Ownership is never inferred from flight behavior, location,
camera metadata, or unsupported contextual clues.

Possible statuses:

AVAILABLE
    Explicit owner/user/account evidence was recovered.

LINKAGE_EVIDENCE_ONLY
    Drone/controller/device identifiers were recovered, but
    they do not identify a person.

INSUFFICIENT
    No explicit ownership or device-linkage evidence was
    recovered.
"""

METHOD_VERSION = "DroneTrace Ownership Evidence v1"


def build_ownership_assessment(
    context_mapping,
):
    dimensions = (
        context_mapping.get(
            "dimensions",
            {},
        )
        if isinstance(
            context_mapping,
            dict,
        )
        else {}
    )

    owner_dimension = dimensions.get(
        "Drone Owner Information",
        {},
    )

    drone_dimension = dimensions.get(
        "Drone Information",
        {},
    )

    owner_facts = owner_dimension.get(
        "facts",
        [],
    )

    linkage_facts = drone_dimension.get(
        "facts",
        [],
    )

    if not isinstance(
        owner_facts,
        list,
    ):
        owner_facts = []

    if not isinstance(
        linkage_facts,
        list,
    ):
        linkage_facts = []

    if owner_facts:

        status = "AVAILABLE"

        summary = (
            "Explicit ownership or user-identifying "
            "evidence was recovered from the examined "
            "case evidence."
        )

        owner_identity_established = True

    elif linkage_facts:

        status = "LINKAGE_EVIDENCE_ONLY"

        summary = (
            "Device or controller identifiers were "
            "recovered, but the available evidence does "
            "not identify or establish a human owner."
        )

        owner_identity_established = False

    else:

        status = "INSUFFICIENT"

        summary = (
            "No explicit owner identity, account, "
            "registration, or device-linkage evidence "
            "sufficient to establish ownership was "
            "recovered."
        )

        owner_identity_established = False

    return {
        "method_version":
            METHOD_VERSION,

        "status":
            status,

        "owner_identity_established":
            owner_identity_established,

        "owner_fact_count":
            len(owner_facts),

        "linkage_fact_count":
            len(linkage_facts),

        "owner_facts":
            owner_facts,

        "linkage_facts":
            linkage_facts,

        "summary":
            summary,

        "inference_policy":
            (
                "Ownership is reported only from explicit "
                "recovered owner, account, registration, "
                "or device-linkage evidence. Flight path, "
                "location, imagery, or behavioral evidence "
                "is not used to infer a person's identity."
            ),
    }
