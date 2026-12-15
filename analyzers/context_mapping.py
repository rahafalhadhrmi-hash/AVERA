"""
DroneTrace lightweight Iqbal-aligned forensic context mapping.

This module does NOT implement a formal RDF/OWL ontology.

It organizes explicitly recovered case evidence into five
high-level forensic context dimensions:

- Drone Information
- Drone Owner Information
- Services
- Activity
- Environment

Missing context is reported as INSUFFICIENT.
Nothing is inferred merely to populate a category.
"""

METHOD_VERSION = "DroneTrace Context Mapping v1"


DRONE_IDENTIFIER_FIELDS = (
    "drone_model",
    "aircraft_model",
    "aircraft_type",
    "drone_type",
    "serial_number",
    "aircraft_serial",
    "drone_serial",
    "uuid",
    "mac_address",
    "controller_id",
    "controller_serial",
)


OWNER_FIELDS = (
    "owner_name",
    "user_name",
    "username",
    "user_type",
    "account_name",
    "account_id",
    "account_email",
    "email",
    "apple_id",
    "purchase_date",
    "date_of_purchase",
    "address",
    "license_number",
    "licence_number",
)


SERVICE_FIELDS = (
    "service",
    "services",
    "service_type",
    "purpose",
    "mission_type",
    "use_case",
)


ACTIVITY_FIELDS = (
    "flight_state_counts",
    "total_rows",
)


ENVIRONMENT_TIME_FIELDS = (
    "time_start",
    "time_end",
    "capture_time_raw",
    "datetime_original",
)


ENVIRONMENT_LOCATION_FIELDS = (
    "latitude",
    "longitude",
    "latitude_min",
    "latitude_max",
    "longitude_min",
    "longitude_max",
    "altitude_min",
    "altitude_max",
    "max_altitude_m",
)


def _present(value):
    if value is None:
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)

    return True


def _facts_from_fields(
    evidence_items,
    fields,
):
    facts = []

    for item in evidence_items:

        analysis = item.get(
            "analysis",
            {},
        )

        if not isinstance(
            analysis,
            dict,
        ):
            continue

        extracted = analysis.get(
            "extracted",
            {},
        )

        if not isinstance(
            extracted,
            dict,
        ):
            continue

        evidence_id = item.get(
            "evidence_id",
            analysis.get(
                "evidence_id",
                "UNKNOWN",
            ),
        )

        for field in fields:

            value = extracted.get(field)

            if not _present(value):
                continue

            facts.append(
                {
                    "evidence_id": evidence_id,
                    "field": field,
                    "value": value,
                }
            )

    return facts


def build_context_map(
    evidence_items,
    correlations=None,
):
    evidence_items = [
        item
        for item in (evidence_items or [])
        if isinstance(item, dict)
    ]

    correlations = [
        finding
        for finding in (correlations or [])
        if isinstance(finding, dict)
    ]

    drone_info = _facts_from_fields(
        evidence_items,
        DRONE_IDENTIFIER_FIELDS,
    )

    owner_info = _facts_from_fields(
        evidence_items,
        OWNER_FIELDS,
    )

    services = _facts_from_fields(
        evidence_items,
        SERVICE_FIELDS,
    )

    activity = _facts_from_fields(
        evidence_items,
        ACTIVITY_FIELDS,
    )

    time_facts = _facts_from_fields(
        evidence_items,
        ENVIRONMENT_TIME_FIELDS,
    )

    location_facts = _facts_from_fields(
        evidence_items,
        ENVIRONMENT_LOCATION_FIELDS,
    )

    environment_correlations = []

    for finding in correlations:

        finding_id = str(
            finding.get(
                "finding_id",
                "",
            )
        )

        if not (
            finding_id.startswith("CORR_GPS_")
            or finding_id.startswith("CORR_TIME_")
        ):
            continue

        environment_correlations.append(
            {
                "finding_id":
                    finding_id,

                "status":
                    finding.get("status"),

                "evidence_ids":
                    finding.get(
                        "evidence_ids",
                        [],
                    ),

                "summary":
                    finding.get("summary"),
            }
        )

    if time_facts and location_facts:
        environment_status = "AVAILABLE"

    elif time_facts or location_facts:
        environment_status = "PARTIAL"

    else:
        environment_status = "INSUFFICIENT"

    dimensions = {
        "Drone Information": {
            "status":
                "AVAILABLE"
                if drone_info
                else "INSUFFICIENT",

            "facts":
                drone_info,

            "note":
                (
                    "Only explicit aircraft, drone, or "
                    "controller identifiers are mapped. "
                    "Image camera metadata is not treated "
                    "as a drone identifier."
                ),
        },

        "Drone Owner Information": {
            "status":
                "AVAILABLE"
                if owner_info
                else "INSUFFICIENT",

            "facts":
                owner_info,

            "note":
                (
                    "Ownership is reported only when explicit "
                    "user, account, registration, or ownership "
                    "evidence is recovered."
                ),
        },

        "Services": {
            "status":
                "AVAILABLE"
                if services
                else "INSUFFICIENT",

            "facts":
                services,

            "note":
                (
                    "Purpose or service is not inferred from "
                    "flight behavior, imagery, or location."
                ),
        },

        "Activity": {
            "status":
                "AVAILABLE"
                if activity
                else "INSUFFICIENT",

            "facts":
                activity,

            "note":
                (
                    "Activity context is based on explicit "
                    "flight-state or telemetry evidence."
                ),
        },

        "Environment": {
            "status":
                environment_status,

            "facts":
                time_facts + location_facts,

            "time_facts":
                time_facts,

            "location_facts":
                location_facts,

            "correlation_findings":
                environment_correlations,

            "note":
                (
                    "Environment covers recovered temporal "
                    "and spatial context. Correlation status "
                    "remains deterministic and is not "
                    "reinterpreted by this mapper."
                ),
        },
    }

    counts = {
        "AVAILABLE": 0,
        "PARTIAL": 0,
        "INSUFFICIENT": 0,
    }

    for dimension in dimensions.values():

        status = dimension["status"]

        if status in counts:
            counts[status] += 1

    return {
        "method_version":
            METHOD_VERSION,

        "mapping_type":
            "lightweight_evidence_context_mapping",

        "formal_ontology_reasoning":
            False,

        "inference_policy":
            (
                "Only explicitly recovered evidence is "
                "mapped. Missing context is not inferred."
            ),

        "dimensions":
            dimensions,

        "coverage_summary":
            counts,
    }
