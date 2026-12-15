from pathlib import Path
import json

import pandas as pd

from agents.avera_agent import (
    run_agent,
    verify_citations,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _safe_cell(value):
    """
    Keep examiner tables simple and citation-safe.

    Nested structures are serialized rather than placed directly
    into pandas cells.
    """
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            sort_keys=True,
            default=str,
        )

    return value


def run_examiner_for_case(case_dir, *, enable_ai=True):
    """
    Run the evidence-grounded AI examiner on all evidence items
    recovered for one AVERA case.

    The examiner consumes only standardized EvidenceAnalysis
    outputs stored in the evidence manifest.

    Dataset identity and experiment ground truth are not read here.
    """

    case_dir = Path(case_dir)

    if not case_dir.is_absolute():
        case_dir = (
            PROJECT_ROOT / case_dir
        ).resolve()

    manifest_path = (
        case_dir
        / "evidence_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Evidence manifest not found: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    case_id = manifest["case_id"]

    evidence_items = manifest.get(
        "evidence_items",
        [],
    )

    if not evidence_items:
        raise ValueError(
            "No standardized evidence items were found "
            "in the case manifest."
        )

    feature_rows = []
    result_rows = []

    # -------------------------------------------------
    # BUILD ONE ALLOW-LISTED ROW PER EVIDENCE ITEM
    # -------------------------------------------------

    for item in evidence_items:

        analysis = item.get(
            "analysis",
            {},
        )

        evidence_id = (
            item.get("evidence_id")
            or analysis.get("evidence_id")
        )

        if not evidence_id:
            continue

        integrity = analysis.get(
            "integrity",
            {},
        )

        feature_row = {
            "evidence_id":
                evidence_id,

            "source_file":
                item.get(
                    "original_filename"
                )
                or analysis.get(
                    "source_file"
                ),

            "source_sha256":
                item.get(
                    "sha256_saved"
                )
                or integrity.get(
                    "sha256"
                ),

            "size_bytes":
                item.get(
                    "size_bytes"
                )
                or integrity.get(
                    "size_bytes"
                ),

            "hash_match":
                item.get(
                    "hash_match"
                ),

            "evidence_format":
                analysis.get(
                    "evidence_format"
                )
                or item.get(
                    "evidence_format"
                ),

            "evidence_class":
                analysis.get(
                    "evidence_class"
                )
                or item.get(
                    "evidence_class"
                ),

            "status":
                analysis.get(
                    "status"
                )
                or item.get(
                    "status"
                ),

            "status_reason":
                analysis.get(
                    "status_reason"
                )
                or item.get(
                    "status_reason"
                ),

            "capabilities":
                _safe_cell(
                    analysis.get(
                        "capabilities",
                        [],
                    )
                ),

            "warnings":
                _safe_cell(
                    analysis.get(
                        "warnings",
                        [],
                    )
                ),

            "limitations":
                _safe_cell(
                    analysis.get(
                        "limitations",
                        [],
                    )
                ),
        }

        # Deterministically extracted values become
        # examiner-visible feature fields.
        for key, value in (
            analysis.get(
                "extracted",
                {}
            ).items()
        ):
            feature_row[key] = (
                _safe_cell(value)
            )

        result_row = {
            "evidence_id":
                evidence_id,
        }

        # Deterministic rule/check outputs are kept
        # separately from extracted feature values.
        for key, value in (
            analysis.get(
                "checks",
                {}
            ).items()
        ):
            result_row[key] = (
                _safe_cell(value)
            )

        feature_rows.append(
            feature_row
        )

        result_rows.append(
            result_row
        )

    # -------------------------------------------------
    # ADD DETERMINISTIC CROSS-EVIDENCE FINDINGS
    # -------------------------------------------------
    #
    # Correlation findings are represented as their own
    # citation-safe evidence rows. The AI explains these
    # deterministic results; it does not recompute them.
    # -------------------------------------------------

    for finding in manifest.get(
        "correlations",
        [],
    ):

        if not isinstance(
            finding,
            dict,
        ):
            continue

        finding_id = finding.get(
            "finding_id"
        )

        if not finding_id:
            continue

        values = (
            finding.get(
                "values",
                {},
            )
            or {}
        )

        correlation_feature = {
            "evidence_id":
                str(finding_id),

            "source_file":
                "deterministic_cross_evidence_correlation",

            "source_sha256":
                None,

            "size_bytes":
                None,

            "hash_match":
                None,

            "evidence_format":
                "CROSS_EVIDENCE_CORRELATION",

            "evidence_class":
                "correlation",

            "status":
                "recovered",

            "status_reason":
                (
                    "Deterministic cross-evidence "
                    "correlation finding."
                ),

            "capabilities":
                _safe_cell(
                    [
                        "cross_evidence_correlation",
                    ]
                ),

            "warnings":
                _safe_cell([]),

            "limitations":
                _safe_cell([]),

            "correlation_status":
                finding.get(
                    "status"
                ),

            "correlation_summary":
                finding.get(
                    "summary"
                ),

            "correlated_evidence_ids":
                _safe_cell(
                    finding.get(
                        "evidence_ids",
                        [],
                    )
                ),

            "source_field_citations":
                _safe_cell(
                    finding.get(
                        "citations",
                        [],
                    )
                ),
        }

        for key, value in values.items():
            correlation_feature[
                key
            ] = _safe_cell(
                value
            )

        correlation_result = {
            "evidence_id":
                str(finding_id),

            "check_correlation_available":
                True,

            "correlation_supported":
                (
                    finding.get(
                        "status"
                    )
                    == "SUPPORTED"
                ),

            "correlation_conflicting":
                (
                    finding.get(
                        "status"
                    )
                    == "CONFLICTING"
                ),

            "correlation_insufficient":
                (
                    finding.get(
                        "status"
                    )
                    == "INSUFFICIENT"
                ),
        }

        feature_rows.append(
            correlation_feature
        )

        result_rows.append(
            correlation_result
        )

    # -------------------------------------------------
    # ADD CASE CONTEXT MAPPING
    # -------------------------------------------------
    #
    # The context mapper organizes explicitly recovered
    # evidence. It does not infer missing context.
    # -------------------------------------------------

    context_mapping = manifest.get(
        "context_mapping",
        {},
    )

    if (
        manifest.get("context_mapping_status") == "completed"
        and isinstance(context_mapping, dict)
    ):

        dimensions = context_mapping.get(
            "dimensions",
            {},
        )

        if not isinstance(dimensions, dict):
            dimensions = {}

        def _context_dimension(name):
            value = dimensions.get(
                name,
                {},
            )

            return (
                value
                if isinstance(value, dict)
                else {}
            )

        drone_context = _context_dimension(
            "Drone Information"
        )

        owner_context = _context_dimension(
            "Drone Owner Information"
        )

        service_context = _context_dimension(
            "Services"
        )

        activity_context = _context_dimension(
            "Activity"
        )

        environment_context = _context_dimension(
            "Environment"
        )

        coverage = context_mapping.get(
            "coverage_summary",
            {},
        )

        if not isinstance(coverage, dict):
            coverage = {}

        context_feature = {
            "evidence_id":
                "CTX_CASE",

            "source_file":
                "case_context_mapping",

            "source_sha256":
                None,

            "size_bytes":
                None,

            "hash_match":
                None,

            "evidence_format":
                "FORENSIC_CONTEXT_MAPPING",

            "evidence_class":
                "context",

            "status":
                "recovered",

            "status_reason":
                (
                    "Evidence-only forensic context "
                    "mapping for the examined case."
                ),

            "capabilities":
                _safe_cell(
                    [
                        "context_mapping",
                    ]
                ),

            "warnings":
                _safe_cell([]),

            "limitations":
                _safe_cell(
                    [
                        (
                            "Missing context is not inferred. "
                            "INSUFFICIENT means the examined "
                            "evidence did not explicitly support "
                            "that context dimension."
                        )
                    ]
                ),

            "context_method_version":
                context_mapping.get(
                    "method_version"
                ),

            "formal_ontology_reasoning":
                context_mapping.get(
                    "formal_ontology_reasoning"
                ),

            "inference_policy":
                context_mapping.get(
                    "inference_policy"
                ),

            "drone_information_status":
                drone_context.get(
                    "status"
                ),

            "drone_information_facts":
                _safe_cell(
                    drone_context.get(
                        "facts",
                        [],
                    )
                ),

            "owner_information_status":
                owner_context.get(
                    "status"
                ),

            "owner_information_facts":
                _safe_cell(
                    owner_context.get(
                        "facts",
                        [],
                    )
                ),

            "services_status":
                service_context.get(
                    "status"
                ),

            "services_facts":
                _safe_cell(
                    service_context.get(
                        "facts",
                        [],
                    )
                ),

            "activity_status":
                activity_context.get(
                    "status"
                ),

            "activity_facts":
                _safe_cell(
                    activity_context.get(
                        "facts",
                        [],
                    )
                ),

            "environment_status":
                environment_context.get(
                    "status"
                ),

            "environment_facts":
                _safe_cell(
                    environment_context.get(
                        "facts",
                        [],
                    )
                ),

            "environment_correlation_findings":
                _safe_cell(
                    environment_context.get(
                        "correlation_findings",
                        [],
                    )
                ),

            "context_available_count":
                coverage.get(
                    "AVAILABLE",
                    0,
                ),

            "context_partial_count":
                coverage.get(
                    "PARTIAL",
                    0,
                ),

            "context_insufficient_count":
                coverage.get(
                    "INSUFFICIENT",
                    0,
                ),
        }

        context_result = {
            "evidence_id":
                "CTX_CASE",

            "check_context_mapping_available":
                True,

            "context_drone_information_available":
                (
                    drone_context.get("status")
                    == "AVAILABLE"
                ),

            "context_owner_information_available":
                (
                    owner_context.get("status")
                    == "AVAILABLE"
                ),

            "context_services_available":
                (
                    service_context.get("status")
                    == "AVAILABLE"
                ),

            "context_activity_available":
                (
                    activity_context.get("status")
                    == "AVAILABLE"
                ),

            "context_environment_available":
                (
                    environment_context.get("status")
                    == "AVAILABLE"
                ),
        }

        feature_rows.append(
            context_feature
        )

        result_rows.append(
            context_result
        )


    # -------------------------------------------------
    # ADD OWNERSHIP EVIDENCE ASSESSMENT
    # -------------------------------------------------
    #
    # Ownership is reported only from explicit owner,
    # account, registration, or device-linkage evidence.
    # -------------------------------------------------

    ownership = manifest.get(
        "ownership_evidence",
        {},
    )

    if (
        manifest.get("ownership_evidence_status") == "completed"
        and isinstance(ownership, dict)
    ):

        ownership_status = ownership.get(
            "status"
        )

        ownership_feature = {
            "evidence_id":
                "OWNERSHIP_CASE",

            "source_file":
                "case_ownership_assessment",

            "source_sha256":
                None,

            "size_bytes":
                None,

            "hash_match":
                None,

            "evidence_format":
                "OWNERSHIP_EVIDENCE",

            "evidence_class":
                "ownership",

            "status":
                "recovered",

            "status_reason":
                (
                    "Deterministic ownership-evidence "
                    "assessment for the examined case."
                ),

            "capabilities":
                _safe_cell(
                    [
                        "ownership_evidence",
                    ]
                ),

            "warnings":
                _safe_cell([]),

            "limitations":
                _safe_cell(
                    [
                        ownership.get(
                            "inference_policy",
                            (
                                "Ownership is not inferred "
                                "from unrelated evidence."
                            ),
                        )
                    ]
                ),

            "ownership_method_version":
                ownership.get(
                    "method_version"
                ),

            "ownership_status":
                ownership_status,

            "owner_identity_established":
                ownership.get(
                    "owner_identity_established"
                ),

            "owner_fact_count":
                ownership.get(
                    "owner_fact_count",
                    0,
                ),

            "linkage_fact_count":
                ownership.get(
                    "linkage_fact_count",
                    0,
                ),

            "owner_facts":
                _safe_cell(
                    ownership.get(
                        "owner_facts",
                        [],
                    )
                ),

            "linkage_facts":
                _safe_cell(
                    ownership.get(
                        "linkage_facts",
                        [],
                    )
                ),

            "ownership_summary":
                ownership.get(
                    "summary"
                ),

            "ownership_inference_policy":
                ownership.get(
                    "inference_policy"
                ),
        }

        ownership_result = {
            "evidence_id":
                "OWNERSHIP_CASE",

            "check_ownership_assessment_available":
                True,

            "ownership_available":
                (
                    ownership_status
                    == "AVAILABLE"
                ),

            "ownership_linkage_only":
                (
                    ownership_status
                    == "LINKAGE_EVIDENCE_ONLY"
                ),

            "ownership_insufficient":
                (
                    ownership_status
                    == "INSUFFICIENT"
                ),

            "owner_identity_established":
                bool(
                    ownership.get(
                        "owner_identity_established",
                        False,
                    )
                ),
        }

        feature_rows.append(
            ownership_feature
        )

        result_rows.append(
            ownership_result
        )


    if not feature_rows:
        raise ValueError(
            "No usable evidence rows could be built "
            "for the examiner."
        )

    features = pd.DataFrame(
        feature_rows
    )

    results = pd.DataFrame(
        result_rows
    )

    # -------------------------------------------------
    # SAVE EXACT EXAMINER INPUT FOR AUDITABILITY
    # -------------------------------------------------

    analysis_dir = (
        case_dir
        / "analysis"
    )

    analysis_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_path = (
        analysis_dir
        / "examiner_features.csv"
    )

    results_path = (
        analysis_dir
        / "examiner_results.csv"
    )

    features.to_csv(
        features_path,
        index=False,
    )

    results.to_csv(
        results_path,
        index=False,
    )

    # -------------------------------------------------
    # RUN EXISTING TESTED AGENT
    # -------------------------------------------------

    ai_status = "disabled"
    ai_error = None
    report = "AI examination was not requested."
    verification = {
        "all_valid": None,
        "status": "NOT_APPLICABLE",
        "citation_count": 0,
        "existence_valid_count": 0,
        "value_checked_count": 0,
        "value_match_count": 0,
    }

    if enable_ai:
        try:
            report = run_agent(case_id, features, results)
            verification = verify_citations(
                report, features, results
            )
            ai_status = (
                "verified"
                if verification.get("all_valid") is True
                else "review"
            )
        except Exception as exc:
            ai_status = "unavailable"
            ai_error = type(exc).__name__
            report = (
                "AI examination was unavailable. "
                "Only deterministic findings are available."
            )
            verification = {
                "all_valid": None,
                "status": "NOT_APPLICABLE",
                "citation_count": 0,
                "existence_valid_count": 0,
                "value_checked_count": 0,
                "value_match_count": 0,
            }

    # -------------------------------------------------
    # SAVE OUTPUTS
    # -------------------------------------------------

    report_path = (
        analysis_dir
        / "agent_report.txt"
    )

    verification_path = (
        analysis_dir
        / "citation_verification.json"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    verification_path.write_text(
        json.dumps(
            verification,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return {
        "ai_status": ai_status,
        "ai_error": ai_error,
        "case_id":
            case_id,

        "report":
            report,

        "verification":
            verification,

        "evidence_ids":
            features[
                "evidence_id"
            ].astype(str).tolist(),

        "features_path":
            str(
                features_path.relative_to(
                    PROJECT_ROOT
                )
            ),

        "results_path":
            str(
                results_path.relative_to(
                    PROJECT_ROOT
                )
            ),

        "report_path":
            str(
                report_path.relative_to(
                    PROJECT_ROOT
                )
            ),

        "verification_path":
            str(
                verification_path.relative_to(
                    PROJECT_ROOT
                )
            ),
    }
