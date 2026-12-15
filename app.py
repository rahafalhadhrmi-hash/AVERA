from pathlib import Path
import shutil
import hashlib
import json
import re
import sys
import base64
import fitz
from datetime import datetime, timezone
import streamlit as st
from core.evidence_processor import process_evidence
from agents.case_triage import plan_case, save_case_plan
from analyzers.correlation_engine import correlate_evidence
from analyzers.context_mapping import build_context_map
from analyzers.ownership_evidence import build_ownership_assessment
from core.zip_child_processor import promote_zip_children
from core.evidence_router import identify_evidence
import pandas as pd
import altair as alt

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analyzers.dji_pipeline import extract_dji_go4
from core.deterministic_pipeline import analyze_normalized_telemetry
from core.examiner_pipeline import run_examiner_for_case
from reporting.report_pipeline import generate_case_report
from agents.investigator_assistant import answer_investigator_question

def make_case_id(case_name, filename):
    base = case_name.strip() if case_name.strip() else Path(filename).stem
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", base)
    return base.strip("_") or "AVERA_Case"


st.set_page_config(
    page_title="AVERA",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""<style>
.block-container {max-width: 1500px; padding-top: 2rem; padding-bottom: 3rem;}
#MainMenu {visibility: visible;}
footer {visibility: hidden;}
.hero {padding: 1rem 0 1.4rem; border-bottom: 1px solid color-mix(in srgb, currentColor 18%, transparent); margin-bottom: 1rem;}
.brand,.section-label {color: var(--st-primary-color, #377dcc); font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: .78rem;}
.hero-title {font-size: 2rem; font-weight: 750; line-height: 1.2;}
.hero-subtitle,.supported-pill {font-size: .9rem; opacity: .78; margin-top: .4rem;}
.section-title {font-size: 1.35rem; font-weight: 700; margin-bottom: .7rem;}
.result-card {padding: 1rem; border: 1px solid color-mix(in srgb, currentColor 18%, transparent); border-radius: 12px;}
.card-title,.card-value {font-weight: 650;}
.card-row {display:flex; justify-content:space-between; gap:1rem; margin:.5rem 0;}
[data-testid="stMetric"] {padding: .8rem; border: 1px solid color-mix(in srgb, currentColor 15%, transparent); border-radius: 10px;}
[data-testid="stFileUploader"] {padding:.8rem; border-radius:12px; border:1px dashed #6489b5;}
[data-testid="stTabs"] button {font-weight:600;}
</style>""", unsafe_allow_html=True)
# ---------------------------------------------------------
# HERO
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="brand">AVERA</div>
        <div class="hero-title">Drone Forensic Examination</div>
        <div class="hero-subtitle">
            Evidence-grounded analysis of drone flight records using deterministic
            forensic checks, AI-assisted interpretation and automatic citation verification.
        </div>
        <div class="supported-pill">
            Research prototype · Multi-format UAV digital forensics
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

from core.case_management import (
    list_saved_cases,
    load_saved_case,
)

with st.sidebar:
    st.subheader("Case Management")

    active = st.session_state.get("current_case")

    if active:
        st.caption(
            "Active case: " + str(active.get("case_id"))
        )

    saved_cases = list_saved_cases(PROJECT_ROOT)

    if saved_cases:
        selected_case = st.selectbox(
            "Existing cases",
            saved_cases,
            key="avera_saved_case_selector"
        )

        if st.button(
            "Open Existing Case",
            key="avera_open_saved_case"
        ):
            try:
                restored = load_saved_case(
                    PROJECT_ROOT, selected_case
                )

                st.session_state.clear()
                st.session_state.update(restored)
                st.rerun()

            except Exception as exc:
                st.error(f"Cannot open case: {exc}")

    else:
        st.caption("No saved cases available.")
overview, evidence, triage, examination, correlation, flight, investigator, reports = st.tabs([
    "Case Overview", "Evidence Manager", "AI Triage", "Examination", "Correlation", "Flight Intelligence", "Investigator AI", "Reports"
])
with st.sidebar:
    st.caption("AVERA • UAV forensic intelligence")
    st.caption("Appearance: open the top-right menu → Settings → Theme (Light / Dark).")
with evidence:
    # ---------------------------------------------------------
    # CASE DETAILS
    # ---------------------------------------------------------

    st.markdown(
        """
        <div class="section-label">Step 01</div>
        <div class="section-title">Case Setup</div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:
            case_name = st.text_input(
                "Case name",
                placeholder="e.g. DF063 Examination",
            )

        with col2:
            examiner_name = st.text_input(
                "Examiner",
                placeholder="Enter examiner name",
            )


    # ---------------------------------------------------------
    # OPTIONAL DRONE AND OWNERSHIP INFORMATION
    # ---------------------------------------------------------

    with st.expander("Drone & Ownership Information (Optional)"):

        drone_col1, drone_col2 = st.columns(2)

        with drone_col1:
            drone_manufacturer = st.text_input(
                "Manufacturer",
                placeholder="Unknown / e.g. DJI",
            )

        with drone_col2:
            drone_model = st.text_input(
                "Drone model",
                placeholder="Unknown / e.g. Mavic Pro",
            )

        drone_serial = st.text_input(
            "Serial number",
            placeholder="Unknown / Not provided",
        )

        ownership_status = st.radio(
            "Ownership information",
            [
                "Unknown / Not provided",
                "Claimed owner information available",
                "No ownership claim identified",
            ],
        )

        claimed_owner = ""
        ownership_source = ""
        ownership_notes = ""

        if ownership_status == "Claimed owner information available":
            claimed_owner = st.text_input("Claimed owner")

            ownership_source = st.selectbox(
                "Source of ownership information",
                [
                    "Examiner-provided information",
                    "Device or account information",
                    "Documentation",
                    "Other",
                ],
            )

            ownership_notes = st.text_area(
                "Supporting notes (optional)",
            )

    # ---------------------------------------------------------
    # UPLOAD
    # ---------------------------------------------------------

    st.markdown(
        """
        <br>
        <div class="section-label">Step 02</div>
        <div class="section-title">Evidence Intake</div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload drone evidence",
        type=[
            "txt",
            "dat",
            "csv",
            "jpg",
            "jpeg",
            "db",
            "sqlite",
            "sqlite3",
            "zip",
            "001",
        ],
        accept_multiple_files=True,
        help=(
            "Upload one or more supported evidence files. "
            "AVERA identifies and routes each file independently."
        ),
    )

    # Temporary compatibility bridge for the existing UI.
    uploaded_file = uploaded_files[0] if uploaded_files else None

    if uploaded_files:
        st.success(
            f"{len(uploaded_files)} evidence file"
            f"{'s' if len(uploaded_files) != 1 else ''} received"
        )

        for index, item in enumerate(uploaded_files, 1):
            file_bytes = item.getvalue()
            item_sha256 = hashlib.sha256(file_bytes).hexdigest()

            route = identify_evidence(
                item.name,
                evidence_id=f"E{index:03}",
            )

            st.markdown(
                f"**E{index:03} · {item.name}**  \n"
                f"{len(file_bytes) / 1024:.1f} KB · "
                f"`{route.evidence_format}` · "
                f"{route.status}"
            )

            with st.expander(
                f"Integrity details · E{index:03}"
            ):
                st.caption("SHA-256")
                st.code(item_sha256, language=None)


    # START EXAMINATION
    # ---------------------------------------------------------

    st.markdown(
        """
        <br>
        <div class="section-label">Step 03</div>
        <div class="section-title">Run Examination</div>
        """,
        unsafe_allow_html=True,
    )

    enable_ai_triage = st.checkbox(
        "Enable AI-assisted examination",
        value=False,
        help=(
            "Claude assists with metadata triage and evidence explanations. "
            "All evidence is examined regardless of priority. "
            "Forensic routing and detection remain deterministic."
        ),
    )

    start_examination = st.button(
        "Start Examination",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    # ---------------------------------------------------------
    # REAL EVIDENCE INTAKE
    # ---------------------------------------------------------

    if start_examination and uploaded_files:
        processing = st.empty()
        processing.info("Processing: preserving evidence and verifying SHA-256…")

        case_seed = (
            uploaded_files[0].name
            if len(uploaded_files) == 1
            else "multi_evidence"
        )

        case_id = make_case_id(
            case_name,
            case_seed,
        )

        case_dir = PROJECT_ROOT / "cases" / case_id

        # Save examiner-provided case and ownership information.
        from core.case_management import save_case_profile

        case_profile = {
            "case_id": case_id,
            "case_name": case_name,
            "examiner": examiner_name,
            "manufacturer": drone_manufacturer,
            "model": drone_model,
            "serial_number": drone_serial,
            "claimed_owner": claimed_owner,
            "ownership_source": ownership_source,
            "ownership_notes": ownership_notes,
            "ownership_status": ownership_status,
        }

        save_case_profile(case_dir, case_profile)

        evidence_dir = case_dir / "evidence"
        evidence_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        evidence_items = []
        primary_txt = None
        intake_records = []

        for index, item in enumerate(uploaded_files, 1):

            evidence_id = f"E{index:03}"
            file_bytes = item.getvalue()

            uploaded_sha256 = hashlib.sha256(
                file_bytes
            ).hexdigest()

            item_dir = evidence_dir / evidence_id
            item_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            evidence_path = item_dir / item.name
            evidence_path.write_bytes(file_bytes)

            saved_sha256 = hashlib.sha256(
                evidence_path.read_bytes()
            ).hexdigest()

            if uploaded_sha256 != saved_sha256:
                st.error(f"Evidence integrity failure: {evidence_id}")
                st.stop()

            intake_records.append({
                "index": index,
                "item": item,
                "evidence_id": evidence_id,
                "evidence_path": evidence_path,
                "uploaded_sha256": uploaded_sha256,
                "saved_sha256": saved_sha256,
            })

        examination_records = list(intake_records)

        if enable_ai_triage:
            try:
                processing.info('AI triage: preparing examination order…')
                triage_record, local_paths = plan_case(
                    [r["evidence_path"] for r in intake_records],
                    mode="claude",
                )

                artifact_map = {
                    f"A{i:04d}": record
                    for i, record in enumerate(intake_records, 1)
                }

                for artifact_id, record in artifact_map.items():
                    if Path(local_paths[artifact_id]).resolve() != record["evidence_path"].resolve():
                        raise RuntimeError("Artifact mapping mismatch")

                triage_record["evidence_id_mapping"] = {
                    artifact_id: record["evidence_id"]
                    for artifact_id, record in artifact_map.items()
                }

                proposed_records = [
                    artifact_map[artifact_id]
                    for artifact_id in
                    triage_record["plan"]["examination_order"]
                ]

                if sorted(r["evidence_id"] for r in proposed_records) != sorted(
                    r["evidence_id"] for r in intake_records
                ):
                    raise RuntimeError("Incomplete examination plan")

                audit_path = save_case_plan(triage_record, case_dir)
                examination_records = proposed_records

                st.info(
                    "Case triage: "
                    + triage_record["effective_mode"]
                    + " | "
                    + triage_record["validation"]
                )

                with st.expander("Case triage audit"):
                    st.caption(str(audit_path.relative_to(case_dir)))
                    st.json(triage_record)

            except Exception as exc:
                examination_records = list(intake_records)
                st.warning(
                    "AI triage unavailable. "
                    "Continuing with original examination order. "
                    + type(exc).__name__
                )

        for intake in examination_records:
            index = intake["index"]
            item = intake["item"]
            evidence_id = intake["evidence_id"]
            evidence_path = intake["evidence_path"]
            uploaded_sha256 = intake["uploaded_sha256"]
            saved_sha256 = intake["saved_sha256"]
            file_bytes = item.getvalue()

            analysis_dir = (
                case_dir
                / "analysis"
                / evidence_id
            )

            processing.info(f"Examining {evidence_id} · {item.name} — please wait…")
            analysis = process_evidence(
                evidence_path=evidence_path,
                case_dir=analysis_dir,
                evidence_id=evidence_id,
            )

            evidence_record = {
                "evidence_id": evidence_id,
                "original_filename": item.name,
                "saved_path": str(
                    evidence_path.relative_to(
                        PROJECT_ROOT
                    )
                ),
                "size_bytes": len(file_bytes),
                "sha256_uploaded": uploaded_sha256,
                "sha256_saved": saved_sha256,
                "hash_match": (
                    uploaded_sha256
                    == saved_sha256
                ),
                "evidence_format":
                    analysis.evidence_format,
                "evidence_class":
                    analysis.evidence_class,
                "status":
                    analysis.status,
                "status_reason":
                    analysis.status_reason,
                "capabilities":
                    analysis.capabilities,
                "analysis":
                    analysis.to_dict(),
            }

            evidence_items.append(
                evidence_record
            )

            # Temporary bridge:
            # existing downstream UI still expects
            # one DJI TXT evidence file.
            if (
                (
                    primary_txt is None
                    or evidence_id < primary_txt["record"]["evidence_id"]
                )
                and analysis.status == "recovered"
                and analysis.evidence_format
                == "DJI_TXT"
            ):
                primary_txt = {
                    "uploaded_file": item,
                    "file_bytes": file_bytes,
                    "evidence_path":
                        evidence_path,
                    "uploaded_sha256":
                        uploaded_sha256,
                    "saved_sha256":
                        saved_sha256,
                    "record":
                        evidence_record,
                }

        # -------------------------------------------------
        # ZIP CHILD-EVIDENCE PROMOTION
        #
        # A ZIP remains evidence itself. Supported child
        # artifacts are selectively extracted and routed
        # through the same universal process_evidence()
        # pipeline using hierarchical evidence IDs.
        # -------------------------------------------------

        evidence_items.sort(
            key=lambda record: record["evidence_id"]
        )

        top_level_items = list(
            evidence_items
        )

        for parent_record in top_level_items:

            if (
                parent_record.get(
                    "evidence_format"
                )
                != "ZIP_ACQUISITION"
            ):
                continue

            if (
                parent_record.get(
                    "status"
                )
                != "recovered"
            ):
                continue

            parent_saved = Path(
                parent_record[
                    "saved_path"
                ]
            )

            if not parent_saved.is_absolute():
                parent_saved = (
                    PROJECT_ROOT
                    / parent_saved
                ).resolve()

            try:

                promotion = (
                    promote_zip_children(
                        zip_path=
                            parent_saved,

                        case_dir=
                            case_dir,

                        project_root=
                            PROJECT_ROOT,

                        parent_evidence_id=
                            parent_record[
                                "evidence_id"
                            ],
                    )
                )

                promoted_records = (
                    promotion[
                        "promoted"
                    ]
                )

                evidence_items.extend(
                    promoted_records
                )

                parent_record[
                    "promoted_child_count"
                ] = promotion[
                    "promoted_count"
                ]

                parent_record[
                    "promoted_child_ids"
                ] = [
                    record[
                        "evidence_id"
                    ]
                    for record
                    in promoted_records
                ]

                parent_record[
                    "child_extracted_bytes"
                ] = promotion[
                    "bytes_extracted"
                ]

                # If the ZIP contained a recovered DJI
                # flight record, allow the existing legacy
                # bridge to use it while the rest of the
                # application continues migrating to the
                # universal evidence model.
                if primary_txt is None:

                    for child_record in (
                        promoted_records
                    ):

                        child_analysis = (
                            child_record[
                                "analysis"
                            ]
                        )

                        if (
                            child_record.get(
                                "status"
                            )
                            == "recovered"
                            and child_record.get(
                                "evidence_format"
                            )
                            == "DJI_TXT"
                        ):

                            child_path = Path(
                                child_record[
                                    "saved_path"
                                ]
                            )

                            if (
                                not child_path
                                .is_absolute()
                            ):
                                child_path = (
                                    PROJECT_ROOT
                                    / child_path
                                ).resolve()

                            primary_txt = {
                                "uploaded_file":
                                    None,

                                "file_bytes":
                                    child_path
                                    .read_bytes(),

                                "evidence_path":
                                    child_path,

                                "uploaded_sha256":
                                    child_record[
                                        "sha256_uploaded"
                                    ],

                                "saved_sha256":
                                    child_record[
                                        "sha256_saved"
                                    ],

                                "record":
                                    child_record,
                            }

                            break

            except Exception as exc:

                parent_record.setdefault(
                    "warnings",
                    [],
                ).append(
                    "ZIP child promotion "
                    f"failed: {exc}"
                )


        # FORENSIC IMAGE CHILD-EVIDENCE PROMOTION
        from core.image_child_processor import promote_image_children

        existing_ids = {
            item["evidence_id"] for item in evidence_items
        }

        for parent in list(evidence_items):
            if parent.get("evidence_format") not in {
                "RAW_001", "EWF_E01"
            }:
                continue

            if parent.get("status") != "recovered":
                continue

            try:
                promoted = promote_image_children(
                    parent, case_dir, PROJECT_ROOT
                )

                new_children = [
                    item for item in promoted
                    if item["evidence_id"] not in existing_ids
                ]

                evidence_items.extend(new_children)
                existing_ids.update(
                    item["evidence_id"] for item in new_children
                )

                parent["promoted_child_count"] = len(new_children)
                parent["promoted_child_ids"] = [
                    item["evidence_id"] for item in new_children
                ]

            except Exception as exc:
                parent.setdefault("warnings", []).append(
                    f"Forensic image child promotion failed: {exc}"
                )

        manifest = {
            "case_id": case_id,
            "case_name": case_name,
            "examiner": examiner_name,
            "created_at_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),
            "evidence_items":
                evidence_items,
            "evidence_count":
                len(evidence_items),
        }

        # -------------------------------------------------
        # LEGACY PRIMARY-EVIDENCE FIELDS
        #
        # These keep the already-working TXT report
        # pipeline functional while we migrate the rest
        # of the app to evidence_items.
        # -------------------------------------------------

        if primary_txt is not None:

            uploaded_file = (
                primary_txt["uploaded_file"]
            )
            file_bytes = (
                primary_txt["file_bytes"]
            )
            evidence_path = (
                primary_txt["evidence_path"]
            )
            evidence_sha256 = (
                primary_txt["uploaded_sha256"]
            )
            saved_sha256 = (
                primary_txt["saved_sha256"]
            )

            primary_record = (
                primary_txt["record"]
            )

            manifest.update({
                "original_filename":
                    primary_record[
                        "original_filename"
                    ],
                "saved_path":
                    primary_record[
                        "saved_path"
                    ],
                "size_bytes":
                    primary_record[
                        "size_bytes"
                    ],
                "sha256_uploaded":
                    evidence_sha256,
                "sha256_saved":
                    saved_sha256,
                "hash_match":
                    evidence_sha256
                    == saved_sha256,
                "evidence_format":
                    primary_record[
                        "evidence_format"
                    ],
            })

        else:

            # No connected parser has produced
            # a legacy-compatible TXT result yet.
            first = evidence_items[0]

            manifest.update({
                "original_filename":
                    first[
                        "original_filename"
                    ],
                "saved_path":
                    first[
                        "saved_path"
                    ],
                "size_bytes":
                    first[
                        "size_bytes"
                    ],
                "sha256_uploaded":
                    first[
                        "sha256_uploaded"
                    ],
                "sha256_saved":
                    first[
                        "sha256_saved"
                    ],
                "hash_match":
                    first[
                        "hash_match"
                    ],
                "evidence_format":
                    first[
                        "evidence_format"
                    ],
            })

        manifest_path = (
            case_dir
            / "evidence_manifest.json"
        )

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
            ),
            encoding="utf-8",
        )

        st.session_state[
            "current_case"
        ] = manifest

        st.session_state[
            "evidence_analyses"
        ] = [
            item["analysis"]
            for item in evidence_items
        ]

        # -------------------------------------------------
        # UNIVERSAL EXAMINATION
        #
        # Parsing has already happened through
        # process_evidence(). From this point onward the
        # examiner consumes standardized EvidenceAnalysis
        # outputs, regardless of evidence origin.
        # -------------------------------------------------

        # Clear results from a previous examination.
        for key in [
            "telemetry_summary",
            "telemetry_error",
            "deterministic_results",
            "deterministic_error",
            "examiner_result",
            "examiner_error",
            "report_result",
            "report_error",
        ]:
            st.session_state.pop(key, None)

        recovered_items = [
            item
            for item in evidence_items
            if item.get("status")
            in {"recovered", "partial"}
        ]

        if not recovered_items:

            st.warning(
                "Evidence was preserved and routed, "
                "but no uploaded evidence could currently "
                "be examined."
            )

            st.session_state[
                "current_case"
            ] = manifest

            st.stop()

        # -------------------------------------------------
        # TEMPORARY TXT REPORT COMPATIBILITY BRIDGE
        #
        # The AI examiner below is universal.
        # The existing PDF generator still expects the
        # original root-level DJI artifacts, so preserve
        # those only when a recovered DJI TXT exists.
        # This bridge disappears when report_pipeline.py
        # becomes fully capability-based.
        # -------------------------------------------------

        if primary_txt is not None:

            primary_record = (
                primary_txt["record"]
            )

            primary_analysis = (
                primary_record["analysis"]
            )

            extracted = dict(
                primary_analysis.get(
                    "extracted",
                    {},
                )
            )

            checks = dict(
                primary_analysis.get(
                    "checks",
                    {},
                )
            )

            artifacts = dict(
                primary_analysis.get(
                    "artifacts",
                    {},
                )
            )

            legacy_derived = (
                case_dir / "derived"
            )

            legacy_derived.mkdir(
                parents=True,
                exist_ok=True,
            )

            normalized_source = artifacts.get(
                "normalized_telemetry_csv"
            )

            normalized_legacy = (
                legacy_derived
                / "telemetry_normalized.csv"
            )

            if normalized_source:

                normalized_source = Path(
                    normalized_source
                )

                if not normalized_source.is_absolute():
                    normalized_source = (
                        PROJECT_ROOT
                        / normalized_source
                    )

                if (
                    normalized_source.exists()
                    and normalized_source.resolve()
                    != normalized_legacy.resolve()
                ):
                    shutil.copy2(
                        normalized_source,
                        normalized_legacy,
                    )

            raw_source = artifacts.get(
                "raw_telemetry_csv"
            )

            raw_legacy = (
                legacy_derived
                / "telemetry_djiparsetxt.csv"
            )

            if raw_source:

                raw_source = Path(raw_source)

                if not raw_source.is_absolute():
                    raw_source = (
                        PROJECT_ROOT
                        / raw_source
                    )

                if (
                    raw_source.exists()
                    and raw_source.resolve()
                    != raw_legacy.resolve()
                ):
                    shutil.copy2(
                        raw_source,
                        raw_legacy,
                    )

            deterministic_results = {
                **extracted,
                **checks,
            }

            deterministic_json = (
                legacy_derived
                / "deterministic_results.json"
            )

            deterministic_json.write_text(
                json.dumps(
                    deterministic_results,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

            telemetry_summary = {
                "evidence_id":
                    primary_record[
                        "evidence_id"
                    ],

                "source_file":
                    primary_record[
                        "original_filename"
                    ],

                "normalized_csv":
                    str(
                        normalized_legacy.relative_to(
                            PROJECT_ROOT
                        )
                    )
                    if normalized_legacy.exists()
                    else None,

                "raw_csv":
                    str(
                        raw_legacy.relative_to(
                            PROJECT_ROOT
                        )
                    )
                    if raw_legacy.exists()
                    else None,

                "duration_s":
                    extracted.get(
                        "duration_s"
                    ),
            }

            st.session_state[
                "telemetry_summary"
            ] = telemetry_summary

            st.session_state[
                "deterministic_results"
            ] = deterministic_results

            manifest[
                "telemetry"
            ] = telemetry_summary

            manifest[
                "deterministic"
            ] = deterministic_results

        # -------------------------------------------------
        # DETERMINISTIC CROSS-EVIDENCE CORRELATION
        # -------------------------------------------------

        correlation_inputs = []

        for evidence_item in manifest.get(
            "evidence_items",
            [],
        ):

            analysis = evidence_item.get(
                "analysis",
                {},
            )

            if not isinstance(
                analysis,
                dict,
            ):
                continue

            if analysis.get(
                "status"
            ) not in {
                "recovered",
                "partial",
            }:
                continue

            correlation_inputs.append(
                analysis
            )

        try:

            processing.info('Correlating evidence…')
            correlation_findings = (
                correlate_evidence(
                    correlation_inputs
                )
            )

            manifest[
                "correlations"
            ] = [
                finding.to_dict()
                for finding
                in correlation_findings
            ]

            manifest[
                "correlation_status"
            ] = "completed"

            manifest.pop(
                "correlation_error",
                None,
            )

        except Exception as exc:

            manifest[
                "correlations"
            ] = []

            manifest[
                "correlation_status"
            ] = "failed"

            manifest[
                "correlation_error"
            ] = str(exc)

        # -------------------------------------------------
        # FORENSIC CONTEXT MAPPING
        # -------------------------------------------------

        try:

            manifest["context_mapping"] = build_context_map(
                manifest.get(
                    "evidence_items",
                    [],
                ),
                manifest.get(
                    "correlations",
                    [],
                ),
            )

            manifest[
                "context_mapping_status"
            ] = "completed"

            manifest.pop(
                "context_mapping_error",
                None,
            )

        except Exception as exc:

            manifest[
                "context_mapping"
            ] = {}

            manifest[
                "context_mapping_status"
            ] = "failed"

            manifest[
                "context_mapping_error"
            ] = str(exc)

        # -------------------------------------------------
        # OWNERSHIP EVIDENCE ASSESSMENT
        # -------------------------------------------------

        if manifest.get(
            "context_mapping_status"
        ) == "completed":

            try:

                manifest[
                    "ownership_evidence"
                ] = build_ownership_assessment(
                    manifest.get(
                        "context_mapping",
                        {},
                    )
                )

                manifest[
                    "ownership_evidence_status"
                ] = "completed"

                manifest.pop(
                    "ownership_evidence_error",
                    None,
                )

            except Exception as exc:

                manifest[
                    "ownership_evidence"
                ] = {}

                manifest[
                    "ownership_evidence_status"
                ] = "failed"

                manifest[
                    "ownership_evidence_error"
                ] = str(exc)

        else:

            manifest[
                "ownership_evidence"
            ] = {}

            manifest[
                "ownership_evidence_status"
            ] = "failed"

            manifest[
                "ownership_evidence_error"
            ] = (
                "Ownership assessment was not performed "
                "because context mapping did not complete."
            )

        # -------------------------------------------------
        # OWNERSHIP CLAIM COMPARISON
        # -------------------------------------------------
        try:
            from analyzers.ownership_claim_comparison import (
                compare_ownership_claim,
            )

            profile_path = case_dir / "case_profile.json"

            if profile_path.exists():
                case_profile = json.loads(
                    profile_path.read_text(encoding="utf-8")
                )
            else:
                case_profile = {}

            manifest["ownership_claim_comparison"] = (
                compare_ownership_claim(
                    case_profile,
                    manifest.get("ownership_evidence", {}),
                )
            )

            manifest["ownership_claim_comparison_status"] = (
                "completed"
            )

        except Exception as exc:
            manifest["ownership_claim_comparison"] = {}
            manifest["ownership_claim_comparison_status"] = "failed"
            manifest["ownership_claim_comparison_error"] = str(exc)

        # Save the standardized case BEFORE the examiner
        # reads it.
        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        # -------------------------------------------------
        # UNIVERSAL AI EXAMINER
        # -------------------------------------------------

        try:
            processing.info('Preparing examiner results and AI interpretation (if enabled)…')
            examiner_result = run_examiner_for_case(
                case_dir,
                enable_ai=enable_ai_triage,
            )

            ai_status = examiner_result["ai_status"]

            if ai_status in {"verified", "review"}:
                st.session_state["examiner_result"] = examiner_result
            else:
                st.session_state.pop("examiner_result", None)

            manifest["ai_examiner"] = {
                "status": ai_status,
                "error_type": examiner_result.get("ai_error"),
                "evidence_ids": examiner_result.get("evidence_ids", []),
                "features_path": examiner_result.get("features_path"),
                "results_path": examiner_result.get("results_path"),
                "report_path": examiner_result.get("report_path"),
                "verification_path": examiner_result.get("verification_path"),
                "citation_all_valid": examiner_result[
                    "verification"
                ].get("all_valid"),
            }

            if ai_status == "disabled":
                st.info(
                    "Deterministic examination completed. "
                    "AI examination was not requested."
                )
            elif ai_status == "unavailable":
                st.warning(
                    "AI examination unavailable. "
                    "Generating a deterministic report."
                )
            elif ai_status == "review":
                st.warning(
                    "AI findings require review. "
                    "Unverified findings are excluded from the PDF."
                )

            manifest_path.write_text(
                json.dumps(manifest, indent=2, default=str),
                encoding="utf-8",
            )

            try:
                processing.info('Generating forensic PDF…')
                report_result = generate_case_report(case_dir)
                st.session_state["report_result"] = report_result
                manifest["report"] = report_result
            except Exception as exc:
                st.session_state["report_error"] = str(exc)

        except Exception as exc:
            st.session_state["examiner_error"] = str(exc)

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        st.session_state[
            "current_case"
        ] = manifest



    if start_examination and uploaded_files:
        processing.empty()

with overview:
    with st.container(border=True):

        st.markdown("#### Examination Progress")

        if "current_case" not in st.session_state:

            st.caption(
                "Waiting for evidence. Upload supported evidence to begin."
            )

        else:

            current = st.session_state["current_case"]

            evidence_items_progress = current.get(
                "evidence_items",
                [],
            )

            recovered_progress = [
                item
                for item in evidence_items_progress
                if (
                    item.get("analysis", {}).get("status")
                    in {"recovered", "partial"}
                )
            ]

            failed_progress = [
                item
                for item in evidence_items_progress
                if (
                    item.get("analysis", {}).get("status")
                    == "failed"
                )
            ]

            st.success("Evidence intake completed.")

            item_count = len(evidence_items_progress)

            st.write(
                f"✓ Evidence preserved — "
                f"{item_count} item"
                f"{'' if item_count == 1 else 's'}"
            )

            st.write("✓ SHA-256 calculated")

            hash_results = [
                item.get("hash_match")
                for item in evidence_items_progress
                if item.get("hash_match") is not None
            ]

            if hash_results and all(hash_results):

                st.write(
                    "✓ Saved copy hash verified"
                )

            elif hash_results:

                st.write(
                    "⚠ One or more saved-copy hashes "
                    "require review"
                )

            else:

                st.write(
                    "✓ Evidence hash recorded"
                )

            st.write(
                "✓ Evidence manifest created"
            )

            # ---------------------------------------------
            # EXTRACTION STATUS
            # ---------------------------------------------

            telemetry_items = [
                item
                for item in recovered_progress
                if "telemetry"
                in item.get(
                    "analysis",
                    {},
                ).get(
                    "capabilities",
                    [],
                )
            ]

            if telemetry_items:

                row_counts = []

                gps_counts = []

                for item in telemetry_items:

                    extracted = (
                        item.get(
                            "analysis",
                            {},
                        ).get(
                            "extracted",
                            {},
                        )
                    )

                    rows = extracted.get(
                        "total_rows"
                    )

                    gps_rows = extracted.get(
                        "valid_gps_rows"
                    )

                    if isinstance(
                        rows,
                        (int, float),
                    ):
                        row_counts.append(
                            int(rows)
                        )

                    if isinstance(
                        gps_rows,
                        (int, float),
                    ):
                        gps_counts.append(
                            int(gps_rows)
                        )

                total_rows_progress = sum(
                    row_counts
                )

                st.write(
                    f"✓ Telemetry extraction completed"
                    + (
                        f" — {total_rows_progress:,} rows recovered"
                        if row_counts
                        else ""
                    )
                )

                if gps_counts:

                    st.write(
                        f"✓ Valid GPS telemetry — "
                        f"{sum(gps_counts):,} rows"
                    )

            elif recovered_progress:

                st.write(
                    "• Telemetry extraction not applicable "
                    "to the recovered evidence"
                )

            elif failed_progress:

                st.error(
                    "Evidence extraction failed for "
                    "the uploaded item(s)."
                )

            else:

                st.write(
                    "○ Evidence extraction"
                )

            # ---------------------------------------------
            # DETERMINISTIC CHECKS
            # ---------------------------------------------

            all_boolean_checks = []

            for item in recovered_progress:

                checks = (
                    item.get(
                        "analysis",
                        {},
                    ).get(
                        "checks",
                        {},
                    )
                )

                for name, value in checks.items():

                    if isinstance(
                        value,
                        bool,
                    ):
                        all_boolean_checks.append(
                            (name, value)
                        )

            if all_boolean_checks:

                passed_checks = sum(
                    value is True
                    for _, value
                    in all_boolean_checks
                )

                st.write(
                    f"✓ Deterministic checks completed — "
                    f"{passed_checks}/"
                    f"{len(all_boolean_checks)} checks passed"
                )

            elif recovered_progress:

                st.write(
                    "• No deterministic rules were "
                    "applicable to this evidence"
                )

            else:

                st.write(
                    "○ Deterministic checks"
                )

            # ---------------------------------------------
            # AI EXAMINER + VERIFICATION
            # ---------------------------------------------

            if "examiner_result" in st.session_state:

                examiner = (
                    st.session_state[
                        "examiner_result"
                    ]
                )

                verification = examiner[
                    "verification"
                ]

                st.write(
                    "✓ AI examiner completed"
                )

                if verification.get(
                    "all_valid"
                ):

                    st.write(
                        "✓ Citation verification passed"
                    )

                else:

                    st.write(
                        "⚠ Citation verification "
                        "requires review"
                    )

            elif "examiner_error" in st.session_state:

                st.error(
                    "AI examination failed: "
                    + st.session_state[
                        "examiner_error"
                    ]
                )

            else:

                st.write(
                    "○ AI examiner"
                )

                st.write(
                    "○ Citation verification"
                )

            # ---------------------------------------------
            # REPORT
            # ---------------------------------------------

            if "report_result" in st.session_state:

                st.write(
                    "✓ Forensic report generated"
                )

            elif "report_error" in st.session_state:

                st.warning(
                    st.session_state[
                        "report_error"
                    ]
                )

            elif (
                isinstance(
                    current.get("report"),
                    dict,
                )
                and current.get(
                    "report",
                    {},
                ).get("status")
                == "pending_capability_report"
            ):

                st.write(
                    "○ Forensic report — "
                    "capability-based PDF pending"
                )

            else:

                st.write(
                    "○ Forensic report"
                )

            with st.expander(
                "Case intake details"
            ):

                st.json(current)

with evidence:
    st.markdown(
        """
        <br>
        <div class="section-label">Step 04</div>
        <div class="section-title">Examination Results</div>
        """,
        unsafe_allow_html=True,
    )

    current = st.session_state.get("current_case")

    # ---------------------------------------------------------
    # STANDARDIZED EVIDENCE VIEW
    # ---------------------------------------------------------

    evidence_items_ui = (
        current.get("evidence_items", [])
        if isinstance(current, dict)
        else []
    )

    recovered_items_ui = [
        item
        for item in evidence_items_ui
        if (
            item.get("analysis", {}).get("status")
            in {"recovered", "partial"}
            or item.get("status")
            in {"recovered", "partial"}
        )
    ]

    primary_item_ui = (
        recovered_items_ui[0]
        if recovered_items_ui
        else None
    )

    primary_analysis_ui = (
        primary_item_ui.get("analysis", {})
        if primary_item_ui
        else {}
    )

    extracted_ui = primary_analysis_ui.get(
        "extracted",
        {},
    )

    checks_ui = primary_analysis_ui.get(
        "checks",
        {},
    )

    artifacts_ui = primary_analysis_ui.get(
        "artifacts",
        {},
    )

    integrity_ui = primary_analysis_ui.get(
        "integrity",
        {},
    )

    capabilities_ui = set(
        primary_analysis_ui.get(
            "capabilities",
            [],
        )
    )

    col1, col2, col3 = st.columns(3)

    # ---------------------------------------------------------
    # EVIDENCE OVERVIEW
    # ---------------------------------------------------------

    with col1:
        with st.container(border=True):

            st.markdown("### Evidence Overview")

            if primary_item_ui:

                total_rows = extracted_ui.get(
                    "total_rows"
                )

                duration_s = extracted_ui.get(
                    "duration_s"
                )

                max_altitude = extracted_ui.get(
                    "max_altitude_m"
                )

                valid_gps_rows = extracted_ui.get(
                    "valid_gps_rows"
                )

                max_speed = extracted_ui.get(
                    "max_horizontal_speed_ms"
                )

                if duration_s is not None:

                    st.metric(
                        "Duration",
                        f"{duration_s:.3f} s",
                    )

                elif total_rows is not None:

                    st.metric(
                        "Rows examined",
                        f"{int(total_rows):,}",
                    )

                else:
                    st.metric(
                        "Recovered evidence",
                        primary_item_ui.get(
                            "evidence_id",
                            "—",
                        ),
                    )

                if max_altitude is not None:

                    st.metric(
                        "Maximum altitude",
                        f"{float(max_altitude):.1f} m",
                    )

                elif valid_gps_rows is not None:

                    st.metric(
                        "Valid GPS rows",
                        f"{int(valid_gps_rows):,}",
                    )

                else:
                    st.metric(
                        "Maximum altitude",
                        "—",
                    )

                if max_speed is not None:

                    st.metric(
                        "Maximum horizontal speed",
                        f"{float(max_speed):.2f} m/s",
                    )

                elif valid_gps_rows is not None:

                    st.metric(
                        "Valid GPS rows",
                        f"{int(valid_gps_rows):,}",
                    )

                else:

                    st.metric(
                        "Telemetry capabilities",
                        len(capabilities_ui),
                    )

                evidence_format = (
                    primary_analysis_ui.get(
                        "evidence_format"
                    )
                    or primary_item_ui.get(
                        "evidence_format"
                    )
                    or "Unknown"
                )

                st.caption(
                    f"{primary_item_ui.get('evidence_id', 'Evidence')} "
                    f"· {evidence_format}"
                )

                if len(recovered_items_ui) > 1:
                    st.caption(
                        f"{len(recovered_items_ui)} recovered "
                        "evidence items in this case."
                    )

            else:

                st.metric(
                    "Rows examined",
                    "—",
                )

                st.metric(
                    "Maximum altitude",
                    "—",
                )

                st.metric(
                    "Telemetry capabilities",
                    "—",
                )


    # ---------------------------------------------------------
    # EVIDENCE INTEGRITY
    # ---------------------------------------------------------

    with col2:
        with st.container(border=True):

            st.markdown(
                "### Evidence Integrity"
            )

            if primary_item_ui:

                hash_match = primary_item_ui.get(
                    "hash_match"
                )

                if hash_match is None:
                    hash_match = current.get(
                        "hash_match"
                    )

                size_bytes = (
                    primary_item_ui.get(
                        "size_bytes"
                    )
                    or integrity_ui.get(
                        "size_bytes"
                    )
                    or current.get(
                        "size_bytes"
                    )
                )

                sha = (
                    primary_item_ui.get(
                        "sha256_saved"
                    )
                    or integrity_ui.get(
                        "sha256"
                    )
                    or current.get(
                        "sha256_saved",
                        "",
                    )
                )

                if hash_match is True:

                    hash_text = "MATCH"

                elif hash_match is False:

                    hash_text = "MISMATCH"

                else:

                    hash_text = "RECORDED"

                st.metric(
                    "Saved-copy hash",
                    hash_text,
                )

                st.metric(
                    "Evidence size",
                    (
                        f"{int(size_bytes):,} bytes"
                        if size_bytes is not None
                        else "—"
                    ),
                )

                st.caption("SHA-256")

                st.code(
                    (
                        sha[:20] + "…"
                        if sha
                        else "—"
                    ),
                    language=None,
                )

            else:

                st.metric(
                    "Saved-copy hash",
                    "—",
                )

                st.metric(
                    "Evidence size",
                    "—",
                )

                st.caption(
                    "No evidence examined yet."
                )


    # ---------------------------------------------------------
    # DETERMINISTIC FINDINGS
    # ---------------------------------------------------------

    with col3:
        with st.container(border=True):

            st.markdown(
                "### Deterministic Findings"
            )

            boolean_checks = {
                key: value
                for key, value
                in checks_ui.items()
                if isinstance(value, bool)
            }

            if boolean_checks:

                passed = sum(
                    value is True
                    for value
                    in boolean_checks.values()
                )

                not_passed = sum(
                    value is False
                    for value
                    in boolean_checks.values()
                )

                st.metric(
                    "Passed checks",
                    f"{passed}/{len(boolean_checks)}",
                )

                st.metric(
                    "Checks not passed",
                    not_passed,
                )

                st.metric(
                    "Available checks",
                    len(boolean_checks),
                )

                with st.expander(
                    "View deterministic checks"
                ):

                    for key, value in (
                        boolean_checks.items()
                    ):

                        display_name = (
                            key
                            .replace("check_", "")
                            .replace("_", " ")
                            .title()
                        )

                        icon = (
                            "✓"
                            if value
                            else "○"
                        )

                        st.write(
                            f"{icon} {display_name}"
                        )

            else:

                st.metric(
                    "Passed checks",
                    "—",
                )

                st.metric(
                    "Checks not passed",
                    "—",
                )

                st.metric(
                    "Available checks",
                    0,
                )

with examination:
    tamper_items_ui = []

    for item in recovered_items_ui:

        analysis = item.get(
            "analysis",
            {},
        )

        extracted = analysis.get(
            "extracted",
            {},
        )

        assessment = extracted.get(
            "tamper_assessment"
        )

        if assessment:
            tamper_items_ui.append(
                (
                    item,
                    analysis,
                    extracted,
                )
            )


    st.markdown(
        """
        <br>
        <div class="section-label">Deterministic Analysis</div>
        <div class="section-title">Tampering Assessment</div>
        """,
        unsafe_allow_html=True,
    )

    if tamper_items_ui:

        assessment_messages = {
            "NO_DETERMINISTIC_TAMPER_INDICATORS": (
                "No deterministic tamper indicators were detected "
                "in this evidence item."
            ),

            "ANOMALY_DETECTED": (
                "Isolated telemetry anomalies were detected, but "
                "no sustained deterministic indicators of manipulation "
                "were established."
            ),

            "SUSPICIOUS": (
                "Sustained deterministic inconsistency was detected "
                "and warrants further forensic examination."
            ),

            "STRONGLY_SUSPICIOUS": (
                "Multiple sustained deterministic inconsistencies "
                "were identified across independent evidence families."
            ),

            "INSUFFICIENT": (
                "Available evidence was insufficient to perform the "
                "deterministic tampering assessment."
            ),
        }

        assessment_labels = {
            "NO_DETERMINISTIC_TAMPER_INDICATORS":
                "NO DETERMINISTIC TAMPER INDICATORS",

            "ANOMALY_DETECTED":
                "ANOMALY DETECTED",

            "SUSPICIOUS":
                "SUSPICIOUS",

            "STRONGLY_SUSPICIOUS":
                "STRONGLY SUSPICIOUS",

            "INSUFFICIENT":
                "INSUFFICIENT",
        }

        for (
            item,
            analysis,
            extracted,
        ) in tamper_items_ui:

            evidence_id = (
                item.get("evidence_id")
                or analysis.get("evidence_id")
                or "Evidence"
            )

            source_file = (
                item.get("original_filename")
                or analysis.get("source_file")
                or ""
            )

            assessment = str(
                extracted.get(
                    "tamper_assessment",
                    "INSUFFICIENT",
                )
            )

            display_assessment = (
                assessment_labels.get(
                    assessment,
                    assessment.replace(
                        "_",
                        " ",
                    ),
                )
            )

            message = (
                assessment_messages.get(
                    assessment,
                    (
                        "AVERA produced a deterministic "
                        "tampering assessment for this evidence item."
                    ),
                )
            )

            applicable_rules = extracted.get(
                "tamper_applicable_rule_count"
            )

            flagged_rules = extracted.get(
                "tamper_flagged_rule_count"
            )

            high_families = extracted.get(
                "tamper_high_severity_families",
                [],
            )

            if not isinstance(
                high_families,
                (list, tuple),
            ):
                high_families = []

            findings = extracted.get(
                "tamper_findings",
                [],
            )

            if isinstance(findings, str):
                try:
                    findings = json.loads(
                        findings
                    )
                except Exception:
                    findings = []

            with st.container(
                border=True
            ):

                st.markdown(
                    f"### {evidence_id}"
                )

                if source_file:
                    st.caption(
                        source_file
                    )

                st.markdown(
                    f"**{display_assessment}**"
                )

                if assessment in {
                    "SUSPICIOUS",
                }:
                    st.warning(
                        message
                    )

                elif assessment in {
                    "STRONGLY_SUSPICIOUS",
                }:
                    st.error(
                        message
                    )

                else:
                    st.info(
                        message
                    )

                metric_1, metric_2, metric_3 = (
                    st.columns(3)
                )

                with metric_1:
                    st.metric(
                        "Applicable rules",
                        (
                            int(applicable_rules)
                            if applicable_rules
                            is not None
                            else "—"
                        ),
                    )

                with metric_2:
                    st.metric(
                        "Flagged rules",
                        (
                            int(flagged_rules)
                            if flagged_rules
                            is not None
                            else "—"
                        ),
                    )

                with metric_3:
                    st.metric(
                        "Persistent high-severity families",
                        len(high_families),
                    )

                method_version = extracted.get(
                    "tamper_method_version"
                )
                if method_version:
                    method_version = str(method_version).replace("DroneTrace", "AVERA")

                if method_version:
                    st.caption(
                        f"Method: {method_version}"
                    )

                with st.expander(
                    "View deterministic tamper findings"
                ):

                    if findings:

                        for finding in findings:

                            if not isinstance(
                                finding,
                                dict,
                            ):
                                continue

                            rule_id = finding.get(
                                "rule_id",
                                "Finding",
                            )

                            severity = finding.get(
                                "severity",
                                "unknown",
                            )

                            summary = finding.get(
                                "summary",
                                "",
                            )

                            st.markdown(
                                f"**{rule_id}** "
                                f"· {str(severity).upper()}"
                            )

                            if summary:
                                st.write(
                                    summary
                                )

                    else:

                        st.caption(
                            "No deterministic tamper findings "
                            "were flagged for this evidence item."
                        )


    else:
        with st.container(border=True):
            st.caption(
                "No deterministic tampering assessment "
                "has been performed yet."
            )



    # ---------------------------------------------------------
    # COMMUNICATION SECURITY ASSESSMENT
    # ---------------------------------------------------------

    communication_items_ui = []

    for item in recovered_items_ui:

        analysis = item.get(
            "analysis",
            {},
        )

        extracted = analysis.get(
            "extracted",
            {},
        )

        assessment = extracted.get(
            "communication_assessment"
        )

        if assessment:
            communication_items_ui.append(
                (
                    item,
                    analysis,
                    extracted,
                )
            )


    if communication_items_ui:

        st.markdown(
            """
            <br>
            <div class="section-label">Deterministic Analysis</div>
            <div class="section-title">Communication Security Assessment</div>
            """,
            unsafe_allow_html=True,
        )

        communication_messages = {

            "NO_DETERMINISTIC_COMMUNICATION_ANOMALY": (
                "No deterministic communication anomalies were "
                "detected in the examined UAV-ground telemetry."
            ),

            "ANOMALY_DETECTED": (
                "Communication anomalies were detected. These "
                "findings identify unusual telemetry behavior but "
                "do not by themselves establish a specific attack "
                "vector or malicious intent."
            ),

            "SUSPICIOUS": (
                "Multiple or higher-confidence communication "
                "inconsistencies were identified and warrant "
                "further forensic examination. This assessment "
                "does not by itself prove a specific attack."
            ),

            "INSUFFICIENT": (
                "Available evidence was insufficient to perform "
                "the deterministic communication assessment."
            ),
        }

        communication_labels = {

            "NO_DETERMINISTIC_COMMUNICATION_ANOMALY":
                "NO DETERMINISTIC COMMUNICATION ANOMALY",

            "ANOMALY_DETECTED":
                "ANOMALY DETECTED",

            "SUSPICIOUS":
                "SUSPICIOUS",

            "INSUFFICIENT":
                "INSUFFICIENT",
        }

        rule_labels = {
            "flag_comm_time_backwards":
                "Backwards timestamps",

            "flag_comm_time_large_gap":
                "Large time gaps",

            "flag_comm_latency_spike":
                "Latency spikes",

            "flag_comm_packet_burst":
                "Packet bursts",

            "flag_comm_rssi_discontinuity":
                "RSSI discontinuities",

            "flag_comm_gps_jump":
                "GPS discontinuities",

            "flag_comm_replay_pattern":
                "Replay-like repeated sequences",
        }

        for (
            item,
            analysis,
            extracted,
        ) in communication_items_ui:

            evidence_id = (
                item.get("evidence_id")
                or analysis.get("evidence_id")
                or "Evidence"
            )

            source_file = (
                item.get("original_filename")
                or analysis.get("source_file")
                or ""
            )

            assessment = str(
                extracted.get(
                    "communication_assessment",
                    "INSUFFICIENT",
                )
            )

            display_assessment = (
                communication_labels.get(
                    assessment,
                    assessment.replace(
                        "_",
                        " ",
                    ),
                )
            )

            message = (
                communication_messages.get(
                    assessment,
                    (
                        "AVERA produced a deterministic "
                        "communication assessment for this "
                        "evidence item."
                    ),
                )
            )

            anomaly_rows = int(
                extracted.get(
                    "communication_anomaly_row_count",
                    0,
                )
                or 0
            )

            event_count = int(
                extracted.get(
                    "communication_event_count",
                    0,
                )
                or 0
            )

            suspicious_events = int(
                extracted.get(
                    "communication_suspicious_event_count",
                    0,
                )
                or 0
            )

            anomaly_fraction = float(
                extracted.get(
                    "communication_anomaly_row_fraction",
                    0.0,
                )
                or 0.0
            )

            hidden_values_loaded = extracted.get(
                "communication_hidden_values_loaded"
            )

            rule_counts = extracted.get(
                "communication_rule_counts",
                {},
            )

            if not isinstance(
                rule_counts,
                dict,
            ):
                rule_counts = {}

            artifacts = analysis.get(
                "artifacts",
                {},
            )

            if not isinstance(
                artifacts,
                dict,
            ):
                artifacts = {}

            with st.container(
                border=True
            ):

                st.markdown(
                    f"### {evidence_id}"
                )

                if source_file:
                    st.caption(
                        source_file
                    )

                st.markdown(
                    f"**{display_assessment}**"
                )

                if assessment == "SUSPICIOUS":
                    st.warning(
                        message
                    )

                else:
                    st.info(
                        message
                    )

                (
                    metric_1,
                    metric_2,
                    metric_3,
                    metric_4,
                ) = st.columns(4)

                with metric_1:
                    st.metric(
                        "Anomaly rows",
                        anomaly_rows,
                    )

                with metric_2:
                    st.metric(
                        "Detected events",
                        event_count,
                    )

                with metric_3:
                    st.metric(
                        "Suspicious events",
                        suspicious_events,
                    )

                with metric_4:
                    st.metric(
                        "Anomaly fraction",
                        f"{anomaly_fraction:.2%}",
                    )

                if hidden_values_loaded is False:
                    st.success(
                        "Ground-truth values were excluded "
                        "from deterministic analysis."
                    )

                elif hidden_values_loaded is True:
                    st.error(
                        "Blinding verification failed: hidden "
                        "values were reported as loaded."
                    )

                else:
                    st.caption(
                        "Blinding status was not available."
                    )

                with st.expander(
                    "View deterministic communication findings"
                ):

                    st.markdown(
                        "**Rule findings**"
                    )

                    any_rule_count = False

                    for (
                        rule_id,
                        label,
                    ) in rule_labels.items():

                        count = int(
                            rule_counts.get(
                                rule_id,
                                0,
                            )
                            or 0
                        )

                        if count > 0:
                            any_rule_count = True

                        st.write(
                            f"**{label}:** {count}"
                        )

                    if not any_rule_count:
                        st.caption(
                            "No deterministic communication "
                            "rules were flagged."
                        )

                    events_ref = artifacts.get(
                        "communication_events_csv"
                    )

                    if events_ref:

                        events_path = Path(
                            str(events_ref)
                        )

                        candidates = [
                            events_path,
                        ]

                        if not events_path.is_absolute():
                            candidates.append(
                                PROJECT_ROOT
                                / events_path
                            )

                        resolved_events_path = None

                        for candidate in candidates:
                            if candidate.exists():
                                resolved_events_path = (
                                    candidate
                                )
                                break

                        if resolved_events_path:

                            try:
                                events_df = pd.read_csv(
                                    resolved_events_path
                                )

                                if not events_df.empty:

                                    st.markdown(
                                        "**Detected event evidence**"
                                    )

                                    safe_columns = [
                                        "evidence_id",
                                        "alert_start_row",
                                        "alert_end_row",
                                        "start_time",
                                        "end_time",
                                        "alert_rows",
                                        "rule_ids",
                                        "max_rule_count",
                                        "assessment",
                                        "max_latency",
                                        "min_rssi",
                                        "max_packets",
                                        "max_gps_step_m",
                                        "replay_lags",
                                    ]

                                    display_columns = [
                                        col
                                        for col in safe_columns
                                        if col in events_df.columns
                                    ]

                                    event_display = (
                                        events_df[
                                            display_columns
                                        ]
                                        .copy()
                                    )

                                    rename_map = {
                                        "evidence_id":
                                            "Event ID",

                                        "alert_start_row":
                                            "Start row",

                                        "alert_end_row":
                                            "End row",

                                        "start_time":
                                            "Start time",

                                        "end_time":
                                            "End time",

                                        "alert_rows":
                                            "Alert rows",

                                        "rule_ids":
                                            "Rules",

                                        "max_rule_count":
                                            "Max rules",

                                        "assessment":
                                            "Assessment",

                                        "max_latency":
                                            "Max latency",

                                        "min_rssi":
                                            "Min RSSI",

                                        "max_packets":
                                            "Max packets",

                                        "max_gps_step_m":
                                            "Max GPS step (m)",

                                        "replay_lags":
                                            "Replay-like lags",
                                    }

                                    event_display.rename(
                                        columns=rename_map,
                                        inplace=True,
                                    )

                                    st.dataframe(
                                        event_display,
                                        use_container_width=True,
                                        hide_index=True,
                                    )

                                else:
                                    st.caption(
                                        "No communication events "
                                        "were generated."
                                    )

                            except Exception as exc:

                                st.caption(
                                    "Communication event details "
                                    "could not be displayed: "
                                    f"{exc}"
                                )

                        else:
                            st.caption(
                                "Communication event artifact "
                                "was not found."
                            )

                    else:
                        st.caption(
                            "No communication event artifact "
                            "is available for this evidence item."
                        )


    # ---------------------------------------------------------
    # VISUALS
    # ---------------------------------------------------------

    st.markdown(
        """
        <br>
        <div class="section-label">Telemetry</div>
        <div class="section-title">Evidence Visualizations</div>
        """,
        unsafe_allow_html=True,
    )

    normalized_ref = None

    for artifact_key in [
        "normalized_telemetry_csv",
        "normalized_csv",
        "telemetry_normalized_csv",
        "normalized",
    ]:
        if artifacts_ui.get(
            artifact_key
        ):
            normalized_ref = (
                artifacts_ui[
                    artifact_key
                ]
            )
            break

    # Legacy DJI compatibility fallback.
    legacy_telemetry = (
        st.session_state.get(
            "telemetry_summary"
        )
    )

    if (
        normalized_ref is None
        and legacy_telemetry
    ):
        normalized_ref = (
            legacy_telemetry.get(
                "normalized_csv"
            )
        )


    def _resolve_ui_artifact(
        artifact_value,
    ):
        if not artifact_value:
            return None

        candidate = Path(
            str(artifact_value)
        )

        if candidate.is_absolute():
            return candidate

        return (
            PROJECT_ROOT
            / candidate
        ).resolve()


    normalized_path = (
        _resolve_ui_artifact(
            normalized_ref
        )
    )

    if (
        normalized_path
        and normalized_path.exists()
    ):

        try:

            flight_df = pd.read_csv(
                normalized_path
            )

            # ---------------------------------------------
            # GPS
            # ---------------------------------------------

            if {
                "latitude",
                "longitude",
            }.issubset(
                flight_df.columns
            ):

                gps_df = flight_df[
                    [
                        "latitude",
                        "longitude",
                    ]
                ].copy()

                gps_df[
                    "latitude"
                ] = pd.to_numeric(
                    gps_df["latitude"],
                    errors="coerce",
                )

                gps_df[
                    "longitude"
                ] = pd.to_numeric(
                    gps_df["longitude"],
                    errors="coerce",
                )

                gps_df = (
                    gps_df
                    .dropna()
                )

                gps_df = gps_df[
                    (
                        gps_df["latitude"]
                        != 0
                    )
                    |
                    (
                        gps_df["longitude"]
                        != 0
                    )
                ]

            else:

                gps_df = pd.DataFrame(
                    columns=[
                        "latitude",
                        "longitude",
                    ]
                )

            # ---------------------------------------------
            # GENERIC TIMELINE
            # ---------------------------------------------

            timeline_df = flight_df.copy()

            if "timestamp" in (
                timeline_df.columns
            ):

                numeric_time = pd.to_numeric(
                    timeline_df[
                        "timestamp"
                    ],
                    errors="coerce",
                )

                if (
                    numeric_time.notna().sum()
                    >=
                    len(timeline_df) * 0.8
                ):

                    first_time = (
                        numeric_time
                        .dropna()
                        .iloc[0]
                    )

                    timeline_df[
                        "elapsed"
                    ] = (
                        numeric_time
                        - first_time
                    )

                    elapsed_label = (
                        "Elapsed source time"
                    )

                else:

                    parsed_time = (
                        pd.to_datetime(
                            timeline_df[
                                "timestamp"
                            ],
                            errors="coerce",
                        )
                    )

                    valid_time = (
                        parsed_time
                        .dropna()
                    )

                    if not valid_time.empty:

                        first_time = (
                            valid_time.iloc[0]
                        )

                        timeline_df[
                            "elapsed"
                        ] = (
                            parsed_time
                            - first_time
                        ).dt.total_seconds()

                        elapsed_label = (
                            "Elapsed time (s)"
                        )

                    else:

                        timeline_df[
                            "elapsed"
                        ] = range(
                            len(timeline_df)
                        )

                        elapsed_label = (
                            "Sample"
                        )

            elif "source_row" in (
                timeline_df.columns
            ):

                timeline_df[
                    "elapsed"
                ] = pd.to_numeric(
                    timeline_df[
                        "source_row"
                    ],
                    errors="coerce",
                )

                elapsed_label = "Sample"

            else:

                timeline_df[
                    "elapsed"
                ] = range(
                    len(timeline_df)
                )

                elapsed_label = "Sample"

            metric_candidates = [
                (
                    "altitude_m",
                    "Altitude",
                    "Altitude (m)",
                ),
                (
                    "horizontal_speed_ms",
                    "Horizontal Speed",
                    "Horizontal speed (m/s)",
                ),
                (
                    "vertical_speed_ms",
                    "Vertical Speed",
                    "Vertical speed (m/s)",
                ),
                (
                    "rssi",
                    "RSSI",
                    "RSSI",
                ),
                (
                    "latency",
                    "Latency",
                    "Latency",
                ),
                (
                    "battery",
                    "Battery",
                    "Battery",
                ),
                (
                    "packets",
                    "Packets",
                    "Packets",
                ),
            ]

            available_metrics = [
                item
                for item
                in metric_candidates
                if item[0]
                in timeline_df.columns
            ]

            visual1, visual2 = (
                st.columns(2)
            )

            # ---------------------------------------------
            # GPS VISUALIZATION
            # ---------------------------------------------

            with visual1:

                with st.container(
                    border=True
                ):

                    st.markdown(
                        "### Flight Path"
                    )

                    st.caption(
                        f"{len(gps_df):,} "
                        "valid GPS telemetry samples"
                    )

                    if not gps_df.empty:

                        # Avoid trying to draw tens of
                        # thousands of browser points.
                        if len(gps_df) > 5000:

                            step = max(
                                len(gps_df)
                                // 5000,
                                1,
                            )

                            gps_plot_df = (
                                gps_df
                                .iloc[::step]
                                .copy()
                            )

                        else:

                            gps_plot_df = (
                                gps_df
                            )

                        flight_path_chart = (
                            alt.Chart(
                                gps_plot_df
                            )
                            .mark_circle(
                                size=20,
                                opacity=0.65,
                            )
                            .encode(
                                x=alt.X(
                                    "longitude:Q",
                                    title="Longitude",
                                    scale=alt.Scale(
                                        zero=False
                                    ),
                                ),
                                y=alt.Y(
                                    "latitude:Q",
                                    title="Latitude",
                                    scale=alt.Scale(
                                        zero=False
                                    ),
                                ),
                                tooltip=[
                                    alt.Tooltip(
                                        "latitude:Q",
                                        title="Latitude",
                                        format=".6f",
                                    ),
                                    alt.Tooltip(
                                        "longitude:Q",
                                        title="Longitude",
                                        format=".6f",
                                    ),
                                ],
                            )
                            .properties(
                                height=420
                            )
                            .interactive()
                        )

                        st.altair_chart(
                            flight_path_chart,
                            use_container_width=True,
                        )

                    else:

                        st.info(
                            "No valid GPS coordinates "
                            "were available for this "
                            "evidence item."
                        )

            # ---------------------------------------------
            # CAPABILITY-BASED TIMELINE
            # ---------------------------------------------

            with visual2:

                with st.container(
                    border=True
                ):

                    st.markdown(
                        "### Telemetry Timeline"
                    )

                    if available_metrics:

                        tab_names = [
                            item[1]
                            for item
                            in available_metrics
                        ]

                        tabs = st.tabs(
                            tab_names
                        )

                        for tab, (
                            column_name,
                            _,
                            axis_title,
                        ) in zip(
                            tabs,
                            available_metrics,
                        ):

                            with tab:

                                chart_df = (
                                    timeline_df[
                                        [
                                            "elapsed",
                                            column_name,
                                        ]
                                    ]
                                    .copy()
                                )

                                chart_df[
                                    column_name
                                ] = pd.to_numeric(
                                    chart_df[
                                        column_name
                                    ],
                                    errors="coerce",
                                )

                                chart_df = (
                                    chart_df
                                    .dropna()
                                )

                                if (
                                    len(chart_df)
                                    > 5000
                                ):

                                    step = max(
                                        len(chart_df)
                                        // 5000,
                                        1,
                                    )

                                    chart_df = (
                                        chart_df
                                        .iloc[::step]
                                    )

                                if not (
                                    chart_df.empty
                                ):

                                    chart_df = (
                                        chart_df
                                        .set_index(
                                            "elapsed"
                                        )
                                    )

                                    st.line_chart(
                                        chart_df,
                                        height=350,
                                    )

                                    st.caption(
                                        f"{axis_title} "
                                        f"over {elapsed_label.lower()}"
                                    )

                                else:

                                    st.info(
                                        "No usable values "
                                        "were recovered for "
                                        "this telemetry field."
                                    )

                    else:

                        st.info(
                            "No plottable telemetry "
                            "fields were recovered."
                        )

        except Exception as exc:

            st.error(
                "Could not load evidence "
                "visualizations: "
                + str(exc)
            )

    else:

        visual1, visual2 = (
            st.columns(2)
        )

        with visual1:

            with st.container(
                border=True
            ):

                st.markdown(
                    "### Flight Path"
                )

                if "gps" in capabilities_ui:

                    st.caption(
                        "GPS was recovered, but "
                        "the normalized telemetry "
                        "artifact could not be loaded."
                    )

                else:

                    st.caption(
                        "This evidence does not "
                        "provide usable GPS data."
                    )

        with visual2:

            with st.container(
                border=True
            ):

                st.markdown(
                    "### Telemetry Timeline"
                )

                st.caption(
                    "No normalized telemetry "
                    "artifact is currently "
                    "available for plotting."
                )

with examination:
    st.markdown(
        """
        <br>
        <div class="section-label">Evidence Interpretation</div>
        <div class="section-title">AI Examiner Assessment</div>
        """,
        unsafe_allow_html=True,
    )

    examiner_result = st.session_state.get(
        "examiner_result"
    )

    if examiner_result:

        with st.container(border=True):

            st.markdown(
                examiner_result["report"]
            )

            st.caption(
                "The AI examiner receives only allow-listed "
                "deterministic evidence. Ground truth is not "
                "supplied to the examiner."
            )

    else:

        with st.container(border=True):

            if "examiner_error" in st.session_state:

                st.error(
                    "AI examiner could not complete: "
                    + st.session_state["examiner_error"]
                )

            else:

                st.caption(
                    "No AI examination has been performed yet."
                )

                st.markdown(
                    """
                    The AI examiner receives only
                    **allow-listed deterministic evidence**.
                    Findings must cite supporting evidence before
                    they can pass verification.
                    """
                )


    # ---------------------------------------------------------
    # CITATIONS
    # ---------------------------------------------------------

    st.markdown(
        """
        <br>
        <div class="section-label">Verification</div>
        <div class="section-title">Citation Verification</div>
        """,
        unsafe_allow_html=True,
    )

    examiner_result = st.session_state.get(
        "examiner_result"
    )

    if examiner_result:

        verification = examiner_result[
            "verification"
        ]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Citations verified",
                (
                    f"{verification.get('existence_valid_count', 0)}"
                    f"/{verification.get('citation_count', 0)}"
                ),
            )

        with c2:
            st.metric(
                "Values verified",
                (
                    f"{verification.get('value_match_count', 0)}"
                    f"/{verification.get('value_checked_count', 0)}"
                ),
            )

        with c3:
            st.metric(
                "Overall verification",
                (
                    "PASS"
                    if verification.get("all_valid")
                    else "REVIEW"
                ),
            )

        with st.expander(
            "View citation verification details"
        ):
            st.json(verification)

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric("Citations verified", "—")
        c2.metric("Values verified", "—")
        c3.metric("Overall verification", "—")

with reports:
    st.divider()

    st.markdown(
        """
        <div class="section-label">Output</div>
        <div class="section-title">Forensic Report</div>
        """,
        unsafe_allow_html=True,
    )

    report_result = st.session_state.get(
        "report_result"
    )

    # AVERA PDF REGENERATION
    active_report_case = st.session_state.get("current_case")

    if isinstance(active_report_case, dict) and active_report_case.get("case_id"):
        active_report_dir = (
            PROJECT_ROOT
            / "cases"
            / str(active_report_case["case_id"])
        )

        if st.button(
            "Regenerate PDF with latest case records",
            key="avera_regenerate_pdf",
            use_container_width=True,
        ):
            try:
                with st.spinner('Generating PDF…', show_time=True):
                    refreshed_report = generate_case_report(
                        active_report_dir
                    )
                st.session_state["report_result"] = refreshed_report
                st.session_state.pop("report_error", None)
                report_result = refreshed_report
                st.success(
                    "PDF regenerated using the latest case records."
                )
            except Exception as exc:
                st.error(
                    "PDF regeneration failed: " + str(exc)
                )

    if report_result:

        report_path = (
            PROJECT_ROOT
            / report_result["report_path"]
        ).resolve()

        if report_path.exists():

            pdf_bytes = report_path.read_bytes()

            st.success("Forensic report generated successfully.")

            report_col1, report_col2 = st.columns(2)

            with report_col1:

                show_report = st.toggle(
                    "View report",
                    value=False,
                )

            with report_col2:

                st.download_button(
                    "Download PDF",
                    data=pdf_bytes,
                    file_name=report_result[
                        "report_filename"
                    ],
                    mime="application/pdf",
                    use_container_width=True,
                )

            if show_report:

                pdf_document = fitz.open(
                    stream=pdf_bytes,
                    filetype="pdf",
                )

                page_count = pdf_document.page_count

                st.caption(
                    f"{page_count} report pages"
                )

                selected_page = st.number_input(
                    "Preview page",
                    min_value=1,
                    max_value=page_count,
                    value=1,
                    step=1,
                )

                page = pdf_document.load_page(
                    int(selected_page) - 1
                )

                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(1.4, 1.4),
                    alpha=False,
                )

                page_png = pixmap.tobytes("png")

                import io
                st.image(
                    io.BytesIO(page_png),
                    width="stretch",
                )

                pdf_document.close()

            st.caption(
                f"Report size: "
                f"{report_result['size_bytes']:,} bytes"
            )

        else:

            st.error(
                "The report metadata exists, but the PDF file "
                "could not be found."
            )

    elif "report_error" in st.session_state:

        st.error(
            st.session_state["report_error"]
        )

    else:

        st.caption(
            "The forensic report will be generated automatically "
            "after examination and successful citation verification."
        )

        st.button(
            "Download PDF",
            disabled=True,
            use_container_width=True,
        )

with flight:
    flight_case = st.session_state.get("current_case")

    if flight_case:
        st.divider()

        try:
            from visualization.flight_reconstruction import (
                render_flight_reconstruction
            )

            with st.spinner('Loading flight recordings and visualization…', show_time=True):
                render_flight_reconstruction(
                    PROJECT_ROOT,
                    flight_case
                )

        except Exception as exc:
            st.warning(
                f"Flight visualization unavailable: {exc}"
            )

        st.divider()

with investigator:
    st.divider()

    st.markdown(
        """
        <div class="section-label">Interactive Examination</div>
        <div class="section-title">Investigator Assistant</div>
        """,
        unsafe_allow_html=True,
    )

with investigator:
    current_case = st.session_state.get(
        "current_case"
    )

    examiner_result = st.session_state.get(
        "examiner_result"
    )

    if (
        current_case
        and examiner_result
    ):

        active_case_id = current_case.get(
            "case_id"
        )

        if active_case_id:

            active_case_dir = (
                PROJECT_ROOT
                / "cases"
                / str(active_case_id)
            )

            from agents.predictive_assessment import (
                generate_assessment, load_assessment, NOTICE,
            )
            with st.expander("Predictive Investigative Assessment", expanded=True):
                st.caption(NOTICE)
                if st.button("Generate investigative assessment", key="predictive_assessment_generate"):
                    try:
                        with st.spinner("Evaluating evidence and competing hypotheses..."):
                            generate_assessment(active_case_dir)
                    except Exception as exc:
                        st.warning(f"Assessment not generated: {exc}")
                try:
                    assessment = load_assessment(active_case_dir)
                    if assessment:
                        st.markdown(assessment["answer"])
                        st.caption("Regenerate the forensic PDF to include this provisional assessment.")
                    else:
                        st.caption("No current assessment. Generate after examination.")
                except Exception as exc:
                    st.warning(f"Assessment unavailable: {exc}")

            # Reset chat automatically when the examined case changes.
            if (
                st.session_state.get(
                    "investigator_chat_case_id"
                )
                != active_case_id
            ):

                st.session_state[
                    "investigator_chat_case_id"
                ] = active_case_id

                st.session_state[
                    "investigator_chat_history"
                ] = []

            chat_history = (
                st.session_state.get(
                    "investigator_chat_history",
                    [],
                )
            )

            st.caption(
                "Ask follow-up questions about the examined case. "
                "Answers are restricted to the recovered AVERA "
                "evidence and are checked against the same citation "
                "verification system used by the examiner."
            )

            with st.container(
                border=True
            ):

                if not chat_history:

                    st.markdown(
                        """
                        **Example questions**

                        - Why was the telemetry flagged?
                        - Do we know who owns the drone?
                        - Does the image GPS match the flight?
                        - Does the image prove authenticity?
                        - What evidence is still insufficient?
                        """
                    )

                for message in chat_history:

                    role = message.get(
                        "role",
                        "assistant",
                    )

                    content = message.get(
                        "content",
                        "",
                    )

                    with st.chat_message(
                        role
                    ):

                        st.markdown(
                            content
                        )

                        if (
                            role == "assistant"
                            and "verification_pass"
                            in message
                        ):

                            verification = (
                                message.get(
                                    "verification",
                                    {},
                                )
                            )

                            citation_count = (
                                verification.get(
                                    "citation_count",
                                    0,
                                )
                            )

                            citation_valid = (
                                verification.get(
                                    "existence_valid_count",
                                    0,
                                )
                            )

                            value_count = (
                                verification.get(
                                    "value_checked_count",
                                    0,
                                )
                            )

                            value_valid = (
                                verification.get(
                                    "value_match_count",
                                    0,
                                )
                            )

                            if message.get(
                                "verification_pass"
                            ):

                                st.caption(
                                    "✓ Verified response · "
                                    f"Citations {citation_valid}/"
                                    f"{citation_count} · "
                                    f"Values {value_valid}/"
                                    f"{value_count}"
                                )

                            else:

                                st.warning(
                                    "This response requires review. "
                                    f"Citations {citation_valid}/"
                                    f"{citation_count}; "
                                    f"Values {value_valid}/"
                                    f"{value_count}."
                                )

                investigator_question = (
                    st.chat_input(
                        "Ask about this case..."
                    )
                )

                if investigator_question:

                    previous_history = list(
                        chat_history
                    )

                    chat_history.append(
                        {
                            "role":
                                "user",

                            "content":
                                investigator_question,
                        }
                    )

                    try:

                        with st.spinner(
                            "Checking the case evidence..."
                        ):

                            assistant_result = (
                                answer_investigator_question(
                                    active_case_dir,
                                    investigator_question,
                                    history=previous_history,
                                )
                            )

                        chat_history.append(
                            {
                                "role":
                                    "assistant",

                                "content":
                                    assistant_result[
                                        "answer"
                                    ],

                                "verification":
                                    assistant_result[
                                        "verification"
                                    ],

                                "verification_pass":
                                    assistant_result[
                                        "verification_pass"
                                    ],

                                "status":
                                    assistant_result[
                                        "status"
                                    ],
                            }
                        )

                    except Exception as exc:

                        chat_history.append(
                            {
                                "role":
                                    "assistant",

                                "content":
                                    (
                                        "The Investigator Assistant "
                                        "could not complete this "
                                        "question: "
                                        + str(exc)
                                    ),

                                "verification":
                                    {},

                                "verification_pass":
                                    False,

                                "status":
                                    "error",
                            }
                        )

                    st.session_state[
                        "investigator_chat_history"
                    ] = chat_history

                    st.rerun()

        else:

            st.caption(
                "No active case ID is available for "
                "investigator questioning."
            )

    else:

        with st.container(
            border=True
        ):

            st.caption(
                "Complete a forensic examination first. "
                "The Investigator Assistant becomes available "
                "after the AI examiner has processed the case."
            )


with triage:
    st.header("AI Triage Audit")
    case = st.session_state.get("current_case")
    if case:
        audit_dir = PROJECT_ROOT / "cases" / case["case_id"] / "triage_audit"
        audits = sorted(audit_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if audits:
            selected = st.selectbox("Saved triage audit", audits, format_func=lambda p: p.name)
            try:
                st.json(json.loads(selected.read_text(encoding="utf-8")))
            except Exception as exc:
                st.warning(f"Audit unavailable: {exc}")
        else:
            st.info("No saved AI triage audit found.")
    else:
        st.info("Open or examine a case first.")
with correlation:
    st.header("Cross-evidence findings")
    case = st.session_state.get("current_case")
    if case:
        for label, field in [("Correlation", "correlations"), ("Context mapping", "context_mapping"), ("Ownership evidence", "ownership_evidence"), ("Ownership claim comparison", "ownership_claim_comparison")]:
            with st.expander(label, expanded=field == "correlations"):
                if field in case:
                    st.json(case[field])
                else:
                    st.info("Not available in this case.")
    else:
        st.info("Open or examine a case first.")
