from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceAnalysis:
    # Identity
    evidence_id: str
    source_file: str
    extension: str

    # What DroneTrace determined this evidence actually is
    evidence_class: str
    evidence_format: str

    # recovered | partial | failed
    status: str
    status_reason: Optional[str] = None

    # Evidence preservation / provenance
    integrity: Dict[str, Any] = field(default_factory=dict)

    # What useful information was actually recovered.
    # Examples:
    # telemetry, timestamps, gps, altitude, speed,
    # heading, exif, image_timestamp, mobile_app
    capabilities: List[str] = field(default_factory=list)

    # Deterministically extracted values
    extracted: Dict[str, Any] = field(default_factory=dict)

    # Deterministic checks and their results
    checks: Dict[str, Any] = field(default_factory=dict)

    # Generated files such as normalized CSVs and charts
    artifacts: Dict[str, str] = field(default_factory=dict)

    # Non-fatal problems or interpretation limits
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    # Parser provenance
    parser_name: Optional[str] = None
    parser_version: Optional[str] = None

    # Fatal parser error, if one occurred
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


@dataclass
class CorrelationFinding:
    finding_id: str

    # Evidence actually involved in the comparison
    evidence_ids: List[str]

    # SUPPORTED | CONFLICTING | INSUFFICIENT | UNASSESSED
    status: str

    summary: str

    # Deterministic values used in the comparison
    values: Dict[str, Any] = field(default_factory=dict)

    # Evidence-field citations used to support the finding
    citations: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class ExaminationResult:
    case_id: str

    evidence: List[EvidenceAnalysis] = field(default_factory=list)

    correlations: List[CorrelationFinding] = field(default_factory=list)

    ai_assessment: Optional[str] = None

    citation_verification: Dict[str, Any] = field(default_factory=dict)

    def available_capabilities(self):
        capabilities = set()

        for item in self.evidence:
            if item.status in {"recovered", "partial"}:
                capabilities.update(item.capabilities)

        return sorted(capabilities)

    def failed_evidence(self):
        return [
            item
            for item in self.evidence
            if item.status == "failed"
        ]

    def to_dict(self):
        return asdict(self)
