from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class EvidenceRecord:
    evidence_id: str
    original_filename: str
    extension: str

    evidence_type: str
    evidence_format: str

    status: str

    parser_connected: bool = False
    parser_name: Optional[str] = None

    saved_path: Optional[str] = None
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None

    features: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)

    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)
