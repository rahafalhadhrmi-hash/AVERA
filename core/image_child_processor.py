
"""Promote previously examined forensic image children."""

from pathlib import Path
import hashlib
import json
from copy import deepcopy


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def promote_image_children(parent, case_dir, project_root):
    case_dir = Path(case_dir).resolve()
    project_root = Path(project_root).resolve()

    def resolve_path(value):
        path = Path(value)
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.is_relative_to(case_dir):
            raise ValueError("Artifact outside case workspace")
        return path

    parent_id = parent["evidence_id"]

    manifest_path = resolve_path(
        parent["analysis"]["artifacts"][
            "child_examination_manifest_json"
        ]
    )

    manifest = json.loads(manifest_path.read_text())

    if manifest["source_image_sha256"] != parent["sha256_saved"]:
        raise ValueError("Parent image hash mismatch")

    promoted = []
    seen = set()

    for child in manifest["children"]:
        if child.get("analysis_status") != "analyzed":
            continue

        analysis = deepcopy(child.get("analysis"))

        if not analysis:
            raise ValueError(
                "Complete child analysis unavailable"
            )

        child_id = child["child_evidence_id"]

        if (
            not child_id.startswith(parent_id + "_A")
            or child_id in seen
            or analysis["evidence_id"] != child_id
        ):
            raise ValueError("Invalid child evidence ID")

        path = resolve_path(child["extraction_output_path"])
        expected = child["extraction_sha256"]
        actual = _sha256(path)

        if (
            actual != expected
            or analysis["integrity"]["sha256"] != actual
            or analysis["integrity"]["size_bytes"]
                != path.stat().st_size
        ):
            raise ValueError("Child artifact integrity mismatch")

        original_path = child["source_path"]
        original_name = Path(original_path).name

        analysis["source_file"] = original_name
        analysis["extracted"].update({
            "parent_evidence_id": parent_id,
            "original_filesystem_path": original_path,
            "source_image_sha256": manifest["source_image_sha256"],
            "filesystem_offset": child.get("filesystem_offset"),
            "filesystem_inode": child.get("inode"),
        })

        promoted.append({
            "evidence_id": child_id,
            "parent_evidence_id": parent_id,
            "derived_from_container": True,
            "original_filesystem_path": original_path,
            "original_filename": original_name,
            "saved_path": str(path.relative_to(project_root)),
            "size_bytes": path.stat().st_size,
            "sha256_uploaded": expected,
            "sha256_saved": actual,
            "hash_match": True,
            "evidence_class": analysis["evidence_class"],
            "evidence_format": analysis["evidence_format"],
            "status": analysis["status"],
            "status_reason": analysis["status_reason"],
            "capabilities": analysis["capabilities"],
            "analysis": analysis,
        })

        seen.add(child_id)

    return promoted
