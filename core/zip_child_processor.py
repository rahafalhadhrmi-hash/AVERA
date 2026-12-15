from pathlib import Path, PurePosixPath
import hashlib
import zipfile

from core.evidence_router import identify_evidence
from core.evidence_processor import process_evidence


MAX_CHILD_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_PROMOTED_CHILDREN = 20


def _unsafe_name(name):
    name = name.replace("\\", "/")
    value = PurePosixPath(name)

    return (
        value.is_absolute()
        or ".." in value.parts
    )


def _is_symlink(info):
    mode = (
        info.external_attr >> 16
    ) & 0o170000

    return mode == 0o120000


def _connected_candidate(member_name):
    suffix = (
        Path(member_name)
        .suffix
        .lower()
    )

    # A .txt extension alone is NOT enough.
    # Only DJI flight-record TXT files belong
    # in the DJI TXT parser.
    if suffix == ".txt":
        return (
            Path(member_name)
            .name
            .lower()
            .startswith(
                "djiflightrecord_"
            )
        )

    # Other currently connected artifact types
    # can be determined by the universal router.
    route = identify_evidence(
        Path(member_name).name
    )

    return (
        route.parser_connected
        and route.evidence_format
        not in {
            "ZIP_ACQUISITION",
            "EWF_E01",
            "RAW_001",
        }
    )


def _sha256(path):
    sha = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            sha.update(chunk)

    return sha.hexdigest()


def promote_zip_children(
    zip_path,
    case_dir,
    project_root,
    parent_evidence_id,
):
    zip_path = Path(zip_path)
    case_dir = Path(case_dir)
    project_root = Path(project_root)

    promoted = []
    skipped = []

    total_written = 0
    child_number = 0

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as archive:

        for info in archive.infolist():

            if info.is_dir():
                continue

            member_name = (
                info.filename
            )

            if _unsafe_name(
                member_name
            ):
                skipped.append(
                    {
                        "member":
                            member_name,
                        "reason":
                            "unsafe_path",
                    }
                )
                continue

            if _is_symlink(
                info
            ):
                skipped.append(
                    {
                        "member":
                            member_name,
                        "reason":
                            "symlink",
                    }
                )
                continue

            if not _connected_candidate(
                member_name
            ):
                continue

            if info.file_size > MAX_CHILD_BYTES:
                skipped.append(
                    {
                        "member":
                            member_name,
                        "reason":
                            "child_size_limit",
                    }
                )
                continue

            if (
                total_written
                + info.file_size
                > MAX_TOTAL_BYTES
            ):
                skipped.append(
                    {
                        "member":
                            member_name,
                        "reason":
                            "total_size_limit",
                    }
                )
                break

            if (
                child_number
                >= MAX_PROMOTED_CHILDREN
            ):
                skipped.append(
                    {
                        "member":
                            member_name,
                        "reason":
                            "child_count_limit",
                    }
                )
                break

            child_number += 1

            child_id = (
                f"{parent_evidence_id}."
                f"{child_number:03d}"
            )

            original_name = (
                Path(member_name).name
            )

            child_dir = (
                case_dir
                / "evidence"
                / child_id
            )

            child_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Prefix with child number so duplicate
            # basenames inside the archive cannot
            # overwrite one another.
            saved_name = (
                f"{child_number:03d}_"
                f"{original_name}"
            )

            child_path = (
                child_dir
                / saved_name
            )

            sha = hashlib.sha256()

            with archive.open(
                info,
                "r",
            ) as source, child_path.open(
                "wb"
            ) as target:

                while True:
                    chunk = source.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    target.write(
                        chunk
                    )

                    sha.update(
                        chunk
                    )

            extracted_sha = (
                sha.hexdigest()
            )

            saved_sha = _sha256(
                child_path
            )

            total_written += (
                child_path.stat()
                .st_size
            )

            analysis = process_evidence(
                evidence_path=child_path,
                case_dir=case_dir,
                evidence_id=child_id,
            )

            # Preserve the container relationship
            # inside the standardized output.
            analysis.extracted[
                "parent_evidence_id"
            ] = parent_evidence_id

            analysis.extracted[
                "container_member"
            ] = member_name

            analysis.extracted[
                "container_source"
            ] = zip_path.name

            try:
                saved_path = str(
                    child_path.relative_to(
                        project_root
                    )
                )
            except ValueError:
                saved_path = str(
                    child_path
                )

            record = {
                "evidence_id":
                    child_id,

                "parent_evidence_id":
                    parent_evidence_id,

                "container_member":
                    member_name,

                "derived_from_container":
                    True,

                "original_filename":
                    original_name,

                "saved_path":
                    saved_path,

                "size_bytes":
                    child_path.stat()
                    .st_size,

                "sha256_uploaded":
                    extracted_sha,

                "sha256_saved":
                    saved_sha,

                "hash_match":
                    (
                        extracted_sha
                        == saved_sha
                    ),

                "evidence_class":
                    analysis.evidence_class,

                "evidence_format":
                    analysis.evidence_format,

                "status":
                    analysis.status,

                "status_reason":
                    analysis.status_reason,

                "capabilities":
                    analysis.capabilities,

                "analysis":
                    analysis.to_dict(),
            }

            promoted.append(
                record
            )

    return {
        "promoted":
            promoted,

        "skipped":
            skipped,

        "promoted_count":
            len(promoted),

        "bytes_extracted":
            total_written,
    }
