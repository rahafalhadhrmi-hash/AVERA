from pathlib import Path, PurePosixPath
import hashlib
import json
import sqlite3
import zipfile

from examination_schema import EvidenceAnalysis


def _hash_file(path):
    path = Path(path)
    sha = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)

    return {
        "sha256": sha.hexdigest(),
        "size_bytes": path.stat().st_size,
    }


# =========================================================
# SQLITE / DB
# =========================================================

def process_sqlite_db(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    path = Path(evidence_path)
    integrity = _hash_file(path)

    try:
        with path.open("rb") as f:
            magic = f.read(16)

        if magic != b"SQLite format 3\x00":
            return EvidenceAnalysis(
                evidence_id=evidence_id,
                source_file=path.name,
                extension=path.suffix.lower(),
                evidence_class="app_db",
                evidence_format="SQLITE_DB",
                status="failed",
                status_reason="SQLite header validation failed.",
                integrity=integrity,
                checks={
                    "check_sqlite_valid": False,
                },
                parser_name="forensic_batch_adapter",
            )

        uri = (
            f"file:{path.resolve()}"
            "?mode=ro&immutable=1"
        )

        con = sqlite3.connect(
            uri,
            uri=True,
        )

        try:
            rows = con.execute(
                """
                SELECT name, sql
                FROM sqlite_master
                WHERE type='table'
                ORDER BY name
                """
            ).fetchall()

            tables = [
                (name, sql)
                for name, sql in rows
                if not name.startswith("sqlite_")
            ]

            counts = {}
            schema = {}

            for name, sql in tables[:100]:
                safe_name = name.replace(
                    '"',
                    '""',
                )

                try:
                    count = con.execute(
                        f'SELECT COUNT(*) '
                        f'FROM "{safe_name}"'
                    ).fetchone()[0]

                    counts[name] = int(count)

                except Exception:
                    counts[name] = None

                try:
                    columns = con.execute(
                        f'PRAGMA table_info("{safe_name}")'
                    ).fetchall()

                    schema[name] = [
                        {
                            "name": column[1],
                            "type": column[2],
                            "notnull": bool(column[3]),
                            "primary_key": bool(column[5]),
                        }
                        for column in columns
                    ]

                except Exception:
                    schema[name] = []

        finally:
            con.close()

        valid_counts = [
            value
            for value in counts.values()
            if isinstance(value, int)
        ]

        total_rows = sum(valid_counts)

        largest = max(
            (
                (name, count)
                for name, count in counts.items()
                if isinstance(count, int)
            ),
            key=lambda item: item[1],
            default=(None, None),
        )

        analysis_dir = (
            Path(case_dir)
            / "analysis"
            / evidence_id
        )

        analysis_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        inventory_path = (
            analysis_dir
            / "sqlite_inventory.json"
        )

        inventory_path.write_text(
            json.dumps(
                {
                    "tables": [
                        name
                        for name, _ in tables
                    ],
                    "row_counts": counts,
                    "schema": schema,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=path.suffix.lower(),
            evidence_class="app_db",
            evidence_format="SQLITE_DB",
            status="recovered",
            status_reason=(
                "SQLite database validated and "
                "inventoried read-only."
            ),
            integrity=integrity,
            capabilities=[
                "app_database",
                "database_schema",
                "table_inventory",
            ],
            extracted={
                "table_count":
                    len(tables),

                "table_names":
                    json.dumps(
                        [name for name, _ in tables]
                    ),

                "total_rows":
                    total_rows,

                "largest_table":
                    largest[0],

                "largest_table_rows":
                    largest[1],

                "sqlite_version":
                    sqlite3.sqlite_version,
            },
            checks={
                "check_sqlite_valid": True,
                "check_database_readable": True,
            },
            artifacts={
                "database_inventory_json":
                    str(inventory_path),
            },
            limitations=[
                (
                    "This pass inventories database schema "
                    "and row counts. Application-specific "
                    "record interpretation is performed only "
                    "when a supported schema is identified."
                )
            ],
            parser_name="forensic_batch_adapter",
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=path.suffix.lower(),
            evidence_class="app_db",
            evidence_format="SQLITE_DB",
            status="failed",
            status_reason=(
                "SQLite database examination failed."
            ),
            integrity=integrity,
            parser_name="forensic_batch_adapter",
            error=str(exc),
        )


# =========================================================
# ZIP ACQUISITION
# =========================================================

def _unsafe_zip_name(name):
    name = name.replace("\\", "/")
    value = PurePosixPath(name)

    return (
        value.is_absolute()
        or ".." in value.parts
    )


def process_zip_container(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    path = Path(evidence_path)
    integrity = _hash_file(path)

    if not zipfile.is_zipfile(path):
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=path.suffix.lower(),
            evidence_class="container",
            evidence_format="ZIP_ACQUISITION",
            status="failed",
            status_reason="ZIP validation failed.",
            integrity=integrity,
            checks={
                "check_zip_valid": False,
            },
            parser_name="forensic_batch_adapter",
        )

    try:
        with zipfile.ZipFile(
            path,
            "r",
        ) as archive:

            members = archive.infolist()

            files = [
                member
                for member in members
                if not member.is_dir()
            ]

            directories = [
                member
                for member in members
                if member.is_dir()
            ]

            unsafe = [
                member.filename
                for member in members
                if _unsafe_zip_name(
                    member.filename
                )
            ]

            encrypted = [
                member.filename
                for member in members
                if member.flag_bits & 0x1
            ]

            extension_counts = {}

            for member in files:
                extension = (
                    Path(member.filename)
                    .suffix
                    .lower()
                )

                if not extension:
                    extension = "[none]"

                extension_counts[extension] = (
                    extension_counts.get(
                        extension,
                        0,
                    )
                    + 1
                )

            supported_extensions = {
                ".txt",
                ".csv",
                ".jpg",
                ".jpeg",
                ".db",
                ".sqlite",
                ".sqlite3",
                ".dat",
                ".e01",
                ".ex01",
                ".001",
                ".zip",
            }

            supported_children = [
                member.filename
                for member in files
                if (
                    Path(member.filename)
                    .suffix
                    .lower()
                    in supported_extensions
                )
            ]

            analysis_dir = (
                Path(case_dir)
                / "analysis"
                / evidence_id
            )

            analysis_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            inventory_path = (
                analysis_dir
                / "zip_inventory.json"
            )

            inventory_path.write_text(
                json.dumps(
                    {
                        "members": [
                            {
                                "name":
                                    member.filename,

                                "compressed_size":
                                    member.compress_size,

                                "size":
                                    member.file_size,

                                "encrypted":
                                    bool(
                                        member.flag_bits
                                        & 0x1
                                    ),
                            }
                            for member in members
                        ],
                        "extension_counts":
                            extension_counts,

                        "unsafe_paths":
                            unsafe,

                        "supported_children":
                            supported_children,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        warnings = []

        if unsafe:
            warnings.append(
                (
                    f"{len(unsafe)} archive member "
                    "path(s) were unsafe. "
                    "Extraction was not attempted."
                )
            )

        if encrypted:
            warnings.append(
                (
                    f"{len(encrypted)} encrypted "
                    "archive member(s) were found."
                )
            )

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=path.suffix.lower(),
            evidence_class="container",
            evidence_format="ZIP_ACQUISITION",
            status="recovered",
            status_reason=(
                "ZIP acquisition validated and "
                "inventoried without extraction."
            ),
            integrity=integrity,
            capabilities=[
                "archive_metadata",
                "container_inventory",
            ],
            extracted={
                "member_count":
                    len(members),

                "file_count":
                    len(files),

                "directory_count":
                    len(directories),

                "compressed_bytes":
                    sum(
                        member.compress_size
                        for member in files
                    ),

                "uncompressed_bytes":
                    sum(
                        member.file_size
                        for member in files
                    ),

                "encrypted_member_count":
                    len(encrypted),

                "unsafe_path_count":
                    len(unsafe),

                "supported_child_count":
                    len(supported_children),

                "extension_counts":
                    json.dumps(
                        extension_counts,
                        sort_keys=True,
                    ),
            },
            checks={
                "check_zip_valid":
                    True,

                "check_no_unsafe_paths":
                    len(unsafe) == 0,
            },
            artifacts={
                "archive_inventory_json":
                    str(inventory_path),
            },
            warnings=warnings,
            limitations=[
                (
                    "Container-level findings describe the ZIP "
                    "structure only. Supported child content is "
                    "examined under separately promoted evidence IDs."
                )
            ],
            parser_name="forensic_batch_adapter",
        )

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=path.suffix.lower(),
            evidence_class="container",
            evidence_format="ZIP_ACQUISITION",
            status="failed",
            status_reason=(
                "ZIP acquisition examination failed."
            ),
            integrity=integrity,
            parser_name="forensic_batch_adapter",
            error=str(exc),
        )


# =========================================================
# E01 / EX01 / RAW 001
# =========================================================

def _scan_tsk_image(image):
    import pytsk3

    partitions = []
    filesystems = []

    try:
        volume = pytsk3.Volume_Info(
            image
        )

        block_size = (
            getattr(
                volume.info,
                "block_size",
                512,
            )
            or 512
        )

        for partition in volume:

            description = (
                partition.desc.decode(
                    errors="replace"
                )
                if isinstance(
                    partition.desc,
                    bytes,
                )
                else str(
                    partition.desc
                )
            )

            partitions.append(
                {
                    "address":
                        int(
                            partition.addr
                        ),

                    "start_sector":
                        int(
                            partition.start
                        ),

                    "sector_count":
                        int(
                            partition.len
                        ),

                    "description":
                        description.strip(),
                }
            )

            if int(
                partition.len
            ) <= 0:
                continue

            try:
                offset = (
                    int(partition.start)
                    * int(block_size)
                )

                filesystem = (
                    pytsk3.FS_Info(
                        image,
                        offset=offset,
                    )
                )

                filesystems.append(
                    {
                        "partition_address":
                            int(
                                partition.addr
                            ),

                        "offset_bytes":
                            offset,

                        "filesystem_type":
                            str(
                                filesystem.info.ftype
                            ),

                        "block_size":
                            int(
                                filesystem.info.block_size
                            ),
                    }
                )

            except Exception:
                pass

    except Exception:

        # Some images contain a filesystem directly
        # without a partition table.
        try:
            filesystem = (
                pytsk3.FS_Info(
                    image
                )
            )

            filesystems.append(
                {
                    "partition_address":
                        None,

                    "offset_bytes":
                        0,

                    "filesystem_type":
                        str(
                            filesystem.info.ftype
                        ),

                    "block_size":
                        int(
                            filesystem.info.block_size
                        ),
                }
            )

        except Exception:
            pass

    return (
        partitions,
        filesystems,
    )


def process_forensic_image(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    path = Path(evidence_path)

    integrity = _hash_file(
        path
    )

    extension = (
        path.suffix.lower()
    )

    evidence_format = (
        "EWF_E01"
        if extension
        in {".e01", ".ex01"}
        else "RAW_001"
    )

    ewf_handle = None

    try:
        import pytsk3

        segment_count = 1
        header_values = {}
        media_size = (
            path.stat().st_size
        )

        if extension in {
            ".e01",
            ".ex01",
        }:

            import pyewf

            segments = list(
                pyewf.glob(
                    str(path)
                )
            )

            if not segments:
                segments = [
                    str(path)
                ]

            ewf_handle = (
                pyewf.handle()
            )

            ewf_handle.open(
                segments
            )

            media_size = int(
                ewf_handle.get_media_size()
            )

            segment_count = len(
                segments
            )

            try:
                header_values = dict(
                    ewf_handle.get_header_values()
                )

            except Exception:
                header_values = {}

            class EWFImgInfo(
                pytsk3.Img_Info
            ):
                def __init__(
                    self,
                    handle,
                ):
                    self._handle = handle

                    super().__init__(
                        url="",
                        type=(
                            pytsk3
                            .TSK_IMG_TYPE_EXTERNAL
                        ),
                    )

                def read(
                    self,
                    offset,
                    size,
                ):
                    self._handle.seek(
                        offset
                    )

                    return self._handle.read(
                        size
                    )

                def get_size(self):
                    return (
                        self._handle
                        .get_media_size()
                    )

            image = EWFImgInfo(
                ewf_handle
            )

        else:

            image = pytsk3.Img_Info(
                url=str(path)
            )

        (
            partitions,
            filesystems,
        ) = _scan_tsk_image(
            image
        )

        analysis_dir = (
            Path(case_dir)
            / "analysis"
            / evidence_id
        )

        analysis_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        inventory_path = (
            analysis_dir
            / "forensic_image_inventory.json"
        )

        inventory_path.write_text(
            json.dumps(
                {
                    "format":
                        evidence_format,

                    "media_size_bytes":
                        media_size,

                    "segment_count":
                        segment_count,

                    "headers":
                        header_values,

                    "partitions":
                        partitions,

                    "filesystems":
                        filesystems,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        capabilities = [
            "forensic_image",
            "acquisition_metadata",
        ]

        if partitions:
            capabilities.append(
                "partition_inventory"
            )

        if filesystems:
            capabilities.append(
                "filesystem_metadata"
            )

        limitations = []

        if not filesystems:
            limitations.append(
                (
                    "No filesystem was identified "
                    "during this pass. The image may "
                    "require a different offset or "
                    "deeper forensic parsing."
                )
            )

        if (
            extension
            in {".e01", ".ex01"}
            and segment_count > 1
        ):
            limitations.append(
                (
                    "The SHA-256 value recorded by "
                    "DroneTrace applies to the supplied "
                    "segment file, while the EWF media "
                    "may span multiple segments."
                )
            )

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=extension,
            evidence_class="forensic_image",
            evidence_format=evidence_format,
            status="recovered",
            status_reason=(
                "Forensic image opened and "
                "acquisition structure inventoried."
            ),
            integrity=integrity,
            capabilities=capabilities,
            extracted={
                "media_size_bytes":
                    media_size,

                "segment_count":
                    segment_count,

                "partition_count":
                    len(partitions),

                "filesystem_count":
                    len(filesystems),

                "filesystem_detected":
                    bool(filesystems),

                "header_values":
                    json.dumps(
                        header_values,
                        default=str,
                    ),
            },
            checks={
                "check_forensic_image_opened":
                    True,
            },
            artifacts={
                "forensic_image_inventory_json":
                    str(inventory_path),
            },
            limitations=limitations,
            parser_name="forensic_batch_adapter",
        )

    except Exception as exc:

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=path.name,
            extension=extension,
            evidence_class="forensic_image",
            evidence_format=evidence_format,
            status="failed",
            status_reason=(
                "Forensic image examination failed."
            ),
            integrity=integrity,
            parser_name="forensic_batch_adapter",
            error=str(exc),
        )

    finally:

        if ewf_handle is not None:
            try:
                ewf_handle.close()
            except Exception:
                pass
