from pathlib import Path, PurePosixPath
import hashlib
import json
import sqlite3
import zipfile

from core.examination_schema import EvidenceAnalysis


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



def _inventory_tsk_filesystem(image, filesystems, limit=100000):
    import pytsk3

    rows = []
    errors = []
    truncated = False
    fields = (
        "path", "type", "inode", "size_bytes",
        "created_time", "modified_time", "accessed_time",
        "deleted", "filesystem_offset",
    )

    for fs_info in filesystems:
        offset = int(fs_info["offset_bytes"])
        try:
            fs = pytsk3.FS_Info(image, offset=offset)
        except Exception as exc:
            errors.append({"offset": offset, "error": str(exc)})
            continue

        visited = set()
        stack = [("/", None, 0)]

        while stack:
            path, inode, depth = stack.pop()

            if len(rows) >= limit:
                truncated = True
                break
            if depth > 64:
                errors.append({"path": path, "error": "Depth limit"})
                continue

            try:
                directory = (
                    fs.open_dir(path="/")
                    if inode is None
                    else fs.open_dir(inode=inode)
                )
            except Exception as exc:
                errors.append({"path": path, "error": str(exc)})
                continue

            for entry in directory:
                if len(rows) >= limit:
                    truncated = True
                    break
                try:
                    info = entry.info
                    if info.name is None:
                        continue

                    raw = info.name.name
                    name = (
                        raw.decode("utf-8", "replace")
                        if isinstance(raw, bytes)
                        else str(raw)
                    )
                    if name in (".", ".."):
                        continue

                    meta = info.meta
                    inode_num = int(meta.addr) if meta else None
                    is_dir = (
                        meta is not None
                        and meta.type == pytsk3.TSK_FS_META_TYPE_DIR
                    )
                    deleted = bool(
                        info.name.flags & pytsk3.TSK_FS_NAME_FLAG_UNALLOC
                    )
                    full_path = path.rstrip("/") + "/" + name

                    rows.append({
                        "path": full_path,
                        "type": "directory" if is_dir else "file",
                        "inode": inode_num,
                        "size_bytes": int(meta.size) if meta else None,
                        "created_time": int(meta.crtime) if meta else None,
                        "modified_time": int(meta.mtime) if meta else None,
                        "accessed_time": int(meta.atime) if meta else None,
                        "deleted": deleted,
                        "filesystem_offset": offset,
                    })

                    if (
                        is_dir and not deleted
                        and inode_num is not None
                        and (offset, inode_num) not in visited
                    ):
                        visited.add((offset, inode_num))
                        stack.append((full_path, inode_num, depth + 1))

                except Exception as exc:
                    errors.append({"path": path, "error": str(exc)})

    return rows, errors, truncated, fields




def _extract_tsk_artifacts(
    image, inventory_rows, output_dir,
    max_file_bytes=1024 * 1024 * 1024,
    max_total_bytes=4 * 1024 * 1024 * 1024,
):
    """Read-only forensic image extraction with output hashing."""
    import hashlib
    import pytsk3

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    total_written = 0
    fs_cache = {}

    for index, record in enumerate(inventory_rows):
        if record["type"] != "file":
            continue

        result = {
            "source_path": record["path"],
            "filesystem_offset": record["filesystem_offset"],
            "inode": record["inode"],
            "size_bytes": record["size_bytes"],
            "status": "skipped",
        }

        if record.get("deleted"):
            result["reason"] = "Deleted entry: recovery not attempted"
            results.append(result)
            continue

        size = record.get("size_bytes")
        inode = record.get("inode")

        if size is None or inode is None or size < 0:
            result["reason"] = "Missing valid file metadata"
            results.append(result)
            continue

        if size > max_file_bytes:
            result["reason"] = "File exceeds extraction limit"
            results.append(result)
            continue

        if total_written + size > max_total_bytes:
            result["reason"] = "Total extraction limit reached"
            results.append(result)
            continue

        offset = int(record["filesystem_offset"])

        try:
            if offset not in fs_cache:
                fs_cache[offset] = pytsk3.FS_Info(
                    image, offset=offset
                )

            fs = fs_cache[offset]
            source = fs.open_meta(inode=int(inode))

            # Generated names avoid path traversal and collisions.
            suffix = Path(record["path"]).suffix.lower()
            if not suffix or len(suffix) > 12:
                suffix = ".bin"

            destination = (
                output_dir / f"artifact_{index:06d}{suffix}"
            )

            digest = hashlib.sha256()
            written = 0

            with destination.open("xb") as out:
                while written < size:
                    chunk = source.read_random(
                        written, min(1024 * 1024, size - written)
                    )
                    if not chunk:
                        raise IOError("Unexpected end of file")

                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)

            total_written += written

            result.update({
                "status": "extracted",
                "output_path": str(destination),
                "bytes_written": written,
                "sha256": digest.hexdigest(),
            })

        except Exception as exc:
            result["status"] = "failed"
            result["reason"] = str(exc)

            if "destination" in locals():
                try:
                    destination.unlink(missing_ok=True)
                except Exception:
                    pass

        results.append(result)

    return results



def _examine_extracted_children(extraction_results, case_dir, evidence_id):
    """Examine extracted allocated files; never interpret missing logs as clean."""
    from collections import Counter
    from parsers.dji_dat_native_adapter import process_dji_dat
    from parsers.jpeg_exif_adapter import process_jpeg_exif

    supported = {
        ".dat": process_dji_dat,
        ".jpg": process_jpeg_exif,
        ".jpeg": process_jpeg_exif,
        ".db": process_sqlite_db,
        ".sqlite": process_sqlite_db,
        ".sqlite3": process_sqlite_db,
    }
    media_extensions = {".dng", ".mp4", ".mov", ".srt"}
    records = []
    counts = Counter()
    for index, item in enumerate(extraction_results):
        source_path = item.get("source_path", "")
        suffix = Path(source_path).suffix.lower()
        record = {
            "source_path": source_path,
            "filesystem_offset": item.get("filesystem_offset"),
            "inode": item.get("inode"),
            "extraction_status": item.get("status"),
            "extraction_sha256": item.get("sha256"),
            "extraction_output_path": item.get("output_path"),
            "artifact_type": suffix or "[none]",
            "analysis_status": "not_attempted",
        }
        if item.get("status") != "extracted":
            record["analysis_status"] = "not_extracted"
            record["reason"] = item.get("reason", "Extraction not completed")
        elif (
            suffix == ".dat"
            and source_path.replace(chr(92), "/").lower()
            == "/system volume information/wpsettings.dat"
        ):
            record["analysis_status"] = "inventoried_only"
            record["reason"] = (
                "Windows system artifact identified by filesystem "
                "context; DJI telemetry decoding not applicable."
            )

        elif suffix in supported:
            path = Path(item["output_path"])
            try:
                # Verify the derived file against the extraction manifest.
                actual = _hash_file(path)
                if (actual["sha256"] != item.get("sha256") or
                        actual["size_bytes"] != item.get("bytes_written")):
                    raise ValueError("Extracted artifact integrity mismatch")
                child_id = f"{evidence_id}_A{index:06d}"
                child_case = Path(case_dir) / "child_examinations" / child_id
                child = supported[suffix](path, child_case, child_id)
                record.update({
                    "child_evidence_id": child_id,
                    "analysis_status": "analyzed" if child.status == "recovered" else "failed",
                    "parser": child.parser_name,
                    "parser_status": child.status,
                    "status_reason": child.status_reason,
                    "error": child.error,
                    "capabilities": child.capabilities,
                    "artifacts": child.artifacts,
                    "limitations": child.limitations,
                    "checks": child.checks,
                    "analysis": child.to_dict(),
                })
            except Exception as exc:
                record["analysis_status"] = "failed"
                record["error"] = str(exc)
        elif suffix in media_extensions:
            record["analysis_status"] = "inventoried_only"
            record["reason"] = "Dedicated metadata/telemetry parser not connected"
        else:
            record["analysis_status"] = "inventoried_only"
            record["reason"] = "No automatic child analyzer for this format"
        counts[record["analysis_status"]] += 1
        records.append(record)
    return records, dict(counts)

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


        # Read-only file and directory inventory.
        import csv

        file_rows, inventory_errors, inventory_truncated, fields = (
            _inventory_tsk_filesystem(image, filesystems)
        )

        file_inventory_path = (
            analysis_dir / "filesystem_inventory.csv"
        )
        with file_inventory_path.open(
            "w", newline="", encoding="utf-8"
        ) as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(file_rows)

        file_inventory_summary_path = (
            analysis_dir / "filesystem_inventory_summary.json"
        )
        file_inventory_summary_path.write_text(
            json.dumps({
                "entries": len(file_rows),
                "files": sum(r["type"] == "file" for r in file_rows),
                "directories": sum(
                    r["type"] == "directory" for r in file_rows
                ),
                "truncated": inventory_truncated,
                "errors": inventory_errors[:100],
                "total_errors": len(inventory_errors),
            }, indent=2),
            encoding="utf-8",
        )


        # Extract accessible files into the case workspace.
        extraction_dir = analysis_dir / "extracted_artifacts"

        extraction_results = _extract_tsk_artifacts(
            image, file_rows, extraction_dir
        )

        extraction_manifest_path = (
            analysis_dir / "artifact_extraction_manifest.json"
        )

        extraction_manifest_path.write_text(
            json.dumps(extraction_results, indent=2),
            encoding="utf-8",
        )

        extracted_count = sum(
            r["status"] == "extracted"
            for r in extraction_results
        )

        # Analyze supported children in isolated workspaces; preserve
        # original image paths and hashes in the child manifest.
        child_records, child_counts = _examine_extracted_children(
            extraction_results, Path(case_dir), evidence_id
        )
        child_manifest_path = analysis_dir / "child_examination_manifest.json"
        child_manifest_path.write_text(
            json.dumps({
                "source_image": path.name,
                "source_image_sha256": integrity["sha256"],
                "counts": child_counts,
                "children": child_records,
            }, indent=2, default=str),
            encoding="utf-8",
        )

        # Analyze supported DJI internal-memory logs.
        from parsers.dji_internal_log_analyzer import analyze_dji_logs

        dji_log_paths = {}
        for result in extraction_results:
            if result["status"] != "extracted":
                continue
            original_name = Path(result["source_path"]).name.upper()
            if original_name in {"PARAM.LOG", "USER.LOG"}:
                dji_log_paths[original_name] = result["output_path"]

        dji_findings = analyze_dji_logs(dji_log_paths)

        dji_findings_path = (
            analysis_dir / "dji_internal_log_findings.json"
        )
        dji_findings_path.write_text(
            json.dumps(dji_findings, indent=2),
            encoding="utf-8",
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
        if file_rows:
            capabilities.append("filesystem_file_inventory")


        if partitions:
            capabilities.append(
                "partition_inventory"
            )

        if filesystems:
            capabilities.append(
                "filesystem_metadata"
            )

        limitations = []
        limitations.append(
            "Child examination is limited to extracted allocated files; "
            "no deleted-file recovery or carving is performed."
        )
        if child_counts.get("failed", 0):
            limitations.append(
                f"{child_counts['failed']} extracted child artifact(s) "
                "failed examination; see child examination manifest."
            )
        if child_counts.get("inventoried_only", 0):
            limitations.append(
                f"{child_counts['inventoried_only']} extracted artifact(s) "
                "were inventoried but not analyzed."
            )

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
                    "AVERA applies to the supplied "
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
                "filesystem_entry_count": len(file_rows),
                "extracted_artifact_count": extracted_count,
                "child_analysis_counts": child_counts,
                "dji_internal_log_finding_count":
                    dji_findings["finding_count"],


                "filesystem_file_count": sum(
                    r["type"] == "file" for r in file_rows
                ),
                "filesystem_directory_count": sum(
                    r["type"] == "directory" for r in file_rows
                ),
                "filesystem_inventory_truncated": inventory_truncated,
                "filesystem_inventory_error_count": len(inventory_errors),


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
                "filesystem_inventory_csv": str(file_inventory_path),
                "artifact_extraction_manifest_json":
                    str(extraction_manifest_path),
                "child_examination_manifest_json":
                    str(child_manifest_path),
                "dji_internal_log_findings_json":
                    str(dji_findings_path),


                "filesystem_inventory_summary_json":
                    str(file_inventory_summary_path),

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
