from pathlib import Path
import hashlib
import json

from PIL import Image, ExifTags

from core.examination_schema import EvidenceAnalysis


def _hash_file(path: Path):
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return {
        "sha256": sha256.hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def _clean_text(value):
    if value is None:
        return None

    if isinstance(value, bytes):
        try:
            return value.decode(
                "utf-8",
                errors="replace",
            ).strip("\x00")
        except Exception:
            return value.hex()

    return str(value).strip()


def _ratio_to_float(value):
    if value is None:
        return None

    try:
        if hasattr(value, "numerator"):
            denominator = value.denominator

            if denominator == 0:
                return None

            return (
                float(value.numerator)
                / float(denominator)
            )

        return float(value)

    except Exception:
        return None


def _gps_decimal(values, ref):
    if not values or len(values) < 3:
        return None

    degrees = _ratio_to_float(
        values[0]
    )

    minutes = _ratio_to_float(
        values[1]
    )

    seconds = _ratio_to_float(
        values[2]
    )

    if None in (
        degrees,
        minutes,
        seconds,
    ):
        return None

    decimal = (
        degrees
        + minutes / 60.0
        + seconds / 3600.0
    )

    ref = _clean_text(
        ref
    )

    if ref:
        ref = ref.upper()

        if ref in {
            "S",
            "W",
        }:
            decimal *= -1

    return decimal


def _read_exif_fields(exif):
    fields = {}

    # Standard top-level EXIF tags.
    for tag_id, value in exif.items():

        name = ExifTags.TAGS.get(
            tag_id,
            str(tag_id),
        )

        fields[name] = value

    # Some cameras place DateTimeOriginal,
    # OffsetTimeOriginal, etc. in the nested EXIF IFD.
    try:
        exif_ifd = exif.get_ifd(
            34665
        )

        for tag_id, value in (
            exif_ifd.items()
        ):

            name = ExifTags.TAGS.get(
                tag_id,
                str(tag_id),
            )

            fields[name] = value

    except Exception:
        pass

    return fields


def _read_gps(exif):
    gps_raw = None

    try:
        gps_raw = exif.get_ifd(
            34853
        )
    except Exception:
        gps_raw = None

    if not gps_raw:
        try:
            gps_raw = exif.get(
                34853
            )
        except Exception:
            gps_raw = None

    if not gps_raw:
        return {}

    if hasattr(
        gps_raw,
        "items",
    ):
        return {
            ExifTags.GPSTAGS.get(
                key,
                str(key),
            ): value
            for key, value
            in gps_raw.items()
        }

    return {}


def process_jpeg_exif(
    evidence_path,
    case_dir,
    evidence_id="E001",
):
    evidence_path = Path(
        evidence_path
    )

    case_dir = Path(
        case_dir
    )

    integrity = _hash_file(
        evidence_path
    )

    # -------------------------------------------------
    # VALIDATE JPEG CONTENT
    # -------------------------------------------------

    try:

        with Image.open(
            evidence_path
        ) as verify_image:

            detected_format = (
                verify_image.format
            )

            if detected_format not in {"JPEG", "MPO"}:

                return EvidenceAnalysis(
                    evidence_id=evidence_id,
                    source_file=evidence_path.name,
                    extension=evidence_path.suffix.lower(),
                    evidence_class="image",
                    evidence_format="JPEG_EXIF",
                    status="failed",
                    status_reason=(
                        "File extension indicates JPEG, "
                        f"but detected image format was "
                        f"{detected_format or 'unknown'}."
                    ),
                    integrity=integrity,
                    checks={
                        "check_jpeg_valid": False,
                    },
                    parser_name="jpeg_exif_adapter",
                )

            verify_image.verify()

    except Exception as exc:

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="image",
            evidence_format="JPEG_EXIF",
            status="failed",
            status_reason=(
                "JPEG validation failed."
            ),
            integrity=integrity,
            checks={
                "check_jpeg_valid": False,
            },
            parser_name="jpeg_exif_adapter",
            error=str(exc),
        )

    # -------------------------------------------------
    # EXTRACT IMAGE + EXIF METADATA
    # -------------------------------------------------

    try:

        with Image.open(
            evidence_path
        ) as image:

            width, height = (
                image.size
            )

            extracted = {
                "width_px":
                    int(width),

                "height_px":
                    int(height),

                "image_mode":
                    image.mode,

                "detected_image_format":
                    image.format,
            }

            capabilities = [
                "image_metadata",
                "dimensions",
            ]

            warnings = []
            limitations = []

            if image.format == "MPO":
                image.seek(0)
                image.load()
                extracted["image_frame_count"] = int(image.n_frames)
                extracted["metadata_frame_index"] = 0
                limitations.append(
                    "MPO container detected. Metadata examination "
                    "is limited to the primary image; additional "
                    "frames are not independently examined."
                )

            exif = image.getexif()

            exif_present = bool(
                exif
            )

            extracted[
                "exif_present"
            ] = exif_present

            extracted[
                "exif_tag_count"
            ] = (
                len(exif)
                if exif
                else 0
            )

            if exif_present:

                capabilities.append(
                    "exif"
                )

                fields = (
                    _read_exif_fields(
                        exif
                    )
                )

                selected = {
                    "camera_make":
                        _clean_text(
                            fields.get(
                                "Make"
                            )
                        ),

                    "camera_model":
                        _clean_text(
                            fields.get(
                                "Model"
                            )
                        ),

                    "software":
                        _clean_text(
                            fields.get(
                                "Software"
                            )
                        ),

                    "orientation":
                        fields.get(
                            "Orientation"
                        ),

                    "datetime_original":
                        _clean_text(
                            fields.get(
                                "DateTimeOriginal"
                            )
                        ),

                    "datetime_digitized":
                        _clean_text(
                            fields.get(
                                "DateTimeDigitized"
                            )
                        ),

                    "datetime_modified":
                        _clean_text(
                            fields.get(
                                "DateTime"
                            )
                        ),

                    "offset_time_original":
                        _clean_text(
                            fields.get(
                                "OffsetTimeOriginal"
                            )
                        ),

                    "focal_length_mm":
                        _ratio_to_float(
                            fields.get(
                                "FocalLength"
                            )
                        ),
                }

                for key, value in (
                    selected.items()
                ):
                    if value is not None:
                        extracted[
                            key
                        ] = value

                if (
                    extracted.get(
                        "camera_make"
                    )
                    or extracted.get(
                        "camera_model"
                    )
                ):
                    capabilities.append(
                        "device_metadata"
                    )

                capture_time = (
                    extracted.get(
                        "datetime_original"
                    )
                    or extracted.get(
                        "datetime_digitized"
                    )
                    or extracted.get(
                        "datetime_modified"
                    )
                )

                if capture_time:

                    extracted[
                        "capture_time_raw"
                    ] = capture_time

                    capabilities.append(
                        "capture_time"
                    )

                    if not extracted.get(
                        "offset_time_original"
                    ):
                        limitations.append(
                            "Capture time was recovered, "
                            "but no EXIF UTC offset was available; "
                            "the timestamp must not be treated as "
                            "an absolute UTC time."
                        )

                # -------------------------------------
                # GPS EXIF
                # -------------------------------------

                gps = _read_gps(
                    exif
                )

                latitude = (
                    _gps_decimal(
                        gps.get(
                            "GPSLatitude"
                        ),
                        gps.get(
                            "GPSLatitudeRef"
                        ),
                    )
                )

                longitude = (
                    _gps_decimal(
                        gps.get(
                            "GPSLongitude"
                        ),
                        gps.get(
                            "GPSLongitudeRef"
                        ),
                    )
                )

                if (
                    latitude is not None
                    and longitude is not None
                ):

                    extracted[
                        "gps_present"
                    ] = True

                    extracted[
                        "latitude"
                    ] = latitude

                    extracted[
                        "longitude"
                    ] = longitude

                    capabilities.append(
                        "gps"
                    )

                else:

                    extracted[
                        "gps_present"
                    ] = False

                    limitations.append(
                        "No usable GPS coordinates were "
                        "recovered from the JPEG EXIF metadata."
                    )

                altitude = (
                    _ratio_to_float(
                        gps.get(
                            "GPSAltitude"
                        )
                    )
                )

                if altitude is not None:

                    altitude_ref = (
                        gps.get(
                            "GPSAltitudeRef"
                        )
                    )

                    negative_altitude = False

                    if isinstance(
                        altitude_ref,
                        bytes,
                    ):
                        negative_altitude = (
                            altitude_ref[:1]
                            == b"\x01"
                        )

                    elif altitude_ref == 1:
                        negative_altitude = True

                    if negative_altitude:
                        altitude *= -1

                    extracted[
                        "gps_altitude_m"
                    ] = altitude

                    capabilities.append(
                        "altitude"
                    )

            else:

                extracted[
                    "gps_present"
                ] = False

                limitations.append(
                    "No EXIF metadata was embedded in "
                    "the recovered JPEG."
                )

        # -------------------------------------------------
        # SAVE NORMALIZED METADATA
        # -------------------------------------------------

        analysis_dir = (
            case_dir
            / "analysis"
            / evidence_id
        )

        analysis_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        metadata_path = (
            analysis_dir
            / "jpeg_metadata.json"
        )

        metadata_payload = {
            "evidence_id":
                evidence_id,

            "source_file":
                evidence_path.name,

            "integrity":
                integrity,

            "extracted":
                extracted,

            "capabilities":
                sorted(
                    set(
                        capabilities
                    )
                ),

            "limitations":
                limitations,
        }

        metadata_path.write_text(
            json.dumps(
                metadata_payload,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="image",
            evidence_format="JPEG_EXIF",
            status="recovered",
            status_reason=(
                "Supported JPEG-family image validated and available "
                "metadata extracted."
            ),
            integrity=integrity,
            capabilities=sorted(
                set(
                    capabilities
                )
            ),
            extracted=extracted,
            checks={
                "check_jpeg_valid": True,
            },
            artifacts={
                "metadata_json":
                    str(
                        metadata_path
                    ),
            },
            warnings=warnings,
            limitations=limitations,
            parser_name="jpeg_exif_adapter",
        )

    except Exception as exc:

        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=evidence_path.suffix.lower(),
            evidence_class="image",
            evidence_format="JPEG_EXIF",
            status="failed",
            status_reason=(
                "JPEG metadata extraction failed."
            ),
            integrity=integrity,
            checks={
                "check_jpeg_valid": True,
            },
            parser_name="jpeg_exif_adapter",
            error=str(exc),
        )
