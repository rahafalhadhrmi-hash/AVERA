from datetime import datetime
from math import (
    atan2,
    cos,
    radians,
    sin,
    sqrt,
)

from core.examination_schema import CorrelationFinding


GPS_NEAR_TOLERANCE_M = 100.0

# S9 telemetry-to-telemetry spatial consistency thresholds.
# These are experiment comparison thresholds, not claims about
# maximum UAV operating range.
TELEMETRY_CLUSTER_TOLERANCE_M = 1000.0
TELEMETRY_CONFLICT_DISTANCE_M = 10000.0
TELEMETRY_MIN_VALID_GPS_ROWS = 3


def _as_dict(item):
    if hasattr(item, "to_dict"):
        return item.to_dict()

    if isinstance(item, dict):
        return item

    raise TypeError(
        "Evidence item must be EvidenceAnalysis or dict."
    )


def _haversine_m(
    lat1,
    lon1,
    lat2,
    lon2,
):
    earth_radius_m = 6371000.0

    p1 = radians(float(lat1))
    p2 = radians(float(lat2))

    dlat = radians(
        float(lat2) - float(lat1)
    )

    dlon = radians(
        float(lon2) - float(lon1)
    )

    a = (
        sin(dlat / 2) ** 2
        + cos(p1)
        * cos(p2)
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(
        sqrt(a),
        sqrt(1 - a),
    )

    return earth_radius_m * c


def _distance_to_bbox_m(
    latitude,
    longitude,
    lat_min,
    lat_max,
    lon_min,
    lon_max,
):
    latitude = float(latitude)
    longitude = float(longitude)

    lat_min = float(lat_min)
    lat_max = float(lat_max)
    lon_min = float(lon_min)
    lon_max = float(lon_max)

    nearest_lat = min(
        max(latitude, lat_min),
        lat_max,
    )

    nearest_lon = min(
        max(longitude, lon_min),
        lon_max,
    )

    return _haversine_m(
        latitude,
        longitude,
        nearest_lat,
        nearest_lon,
    )


def _parse_exif_time(
    raw_value,
    offset_value,
):
    if not raw_value:
        return None

    value = str(raw_value).strip()

    parsed = None

    for fmt in [
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ]:
        try:
            parsed = datetime.strptime(
                value,
                fmt,
            )
            break
        except ValueError:
            continue

    if parsed is None:
        return None

    if not offset_value:
        return {
            "datetime": parsed,
            "timezone_aware": False,
        }

    offset = str(
        offset_value
    ).strip()

    try:
        sign = (
            -1
            if offset.startswith("-")
            else 1
        )

        clean = offset.lstrip("+-")

        hours, minutes = (
            clean.split(":")
        )

        total_minutes = sign * (
            int(hours) * 60
            + int(minutes)
        )

        from datetime import (
            timedelta,
            timezone,
        )

        tz = timezone(
            timedelta(
                minutes=total_minutes
            )
        )

        return {
            "datetime":
                parsed.replace(
                    tzinfo=tz
                ),

            "timezone_aware":
                True,
        }

    except Exception:
        return {
            "datetime": parsed,
            "timezone_aware": False,
        }


def correlate_telemetry_image(
    telemetry,
    image,
):
    telemetry = _as_dict(
        telemetry
    )

    image = _as_dict(
        image
    )

    telemetry_id = str(
        telemetry.get(
            "evidence_id",
            "TELEMETRY",
        )
    )

    image_id = str(
        image.get(
            "evidence_id",
            "IMAGE",
        )
    )

    telemetry_extracted = (
        telemetry.get(
            "extracted",
            {},
        )
        or {}
    )

    image_extracted = (
        image.get(
            "extracted",
            {},
        )
        or {}
    )

    findings = []

    # ==================================================
    # SPATIAL / GPS CORRELATION
    # ==================================================

    telemetry_gps_fields = [
        "latitude_min",
        "latitude_max",
        "longitude_min",
        "longitude_max",
    ]

    image_gps_fields = [
        "latitude",
        "longitude",
    ]

    telemetry_gps_ready = all(
        telemetry_extracted.get(
            field
        ) is not None
        for field in telemetry_gps_fields
    )

    image_gps_ready = all(
        image_extracted.get(
            field
        ) is not None
        for field in image_gps_fields
    )

    gps_citations = []

    if telemetry_gps_ready:
        gps_citations.extend(
            [
                f"[{telemetry_id}::latitude_min]",
                f"[{telemetry_id}::latitude_max]",
                f"[{telemetry_id}::longitude_min]",
                f"[{telemetry_id}::longitude_max]",
            ]
        )

    if image_gps_ready:
        gps_citations.extend(
            [
                f"[{image_id}::latitude]",
                f"[{image_id}::longitude]",
            ]
        )

    if (
        telemetry_gps_ready
        and image_gps_ready
    ):
        distance_m = (
            _distance_to_bbox_m(
                image_extracted[
                    "latitude"
                ],
                image_extracted[
                    "longitude"
                ],
                telemetry_extracted[
                    "latitude_min"
                ],
                telemetry_extracted[
                    "latitude_max"
                ],
                telemetry_extracted[
                    "longitude_min"
                ],
                telemetry_extracted[
                    "longitude_max"
                ],
            )
        )

        inside_or_near = (
            distance_m
            <= GPS_NEAR_TOLERANCE_M
        )

        gps_status = (
            "SUPPORTED"
            if inside_or_near
            else "CONFLICTING"
        )

        if inside_or_near:
            gps_summary = (
                "The JPEG GPS position is spatially "
                "consistent with the recovered telemetry "
                "flight envelope."
            )

        else:
            gps_summary = (
                "The JPEG GPS position falls outside the "
                "recovered telemetry flight envelope and "
                "beyond the configured spatial tolerance."
            )

        findings.append(
            CorrelationFinding(
                finding_id=(
                    f"CORR_GPS_"
                    f"{telemetry_id}_"
                    f"{image_id}"
                ),

                evidence_ids=[
                    telemetry_id,
                    image_id,
                ],

                status=gps_status,

                summary=gps_summary,

                values={
                    "image_latitude":
                        float(
                            image_extracted[
                                "latitude"
                            ]
                        ),

                    "image_longitude":
                        float(
                            image_extracted[
                                "longitude"
                            ]
                        ),

                    "telemetry_latitude_min":
                        float(
                            telemetry_extracted[
                                "latitude_min"
                            ]
                        ),

                    "telemetry_latitude_max":
                        float(
                            telemetry_extracted[
                                "latitude_max"
                            ]
                        ),

                    "telemetry_longitude_min":
                        float(
                            telemetry_extracted[
                                "longitude_min"
                            ]
                        ),

                    "telemetry_longitude_max":
                        float(
                            telemetry_extracted[
                                "longitude_max"
                            ]
                        ),

                    "distance_to_flight_envelope_m":
                        round(
                            distance_m,
                            3,
                        ),

                    "spatial_tolerance_m":
                        GPS_NEAR_TOLERANCE_M,
                },

                citations=gps_citations,
            )
        )

    else:

        findings.append(
            CorrelationFinding(
                finding_id=(
                    f"CORR_GPS_"
                    f"{telemetry_id}_"
                    f"{image_id}"
                ),

                evidence_ids=[
                    telemetry_id,
                    image_id,
                ],

                status="INSUFFICIENT",

                summary=(
                    "Comparable GPS evidence was not "
                    "available in both evidence items."
                ),

                values={
                    "telemetry_gps_available":
                        telemetry_gps_ready,

                    "image_gps_available":
                        image_gps_ready,
                },

                citations=gps_citations,
            )
        )

    # ==================================================
    # TEMPORAL CORRELATION
    # ==================================================

    time_start = (
        telemetry_extracted.get(
            "time_start"
        )
    )

    time_end = (
        telemetry_extracted.get(
            "time_end"
        )
    )

    capture_time = (
        image_extracted.get(
            "capture_time_raw"
        )
    )

    capture_offset = (
        image_extracted.get(
            "offset_time_original"
        )
    )

    time_citations = []

    if time_start is not None:
        time_citations.append(
            f"[{telemetry_id}::time_start]"
        )

    if time_end is not None:
        time_citations.append(
            f"[{telemetry_id}::time_end]"
        )

    if capture_time is not None:
        time_citations.append(
            f"[{image_id}::capture_time_raw]"
        )

    if capture_offset is not None:
        time_citations.append(
            f"[{image_id}::offset_time_original]"
        )

    image_time = _parse_exif_time(
        capture_time,
        capture_offset,
    )

    # Current DJI telemetry time strings do not carry
    # explicit UTC offsets. Therefore absolute temporal
    # comparison would be unsafe.
    telemetry_time_has_offset = False

    if (
        time_start is None
        or time_end is None
        or image_time is None
    ):
        temporal_summary = (
            "Comparable timestamp evidence was not "
            "available in both evidence items."
        )

    elif not (
        image_time[
            "timezone_aware"
        ]
        and telemetry_time_has_offset
    ):
        temporal_summary = (
            "Timestamp values were recovered, but their "
            "timezone semantics are not sufficiently "
            "established for an absolute cross-evidence "
            "time comparison."
        )

    else:
        temporal_summary = (
            "Temporal comparison was available."
        )

    findings.append(
        CorrelationFinding(
            finding_id=(
                f"CORR_TIME_"
                f"{telemetry_id}_"
                f"{image_id}"
            ),

            evidence_ids=[
                telemetry_id,
                image_id,
            ],

            status="INSUFFICIENT",

            summary=temporal_summary,

            values={
                "telemetry_time_start":
                    time_start,

                "telemetry_time_end":
                    time_end,

                "image_capture_time":
                    capture_time,

                "image_offset":
                    capture_offset,

                "telemetry_timezone_established":
                    telemetry_time_has_offset,

                "image_timezone_established":
                    (
                        bool(
                            image_time
                            and image_time[
                                "timezone_aware"
                            ]
                        )
                    ),
            },

            citations=time_citations,
        )
    )

    return findings



def _telemetry_spatial_profile(item):
    item = _as_dict(item)

    evidence_id = str(
        item.get(
            "evidence_id",
            "TELEMETRY",
        )
    )

    extracted = (
        item.get(
            "extracted",
            {},
        )
        or {}
    )

    valid_rows = int(
        extracted.get(
            "valid_gps_rows",
            0,
        )
        or 0
    )

    latitude = extracted.get(
        "latitude_median"
    )

    longitude = extracted.get(
        "longitude_median"
    )

    eligible = (
        valid_rows
        >= TELEMETRY_MIN_VALID_GPS_ROWS
        and latitude is not None
        and longitude is not None
    )

    citations = [
        f"[{evidence_id}::valid_gps_rows]",
    ]

    if latitude is not None:
        citations.append(
            f"[{evidence_id}::latitude_median]"
        )

    if longitude is not None:
        citations.append(
            f"[{evidence_id}::longitude_median]"
        )

    return {
        "evidence_id": evidence_id,
        "eligible": eligible,
        "valid_gps_rows": valid_rows,
        "latitude": latitude,
        "longitude": longitude,
        "citations": citations,
    }


def correlate_telemetry_spatial_groups(
    telemetry_items,
):
    """
    Group recovered telemetry artifacts by representative GPS
    position and determine whether well-supported spatial groups
    are compatible.

    <= 1 km  : same spatial cluster
    >1-10 km : INSUFFICIENT / ambiguous
    >10 km   : CONFLICTING

    This establishes only spatial consistency. It does not establish
    same drone, same owner, tampering, intent, or provenance cause.
    """

    profiles = [
        _telemetry_spatial_profile(item)
        for item in telemetry_items
    ]

    findings = []

    eligible = [
        profile
        for profile in profiles
        if profile["eligible"]
    ]

    ineligible = [
        profile
        for profile in profiles
        if not profile["eligible"]
    ]

    # Explicitly preserve insufficient artifacts rather than
    # silently dropping them.
    for profile in ineligible:
        findings.append(
            CorrelationFinding(
                finding_id=(
                    "CORR_GEO_USABILITY_"
                    + profile["evidence_id"]
                ),
                evidence_ids=[
                    profile["evidence_id"],
                ],
                status="INSUFFICIENT",
                summary=(
                    "This telemetry artifact does not contain "
                    "enough valid GPS evidence for deterministic "
                    "spatial grouping."
                ),
                values={
                    "valid_gps_rows":
                        profile["valid_gps_rows"],
                    "minimum_required_gps_rows":
                        TELEMETRY_MIN_VALID_GPS_ROWS,
                },
                citations=profile["citations"],
            )
        )

    if len(eligible) < 2:
        return findings

    # --------------------------------------------------------
    # Build adjacency using the <=1 km cluster threshold.
    # --------------------------------------------------------
    adjacency = {
        profile["evidence_id"]: set()
        for profile in eligible
    }

    by_id = {
        profile["evidence_id"]: profile
        for profile in eligible
    }

    for index, left in enumerate(eligible):
        for right in eligible[index + 1:]:
            distance_m = _haversine_m(
                left["latitude"],
                left["longitude"],
                right["latitude"],
                right["longitude"],
            )

            if (
                distance_m
                <= TELEMETRY_CLUSTER_TOLERANCE_M
            ):
                adjacency[
                    left["evidence_id"]
                ].add(
                    right["evidence_id"]
                )

                adjacency[
                    right["evidence_id"]
                ].add(
                    left["evidence_id"]
                )

    # --------------------------------------------------------
    # Connected components become deterministic spatial groups.
    # --------------------------------------------------------
    groups = []
    visited = set()

    for evidence_id in sorted(adjacency):
        if evidence_id in visited:
            continue

        stack = [evidence_id]
        component = []

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            component.append(current)

            stack.extend(
                sorted(
                    adjacency[current]
                    - visited
                )
            )

        groups.append(
            sorted(component)
        )

    # --------------------------------------------------------
    # Group findings
    # --------------------------------------------------------
    group_records = []

    for index, members in enumerate(groups):
        label = chr(
            ord("A") + index
        )

        member_profiles = [
            by_id[evidence_id]
            for evidence_id in members
        ]

        latitudes = sorted(
            float(p["latitude"])
            for p in member_profiles
        )

        longitudes = sorted(
            float(p["longitude"])
            for p in member_profiles
        )

        middle = len(latitudes) // 2

        if len(latitudes) % 2:
            group_latitude = latitudes[middle]
            group_longitude = longitudes[middle]
        else:
            group_latitude = (
                latitudes[middle - 1]
                + latitudes[middle]
            ) / 2.0

            group_longitude = (
                longitudes[middle - 1]
                + longitudes[middle]
            ) / 2.0

        citations = []

        total_valid_rows = 0

        for profile in member_profiles:
            citations.extend(
                profile["citations"]
            )

            total_valid_rows += (
                profile["valid_gps_rows"]
            )

        # A group is sufficiently supported by either multiple
        # artifacts or one artifact with substantial GPS evidence.
        supported = (
            len(members) >= 2
            or total_valid_rows >= 20
        )

        status = (
            "SUPPORTED"
            if supported
            else "INSUFFICIENT"
        )

        findings.append(
            CorrelationFinding(
                finding_id=(
                    f"CORR_GEO_GROUP_{label}"
                ),
                evidence_ids=members,
                status=status,
                summary=(
                    f"Spatial Group {label} contains telemetry "
                    "artifacts whose representative GPS positions "
                    "are mutually consistent within the configured "
                    "1 km grouping threshold."
                    if supported
                    else
                    f"Spatial Group {label} does not contain "
                    "enough evidence for a supported spatial group."
                ),
                values={
                    "group_label": label,
                    "artifact_count": len(members),
                    "member_ids": ",".join(members),
                    "representative_latitude":
                        round(
                            group_latitude,
                            6,
                        ),
                    "representative_longitude":
                        round(
                            group_longitude,
                            6,
                        ),
                    "total_valid_gps_rows":
                        total_valid_rows,
                    "cluster_threshold_m":
                        TELEMETRY_CLUSTER_TOLERANCE_M,
                },
                citations=citations,
            )
        )

        group_records.append(
            {
                "label": label,
                "members": members,
                "profiles": member_profiles,
                "supported": supported,
                "latitude": group_latitude,
                "longitude": group_longitude,
                "citations": citations,
            }
        )

    # --------------------------------------------------------
    # Compare supported groups.
    # --------------------------------------------------------
    supported_groups = [
        group
        for group in group_records
        if group["supported"]
    ]

    for index, left in enumerate(
        supported_groups
    ):
        for right in supported_groups[
            index + 1:
        ]:
            distances = []

            for left_profile in left["profiles"]:
                for right_profile in right["profiles"]:
                    distances.append(
                        _haversine_m(
                            left_profile["latitude"],
                            left_profile["longitude"],
                            right_profile["latitude"],
                            right_profile["longitude"],
                        )
                    )

            minimum_separation_m = min(
                distances
            )

            if (
                minimum_separation_m
                > TELEMETRY_CONFLICT_DISTANCE_M
            ):
                status = "CONFLICTING"

                summary = (
                    f"Spatial Group {left['label']} and Spatial "
                    f"Group {right['label']} are geographically "
                    "incompatible under the configured S9 "
                    "comparison threshold. This spatial conflict "
                    "does not establish why the artifacts differ "
                    "or whether they came from different drones, "
                    "owners, flights, or acquisitions."
                )

            elif (
                minimum_separation_m
                <= TELEMETRY_CLUSTER_TOLERANCE_M
            ):
                status = "SUPPORTED"

                summary = (
                    f"Spatial Group {left['label']} and Spatial "
                    f"Group {right['label']} are geographically "
                    "consistent under the configured threshold."
                )

            else:
                status = "INSUFFICIENT"

                summary = (
                    f"Spatial Group {left['label']} and Spatial "
                    f"Group {right['label']} fall in the configured "
                    "1-10 km ambiguity zone. No deterministic "
                    "agreement or conflict is asserted."
                )

            findings.append(
                CorrelationFinding(
                    finding_id=(
                        "CORR_GEO_GROUP_"
                        f"{left['label']}_"
                        f"{right['label']}"
                    ),
                    evidence_ids=(
                        left["members"]
                        + right["members"]
                    ),
                    status=status,
                    summary=summary,
                    values={
                        "left_group":
                            left["label"],
                        "right_group":
                            right["label"],
                        "minimum_separation_m":
                            round(
                                minimum_separation_m,
                                3,
                            ),
                        "cluster_threshold_m":
                            TELEMETRY_CLUSTER_TOLERANCE_M,
                        "conflict_threshold_m":
                            TELEMETRY_CONFLICT_DISTANCE_M,
                    },
                    citations=(
                        left["citations"]
                        + right["citations"]
                    ),
                )
            )

    return findings


def correlate_evidence(
    evidence_items,
):
    items = [
        _as_dict(item)
        for item in evidence_items
    ]

    telemetry_items = [
        item
        for item in items
        if (
            item.get(
                "evidence_class"
            )
            == "telemetry"
            and item.get(
                "status"
            )
            in {
                "recovered",
                "partial",
            }
        )
    ]

    image_items = [
        item
        for item in items
        if (
            item.get(
                "evidence_class"
            )
            == "image"
            and item.get(
                "status"
            )
            in {
                "recovered",
                "partial",
            }
        )
    ]

    findings = []

    csv_telemetry_items = [
        item
        for item in telemetry_items
        if item.get("evidence_format") == "CSV_TELEMETRY"
    ]

    if len(csv_telemetry_items) >= 2:
        findings.extend(
            correlate_telemetry_spatial_groups(
                csv_telemetry_items
            )
        )

    for telemetry in telemetry_items:
        for image in image_items:
            findings.extend(
                correlate_telemetry_image(
                    telemetry,
                    image,
                )
            )

    return findings
