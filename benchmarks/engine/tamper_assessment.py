import math

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# DRONETRACE TAMPER ASSESSMENT V1
#
# These are provisional research thresholds.
# They are deterministic and visible in the report.
# They are NOT claimed to be universal limits for all UAVs.
# ---------------------------------------------------------

SAME_TIME_JUMP_M = 5.0
MAX_GAP_RATIO = 10.0
MAX_GPS_SPEED_MS = 25.0
MAX_ACCEL_MS2 = 20.0
MAX_CLIMB_MS = 15.0
MAX_SPEED_MISMATCH_MS = 15.0
MAX_VERTICAL_MISMATCH_MS = 5.0

# Provisional development setting.
# Final value must be frozen before held-out evaluation.
PERSISTENCE_MIN_RUN = 3

# Repeated deletion-gap detection.
REPEATED_GAP_RATIO = 10.0
REPEATED_GAP_MIN_COUNT = 5

# Abrupt heading inconsistency detection.
HEADING_DELTA_DEG = 60.0
HEADING_RATE_DEG_S = 300.0
HEADING_EVENT_MIN_COUNT = 10


def _find_column(df, candidates):
    lower_map = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def _safe_max(series):
    if series is None:
        return None

    values = pd.to_numeric(
        series,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if not values.notna().any():
        return None

    return float(
        values.max()
    )


def _row_of_max(df, column):
    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if not values.notna().any():
        return None

    index = values.idxmax()

    return int(
        df.loc[index, "_source_row"]
    )


def _longest_true_run(mask):
    """Return longest consecutive run of True values."""

    values = (
        pd.Series(mask)
        .fillna(False)
        .astype(bool)
    )

    longest = 0
    current = 0

    for value in values:
        if value:
            current += 1
            longest = max(
                longest,
                current,
            )
        else:
            current = 0

    return int(longest)


def _haversine_m(
    lat1,
    lon1,
    lat2,
    lon2,
):
    radius = 6371000.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    return (
        2.0
        * radius
        * np.arcsin(
            np.sqrt(a)
        )
    )


def _prepare_time(
    series,
    allow_numeric_time=False,
):
    """
    Return timestamp values in seconds.

    Datetime-like timestamps are supported automatically.

    Numeric time is rejected unless the caller explicitly says
    the units are known to be seconds. This prevents DroneTrace
    from treating an arbitrary sample counter as elapsed seconds.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    numeric_fraction = (
        numeric.notna().mean()
        if len(series)
        else 0
    )

    if (
        allow_numeric_time
        and numeric_fraction >= 0.8
    ):
        return (
            numeric.astype(float),
            "numeric_seconds",
        )

    parsed = pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
        format="mixed",
    )

    if parsed.notna().sum() < 2:
        return None, None

    # Ignore clearly invalid / out-of-era timestamps.
    valid = (
        parsed.notna()
        & (parsed.dt.year >= 2000)
    )

    if valid.sum() < 2:
        return None, None

    # Do NOT depend on pandas' internal datetime storage unit.
    # timedelta.total_seconds() remains correct for ns/us resolution.
    epoch = pd.Timestamp(
        "1970-01-01",
        tz="UTC",
    )

    seconds = pd.Series(
        np.nan,
        index=series.index,
        dtype=float,
    )

    seconds.loc[valid] = (
        parsed.loc[valid] - epoch
    ).dt.total_seconds()

    return (
        seconds,
        "datetime",
    )


def assess_telemetry(
    dataframe,
    *,
    allow_numeric_time=False,
):
    """
    Perform deterministic telemetry consistency checks.

    Ground-truth labels are NEVER read here.

    Returns:
        assessment
        applicable_rules
        flagged_rules
        families_flagged
        measurements
        thresholds
        checks
        findings
    """

    source = dataframe.copy()

    source[
        "_source_row"
    ] = range(
        len(source)
    )

    timestamp_col = _find_column(
        source,
        [
            "timestamp",
            "datetime",
            "date_time",
            "time",
        ],
    )

    latitude_col = _find_column(
        source,
        [
            "latitude",
            "lat",
        ],
    )

    longitude_col = _find_column(
        source,
        [
            "longitude",
            "lon",
            "lng",
        ],
    )

    altitude_col = _find_column(
        source,
        [
            "altitude_m",
            "altitude",
            "height",
        ],
    )

    speed_col = _find_column(
        source,
        [
            "horizontal_speed_ms",
            "ground_speed_ms",
            "ground_speed",
            "speed_m_s",
            "speed",
        ],
    )

    vertical_speed_col = _find_column(
        source,
        [
            "vertical_speed_ms",
            "vertical_speed",
            "velocity_z_ms",
            "vz",
        ],
    )

    measurements = {
        "tamper_total_rows":
            int(
                len(source)
            ),
    }

    thresholds = {
        "tamper_threshold_same_time_jump_m":
            SAME_TIME_JUMP_M,

        "tamper_threshold_gap_ratio":
            MAX_GAP_RATIO,

        "tamper_threshold_gps_speed_ms":
            MAX_GPS_SPEED_MS,

        "tamper_threshold_accel_ms2":
            MAX_ACCEL_MS2,

        "tamper_threshold_climb_ms":
            MAX_CLIMB_MS,

        "tamper_threshold_speed_mismatch_ms":
            MAX_SPEED_MISMATCH_MS,

        "tamper_threshold_vertical_mismatch_ms":
            MAX_VERTICAL_MISMATCH_MS,
    }

    findings = []
    checks = {}
    applicable = []

    def add_rule(
        rule_id,
        family,
        severity,
        flagged,
        summary,
        values,
        check_name,
    ):
        applicable.append(
            rule_id
        )

        checks[
            check_name
        ] = not bool(
            flagged
        )

        if flagged:

            findings.append(
                {
                    "rule_id":
                        rule_id,

                    "family":
                        family,

                    "severity":
                        severity,

                    "summary":
                        summary,

                    "values":
                        values,
                }
            )

    # -----------------------------------------------------
    # TIME
    # -----------------------------------------------------

    time_seconds = None

    if timestamp_col:

        (
            time_seconds,
            time_mode,
        ) = _prepare_time(
            source[
                timestamp_col
            ],
            allow_numeric_time=
                allow_numeric_time,
        )

        measurements[
            "tamper_time_mode"
        ] = time_mode

    if time_seconds is not None:

        work = source.copy()

        work[
            "_time_s"
        ] = time_seconds

        work = work.loc[
            work["_time_s"].notna()
        ].copy()

        work[
            "_dt_s"
        ] = (
            work[
                "_time_s"
            ].diff()
        )

        backwards = int(
            (
                work["_dt_s"]
                < 0
            ).sum()
        )

        measurements[
            "tamper_time_backwards_rows"
        ] = backwards

        add_rule(
            "TIME_001_BACKWARDS",
            "temporal",
            "high",
            backwards > 0,
            (
                "Timestamp order moves backwards."
            ),
            {
                "backwards_rows":
                    backwards,
            },
            "check_tamper_no_backwards_time",
        )

        positive_dt = work.loc[
            work["_dt_s"] > 0,
            "_dt_s",
        ]

        if not positive_dt.empty:

            median_dt = float(
                positive_dt.median()
            )

            max_dt = float(
                positive_dt.max()
            )

            gap_ratio = (
                max_dt / median_dt
                if median_dt > 0
                else None
            )

            measurements[
                "tamper_median_interval_s"
            ] = median_dt

            measurements[
                "tamper_max_gap_s"
            ] = max_dt

            measurements[
                "tamper_gap_ratio"
            ] = gap_ratio

            gap_flag = (
                gap_ratio is not None
                and gap_ratio
                > MAX_GAP_RATIO
            )

            add_rule(
                "TIME_003_LARGE_GAP",
                "temporal",
                "medium",
                gap_flag,
                (
                    "Maximum timestamp gap is "
                    "large relative to the normal "
                    "sample interval."
                ),
                {
                    "median_interval_s":
                        median_dt,

                    "max_gap_s":
                        max_dt,

                    "gap_ratio":
                        gap_ratio,

                    "threshold_ratio":
                        MAX_GAP_RATIO,
                },
                "check_tamper_time_gap_within_threshold",
            )

    else:

        work = source.copy()

    # -----------------------------------------------------
    # GPS MOVEMENT
    # -----------------------------------------------------

    gps_available = (
        latitude_col is not None
        and longitude_col is not None
    )

    if gps_available:

        lat = pd.to_numeric(
            source[
                latitude_col
            ],
            errors="coerce",
        )

        lon = pd.to_numeric(
            source[
                longitude_col
            ],
            errors="coerce",
        )

        valid_gps = (
            lat.between(
                -90,
                90,
            )
            & lon.between(
                -180,
                180,
            )
        )

        distance = pd.Series(
            np.nan,
            index=source.index,
            dtype=float,
        )

        pair_valid = (
            valid_gps
            & valid_gps.shift(
                1,
                fill_value=False,
            )
        )

        if pair_valid.any():

            distance.loc[
                pair_valid
            ] = _haversine_m(
                lat.shift().loc[
                    pair_valid
                ],
                lon.shift().loc[
                    pair_valid
                ],
                lat.loc[
                    pair_valid
                ],
                lon.loc[
                    pair_valid
                ],
            )

        work[
            "_distance_m"
        ] = distance

        # ---------------------------------------------
        # Same timestamp movement
        # ---------------------------------------------

        if "_dt_s" in work.columns:

            same_time = (
                work["_dt_s"]
                == 0
            )

            same_time_jump = (
                _safe_max(
                    work.loc[
                        same_time,
                        "_distance_m",
                    ]
                )
            )

            measurements[
                "tamper_same_time_jump_m"
            ] = same_time_jump

            if same_time_jump is not None:

                add_rule(
                    "TIME_002_SAME_TIME_MOVEMENT",
                    "temporal",
                    "high",
                    (
                        same_time_jump
                        > SAME_TIME_JUMP_M
                    ),
                    (
                        "GPS position changes while "
                        "the timestamp does not advance."
                    ),
                    {
                        "max_jump_m":
                            same_time_jump,

                        "threshold_m":
                            SAME_TIME_JUMP_M,
                    },
                    "check_tamper_no_same_time_movement",
                )

        # ---------------------------------------------
        # GPS-derived speed
        # ---------------------------------------------

        if "_dt_s" in work.columns:

            gps_speed = np.where(
                work["_dt_s"] > 0,
                work["_distance_m"]
                / work["_dt_s"],
                np.nan,
            )

            work[
                "_gps_speed_ms"
            ] = gps_speed

            max_gps_speed = _safe_max(
                work[
                    "_gps_speed_ms"
                ]
            )

            measurements[
                "tamper_max_gps_speed_ms"
            ] = max_gps_speed

            if max_gps_speed is not None:

                measurements[
                    "tamper_max_gps_speed_row"
                ] = _row_of_max(
                    work,
                    "_gps_speed_ms",
                )

                add_rule(
                    "GPS_001_EXCESSIVE_MOVEMENT",
                    "spatial",
                    "high",
                    (
                        max_gps_speed
                        > MAX_GPS_SPEED_MS
                    ),
                    (
                        "Sequential GPS positions imply "
                        "an unusually high movement rate."
                    ),
                    {
                        "max_gps_speed_ms":
                            max_gps_speed,

                        "threshold_ms":
                            MAX_GPS_SPEED_MS,

                        "row":
                            measurements[
                                "tamper_max_gps_speed_row"
                            ],
                    },
                    "check_tamper_gps_speed_within_threshold",
                )

    # -----------------------------------------------------
    # RECORDED SPEED
    # -----------------------------------------------------

    if (
        speed_col is not None
        and "_dt_s"
        in work.columns
    ):

        speed = pd.to_numeric(
            work[speed_col],
            errors="coerce",
        ).abs()

        work[
            "_recorded_speed"
        ] = speed

        acceleration = np.where(
            work["_dt_s"] > 0,
            speed.diff().abs()
            / work["_dt_s"],
            np.nan,
        )

        work[
            "_accel_ms2"
        ] = acceleration

        max_accel = _safe_max(
            work[
                "_accel_ms2"
            ]
        )

        measurements[
            "tamper_max_accel_ms2"
        ] = max_accel

        if max_accel is not None:

            measurements[
                "tamper_max_accel_row"
            ] = _row_of_max(
                work,
                "_accel_ms2",
            )

            add_rule(
                "KIN_001_ACCELERATION",
                "horizontal_kinematics",
                "high",
                (
                    max_accel
                    > MAX_ACCEL_MS2
                ),
                (
                    "Recorded horizontal speed "
                    "changes at an unusually high rate."
                ),
                {
                    "max_accel_ms2":
                        max_accel,

                    "threshold_ms2":
                        MAX_ACCEL_MS2,

                    "row":
                        measurements[
                            "tamper_max_accel_row"
                        ],
                },
                "check_tamper_acceleration_within_threshold",
            )

        if "_gps_speed_ms" in work.columns:

            mismatch = (
                work["_gps_speed_ms"]
                - speed
            ).abs()

            work[
                "_speed_mismatch_ms"
            ] = mismatch

            max_mismatch = _safe_max(
                mismatch
            )

            measurements[
                "tamper_max_speed_mismatch_ms"
            ] = max_mismatch

            if max_mismatch is not None:

                measurements[
                    "tamper_max_speed_mismatch_row"
                ] = _row_of_max(
                    work,
                    "_speed_mismatch_ms",
                )

                add_rule(
                    "GPS_002_SPEED_CONTRADICTION",
                    "spatial",
                    "high",
                    (
                        max_mismatch
                        > MAX_SPEED_MISMATCH_MS
                    ),
                    (
                        "GPS-derived movement and "
                        "recorded horizontal speed disagree."
                    ),
                    {
                        "max_mismatch_ms":
                            max_mismatch,

                        "threshold_ms":
                            MAX_SPEED_MISMATCH_MS,

                        "row":
                            measurements[
                                "tamper_max_speed_mismatch_row"
                            ],
                    },
                    "check_tamper_speed_consistent_with_gps",
                )

    # -----------------------------------------------------
    # ALTITUDE
    # -----------------------------------------------------

    if (
        altitude_col is not None
        and "_dt_s"
        in work.columns
    ):

        altitude = pd.to_numeric(
            work[altitude_col],
            errors="coerce",
        )

        climb = np.where(
            work["_dt_s"] > 0,
            altitude.diff().abs()
            / work["_dt_s"],
            np.nan,
        )

        work[
            "_climb_ms"
        ] = climb

        # Ignore the first zero → nonzero altitude
        # initialization transition.
        nonzero = altitude[
            altitude != 0
        ]

        if not nonzero.empty:

            first_nonzero = (
                nonzero.index[0]
            )

            work.loc[
                first_nonzero,
                "_climb_ms",
            ] = np.nan

        max_climb = _safe_max(
            work[
                "_climb_ms"
            ]
        )

        measurements[
            "tamper_max_climb_ms"
        ] = max_climb

        if max_climb is not None:

            measurements[
                "tamper_max_climb_row"
            ] = _row_of_max(
                work,
                "_climb_ms",
            )

            add_rule(
                "ALT_001_ALTITUDE_RATE",
                "vertical_kinematics",
                "high",
                (
                    max_climb
                    > MAX_CLIMB_MS
                ),
                (
                    "Altitude changes at an "
                    "unusually high calculated rate."
                ),
                {
                    "max_climb_ms":
                        max_climb,

                    "threshold_ms":
                        MAX_CLIMB_MS,

                    "row":
                        measurements[
                            "tamper_max_climb_row"
                        ],
                },
                "check_tamper_climb_within_threshold",
            )

        # ---------------------------------------------
        # Altitude vs recorded vertical speed
        # ---------------------------------------------

        if vertical_speed_col is not None:

            vertical_speed = (
                pd.to_numeric(
                    work[vertical_speed_col],
                    errors="coerce",
                )
                .abs()
            )

            mismatch = (
                pd.to_numeric(
                    work[
                        "_climb_ms"
                    ],
                    errors="coerce",
                )
                - vertical_speed
            ).abs()

            work[
                "_vertical_mismatch_ms"
            ] = mismatch

            max_vertical_mismatch = (
                _safe_max(
                    mismatch
                )
            )

            measurements[
                "tamper_max_vertical_mismatch_ms"
            ] = (
                max_vertical_mismatch
            )

            if (
                max_vertical_mismatch
                is not None
            ):

                measurements[
                    "tamper_max_vertical_mismatch_row"
                ] = _row_of_max(
                    work,
                    "_vertical_mismatch_ms",
                )

                add_rule(
                    "ALT_002_VERTICAL_SPEED_CONTRADICTION",
                    "vertical_kinematics",
                    "high",
                    (
                        max_vertical_mismatch
                        > MAX_VERTICAL_MISMATCH_MS
                    ),
                    (
                        "Altitude-derived vertical "
                        "movement disagrees with the "
                        "recorded vertical speed."
                    ),
                    {
                        "max_mismatch_ms":
                            max_vertical_mismatch,

                        "threshold_ms":
                            MAX_VERTICAL_MISMATCH_MS,

                        "row":
                            measurements[
                                "tamper_max_vertical_mismatch_row"
                            ],
                    },
                    "check_tamper_vertical_speed_consistent",
                )

    # -----------------------------------------------------
    # REPEATED TELEMETRY GAPS
    # -----------------------------------------------------
    #
    # A single large gap remains an anomaly under TIME_003.
    # Repeated gaps are treated as a stronger temporal
    # inconsistency that may be compatible with deletion.
    # -----------------------------------------------------

    if "_dt_s" in work.columns:

        positive_dt = work.loc[
            work["_dt_s"] > 0,
            "_dt_s",
        ]

        if not positive_dt.empty:

            typical_dt = float(
                positive_dt.median()
            )

            if typical_dt > 0:

                gap_ratios = (
                    work["_dt_s"]
                    / typical_dt
                )

                repeated_gap_mask = (
                    gap_ratios
                    > REPEATED_GAP_RATIO
                )

                repeated_gap_count = int(
                    repeated_gap_mask
                    .fillna(False)
                    .sum()
                )

                measurements[
                    "tamper_repeated_gap_count"
                ] = repeated_gap_count

                measurements[
                    "tamper_repeated_gap_ratio_threshold"
                ] = REPEATED_GAP_RATIO

                measurements[
                    "tamper_repeated_gap_min_count"
                ] = REPEATED_GAP_MIN_COUNT

                add_rule(
                    "TIME_004_REPEATED_GAPS",
                    "temporal",
                    "high",
                    repeated_gap_count
                    >= REPEATED_GAP_MIN_COUNT,
                    (
                        "Multiple timestamp gaps substantially "
                        "exceed the normal sampling interval."
                    ),
                    {
                        "gap_count":
                            repeated_gap_count,

                        "gap_ratio_threshold":
                            REPEATED_GAP_RATIO,

                        "minimum_count":
                            REPEATED_GAP_MIN_COUNT,
                    },
                    "check_tamper_no_repeated_large_gaps",
                )


    # -----------------------------------------------------
    # HEADING CONSISTENCY
    # -----------------------------------------------------
    #
    # Heading differences use circular arithmetic so a
    # transition such as +179° to -179° is treated as 2°.
    #
    # The rule does not compare aircraft heading with GPS
    # travel direction because UAVs may yaw, hover or fly
    # laterally.
    # -----------------------------------------------------

    heading_col = _find_column(
        work,
        [
            "heading",
            "heading_deg",
            "yaw",
            "yaw_deg",
        ],
    )

    if (
        heading_col is not None
        and "_dt_s" in work.columns
    ):

        heading = pd.to_numeric(
            work[heading_col],
            errors="coerce",
        )

        heading_delta = (
            (
                heading.diff()
                + 180.0
            )
            % 360.0
            - 180.0
        ).abs()

        heading_rate = pd.Series(
            np.where(
                work["_dt_s"] > 0,
                heading_delta
                / work["_dt_s"],
                np.nan,
            ),
            index=work.index,
        )

        heading_event_mask = (
            (heading_delta > HEADING_DELTA_DEG)
            & (
                heading_rate
                > HEADING_RATE_DEG_S
            )
        )

        heading_event_count = int(
            heading_event_mask
            .fillna(False)
            .sum()
        )

        heading_event_longest_run = (
            _longest_true_run(
                heading_event_mask
            )
        )

        measurements[
            "tamper_heading_event_count"
        ] = heading_event_count

        measurements[
            "tamper_heading_event_longest_run"
        ] = heading_event_longest_run

        measurements[
            "tamper_heading_delta_threshold_deg"
        ] = HEADING_DELTA_DEG

        measurements[
            "tamper_heading_rate_threshold_deg_s"
        ] = HEADING_RATE_DEG_S

        measurements[
            "tamper_heading_event_min_count"
        ] = HEADING_EVENT_MIN_COUNT

        add_rule(
            "HDG_001_ABRUPT_HEADING_CHANGES",
            "orientation",
            "high",
            heading_event_count
            >= HEADING_EVENT_MIN_COUNT,
            (
                "Repeated abrupt heading changes were detected "
                "at rates substantially above the normal "
                "heading progression."
            ),
            {
                "event_count":
                    heading_event_count,

                "longest_consecutive_run":
                    heading_event_longest_run,

                "delta_threshold_deg":
                    HEADING_DELTA_DEG,

                "rate_threshold_deg_s":
                    HEADING_RATE_DEG_S,

                "minimum_event_count":
                    HEADING_EVENT_MIN_COUNT,
            },
            "check_tamper_heading_consistency",
        )


    # -----------------------------------------------------
    # PERSISTENCE REFINEMENT
    # -----------------------------------------------------
    #
    # A single threshold exceedance is retained as an
    # anomaly but does not automatically become a strong
    # tamper indicator.
    #
    # Repeated consecutive exceedances are treated as
    # persistent inconsistencies.
    #
    # PERSISTENCE_MIN_RUN is provisional during development
    # and must be frozen before held-out evaluation.
    # -----------------------------------------------------

    persistence_specs = [
        (
            "GPS_001_EXCESSIVE_MOVEMENT",
            "_gps_speed_ms",
            MAX_GPS_SPEED_MS,
            "gps_speed",
        ),
        (
            "GPS_002_SPEED_CONTRADICTION",
            "_speed_mismatch_ms",
            MAX_SPEED_MISMATCH_MS,
            "speed_mismatch",
        ),
        (
            "ALT_001_ALTITUDE_RATE",
            "_climb_ms",
            MAX_CLIMB_MS,
            "altitude_rate",
        ),
        (
            "ALT_002_VERTICAL_SPEED_CONTRADICTION",
            "_vertical_mismatch_ms",
            MAX_VERTICAL_MISMATCH_MS,
            "vertical_mismatch",
        ),
    ]

    for (
        rule_id,
        column,
        threshold,
        metric_name,
    ) in persistence_specs:

        if column not in work.columns:
            continue

        values = pd.to_numeric(
            work[column],
            errors="coerce",
        )

        exceedance_mask = (
            values > threshold
        )

        flagged_samples = int(
            exceedance_mask
            .fillna(False)
            .sum()
        )

        longest_run = _longest_true_run(
            exceedance_mask
        )

        persistent = bool(
            longest_run
            >= PERSISTENCE_MIN_RUN
        )

        measurements[
            f"tamper_{metric_name}_flagged_samples"
        ] = flagged_samples

        measurements[
            f"tamper_{metric_name}_longest_run"
        ] = longest_run

        measurements[
            f"tamper_{metric_name}_persistent"
        ] = persistent

        # The original deterministic rule remains recorded.
        # Persistence changes its evidential severity.
        for finding in findings:

            if finding.get(
                "rule_id"
            ) != rule_id:
                continue

            finding[
                "severity"
            ] = (
                "high"
                if persistent
                else "medium"
            )

            finding.setdefault(
                "values",
                {},
            ).update(
                {
                    "flagged_samples":
                        flagged_samples,

                    "longest_consecutive_run":
                        longest_run,

                    "persistence_min_samples":
                        PERSISTENCE_MIN_RUN,

                    "persistent":
                        persistent,
                }
            )

            if persistent:
                finding[
                    "summary"
                ] += (
                    " The threshold was exceeded "
                    f"for at least "
                    f"{PERSISTENCE_MIN_RUN} "
                    "consecutive samples."
                )
            else:
                finding[
                    "summary"
                ] += (
                    " The exceedance was not "
                    "persistent and is treated "
                    "as an isolated anomaly."
                )

            break


    # -----------------------------------------------------
    # ASSESSMENT
    # -----------------------------------------------------

    flagged_rules = [
        finding[
            "rule_id"
        ]
        for finding
        in findings
    ]

    high_families = sorted(
        {
            finding[
                "family"
            ]
            for finding
            in findings
            if finding[
                "severity"
            ] == "high"
        }
    )

    medium_findings = [
        finding
        for finding
        in findings
        if finding[
            "severity"
        ] == "medium"
    ]

    all_families = sorted(
        {
            finding[
                "family"
            ]
            for finding
            in findings
        }
    )

    if not applicable:

        assessment = (
            "INSUFFICIENT"
        )

    elif not findings:

        assessment = (
            "NO_DETERMINISTIC_TAMPER_INDICATORS"
        )

    elif len(
        high_families
    ) >= 2:

        assessment = (
            "STRONGLY_SUSPICIOUS"
        )

    elif len(
        high_families
    ) == 1:

        assessment = (
            "SUSPICIOUS"
        )

    elif medium_findings:

        assessment = (
            "ANOMALY_DETECTED"
        )

    else:

        assessment = (
            "INSUFFICIENT"
        )

    return {
        "assessment":
            assessment,

        "applicable_rule_count":
            len(applicable),

        "flagged_rule_count":
            len(flagged_rules),

        "applicable_rules":
            applicable,

        "flagged_rules":
            flagged_rules,

        "families_flagged":
            all_families,

        "high_severity_families":
            high_families,

        "measurements":
            measurements,

        "thresholds":
            thresholds,

        "checks":
            checks,

        "findings":
            findings,

        "method_version":
            "DroneTrace Tamper Assessment v1",
    }
