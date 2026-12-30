"""Data quality checks tailored to Karachi coastal weather and air quality.

Checks implemented (all pure functions):
1. Physical-range bounds (Karachi-plausible extremes, documented below).
2. Spike / abrupt hour-to-hour change checks (circular difference for wind direction).
3. Stale / repeated-value (flatline) detection (ignoring exact 0.0 for precipitation/UV).
4. UTC hourly timestamp continuity (duplicates, gaps, unsorted rows, non-UTC tz, offsets).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Karachi (24.8607 N, 67.0011 E, coastal semi-arid tropical climate) plausible bounds.
KARACHI_RANGE_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_c": (0.0, 50.0),          # Historical lows ~0-5 C, summer extremes ~47-48 C
    "relative_humidity_pct": (5.0, 100.0), # Dry winter winds to saturated monsoon air
    "precipitation_mm": (0.0, 200.0),      # Extreme monsoon cloudburst upper bound (mm/h)
    "pressure_hpa": (960.0, 1045.0),       # Sea-level; tropical cyclones can dip near ~970 hPa
    "cloud_cover_pct": (0.0, 100.0),
    "uv_index": (0.0, 15.0),               # Subtropical summer clear-sky peak ~11-13
    "wind_speed_kmh": (0.0, 160.0),        # Includes severe Arabian Sea cyclonic gusts
    "wind_direction_deg": (0.0, 360.0),
    "wind_dir_sin": (-1.01, 1.01),
    "wind_dir_cos": (-1.01, 1.01),
    "pm2_5_ugm3": (0.0, 1000.0),
    "pm10_ugm3": (0.0, 2000.0),            # Dust storms can spike PM10 above 1000 ug/m3
    "o3_ugm3": (0.0, 600.0),
    "no2_ugm3": (0.0, 500.0),
    "so2_ugm3": (0.0, 500.0),
    "co_ugm3": (0.0, 20000.0),
    "aqi": (0.0, 500.0),
}

# Maximum plausible 1-hour step change (values above are flagged for QA inspection).
DEFAULT_MAX_HOURLY_DELTA: dict[str, float] = {
    "temperature_c": 10.0,
    "relative_humidity_pct": 45.0,
    "pressure_hpa": 10.0,
    "wind_speed_kmh": 50.0,
    "wind_direction_deg": 180.0,  # Circular diff max is 180; disable unless tighter threshold passed
    "uv_index": 6.0,
    "pm2_5_ugm3": 250.0,
    "pm10_ugm3": 500.0,
    "o3_ugm3": 180.0,
    "no2_ugm3": 150.0,
    "so2_ugm3": 150.0,
    "co_ugm3": 5000.0,
    "aqi": 150.0,
}

DEFAULT_STALE_EXCLUDE_ZERO: frozenset[str] = frozenset({"precipitation_mm", "uv_index"})


@dataclass(frozen=True)
class TimestampContinuityReport:
    """Summary of UTC hourly timestamp integrity."""

    row_count: int
    is_utc: bool
    is_sorted: bool
    duplicate_count: int
    non_hourly_count: int
    missing_hour_count: int
    missing_hours: tuple[pd.Timestamp, ...]


@dataclass(frozen=True)
class QualityReport:
    """Aggregated quality audit summary across all checks."""

    timestamp_report: TimestampContinuityReport
    range_violations: dict[str, int]
    spike_violations: dict[str, int]
    stale_violations: dict[str, int]
    missing_counts: dict[str, int]
    flags: pd.DataFrame

    @property
    def total_issues(self) -> int:
        return (
            self.timestamp_report.duplicate_count
            + self.timestamp_report.non_hourly_count
            + self.timestamp_report.missing_hour_count
            + (0 if self.timestamp_report.is_sorted else 1)
            + (0 if self.timestamp_report.is_utc else 1)
            + sum(self.range_violations.values())
            + sum(self.spike_violations.values())
            + sum(self.stale_violations.values())
        )


def check_timestamp_continuity(
    df: pd.DataFrame,
    *,
    ts_col: str = "timestamp",
    max_missing_listed: int = 100,
) -> TimestampContinuityReport:
    """Audit UTC timezone awareness, monotonicity, duplicates, offsets, and hourly gaps."""
    if ts_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{ts_col}'.")
    if df.empty:
        return TimestampContinuityReport(0, True, True, 0, 0, 0, ())

    raw = pd.to_datetime(df[ts_col], errors="raise")
    is_utc = raw.dt.tz is not None and str(raw.dt.tz) in {"UTC", "timezone.utc"}
    ts_utc = raw.dt.tz_localize("UTC") if raw.dt.tz is None else raw.dt.tz_convert("UTC")

    is_sorted = bool(ts_utc.is_monotonic_increasing)
    duplicate_count = int(ts_utc.duplicated().sum())
    non_hourly_count = int((ts_utc != ts_utc.dt.floor("h")).sum())

    unique_hours = pd.DatetimeIndex(ts_utc.dt.floor("h").drop_duplicates().sort_values())
    expected = pd.date_range(start=unique_hours.min(), end=unique_hours.max(), freq="h", tz="UTC")
    missing_idx = expected.difference(unique_hours)
    return TimestampContinuityReport(
        row_count=len(df),
        is_utc=is_utc,
        is_sorted=is_sorted,
        duplicate_count=duplicate_count,
        non_hourly_count=non_hourly_count,
        missing_hour_count=len(missing_idx),
        missing_hours=tuple(missing_idx[:max_missing_listed]),
    )


def check_physical_ranges(
    df: pd.DataFrame,
    *,
    bounds: Mapping[str, tuple[float, float]] = KARACHI_RANGE_BOUNDS,
) -> pd.DataFrame:
    """Return boolean DataFrame flagging values outside Karachi-plausible bounds."""
    flags = pd.DataFrame(index=df.index)
    for col, (lo, hi) in bounds.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        flags[f"{col}_out_of_range"] = vals.notna() & ((vals < lo) | (vals > hi))
    return flags


def check_spikes(
    df: pd.DataFrame,
    *,
    max_hourly_delta: Mapping[str, float] = DEFAULT_MAX_HOURLY_DELTA,
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Return boolean DataFrame flagging abrupt 1-hour jumps exceeding thresholds.

    Only evaluates consecutive rows separated by exactly 1 hour so gaps do not create
    false spike flags. Uses circular difference for `wind_direction_deg`.
    """
    flags = pd.DataFrame(index=df.index)
    if df.empty:
        return flags

    if ts_col in df.columns:
        ts = pd.to_datetime(df[ts_col], utc=True)
        is_1h_step = ts.diff() == pd.Timedelta(hours=1)
    else:
        is_1h_step = pd.Series(True, index=df.index)
        is_1h_step.iloc[0] = False

    for col, threshold in max_hourly_delta.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if col == "wind_direction_deg":
            raw_diff = (vals - vals.shift(1)).abs() % 360.0
            delta = np.minimum(raw_diff, 360.0 - raw_diff)
            # Flag strictly greater (> threshold); default 180 disables false flags on reversals.
            flags[f"{col}_spike"] = is_1h_step & vals.notna() & vals.shift(1).notna() & (delta > threshold)
        else:
            delta = (vals - vals.shift(1)).abs()
            flags[f"{col}_spike"] = is_1h_step & vals.notna() & vals.shift(1).notna() & (delta > threshold)
    return flags


def check_stale_runs(
    df: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    min_run_hours: int = 12,
    exclude_zero_for: frozenset[str] = DEFAULT_STALE_EXCLUDE_ZERO,
) -> pd.DataFrame:
    """Flag stuck/flatlined sensors repeating the exact same value for >= `min_run_hours`."""
    if min_run_hours < 2:
        raise ValueError("min_run_hours must be >= 2.")
    target_cols = list(columns) if columns is not None else [c for c in KARACHI_RANGE_BOUNDS if c in df.columns]
    flags = pd.DataFrame(index=df.index)

    for col in target_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        stale = np.zeros(len(vals), dtype=bool)
        run_start = 0
        run_len = 0
        prev = np.nan

        for i, v in enumerate(vals):
            skip_zero = col in exclude_zero_for and np.isfinite(v) and v == 0.0
            if np.isfinite(v) and not skip_zero and np.isfinite(prev) and v == prev:
                run_len += 1
            elif np.isfinite(v) and not skip_zero:
                if run_len >= min_run_hours:
                    stale[run_start : run_start + run_len] = True
                run_start = i
                run_len = 1
            else:
                if run_len >= min_run_hours:
                    stale[run_start : run_start + run_len] = True
                run_len = 0
            prev = np.nan if skip_zero else v

        if run_len >= min_run_hours:
            stale[run_start : run_start + run_len] = True
        flags[f"{col}_stale"] = stale

    return flags


def run_quality_checks(
    df: pd.DataFrame,
    *,
    ts_col: str = "timestamp",
    bounds: Mapping[str, tuple[float, float]] = KARACHI_RANGE_BOUNDS,
    max_hourly_delta: Mapping[str, float] = DEFAULT_MAX_HOURLY_DELTA,
    min_stale_hours: int = 12,
) -> QualityReport:
    """Run all Phase 1 quality checks and return a structured `QualityReport`."""
    ts_report = check_timestamp_continuity(df, ts_col=ts_col)
    r_flags = check_physical_ranges(df, bounds=bounds)
    s_flags = check_spikes(df, max_hourly_delta=max_hourly_delta, ts_col=ts_col)
    st_flags = check_stale_runs(df, min_run_hours=min_stale_hours)

    all_flags = pd.concat([r_flags, s_flags, st_flags], axis=1)
    missing_counts = {c: int(df[c].isna().sum()) for c in bounds if c in df.columns}
    return QualityReport(
        timestamp_report=ts_report,
        range_violations={c.replace("_out_of_range", ""): int(r_flags[c].sum()) for c in r_flags.columns},
        spike_violations={c.replace("_spike", ""): int(s_flags[c].sum()) for c in s_flags.columns},
        stale_violations={c.replace("_stale", ""): int(st_flags[c].sum()) for c in st_flags.columns},
        missing_counts=missing_counts,
        flags=all_flags,
    )
