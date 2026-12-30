"""Unit tests for Karachi physical-range, spike, stale, and timestamp continuity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_city_config
from src.data.quality import (
    check_physical_ranges,
    check_spikes,
    check_stale_runs,
    check_timestamp_continuity,
    run_quality_checks,
)


@pytest.mark.parametrize("slug", ["delhi", "karachi"])
def test_physical_range_flags_city_impossible_values(slug: str) -> None:
    cfg = load_city_config(slug)
    df = pd.DataFrame(
        {
            "temperature_c": [25.0, -5.0, 55.0],
            "relative_humidity_pct": [60.0, 105.0, 2.0],
            "pm2_5_ugm3": [40.0, -1.0, 1600.0],
        }
    )
    flags = check_physical_ranges(df, bounds=cfg.quality.range_bounds)
    assert flags["temperature_c_out_of_range"].tolist() == [False, True, True]
    assert flags["relative_humidity_pct_out_of_range"].tolist() == [False, True, True]
    assert flags["pm2_5_ugm3_out_of_range"].tolist() == [False, True, True]


def test_spike_check_respects_circular_wind_and_gaps() -> None:
    ts = pd.to_datetime(
        [
            "2026-12-01T00:00:00Z",
            "2026-12-01T01:00:00Z",
            "2026-12-01T02:00:00Z",
            "2026-12-01T05:00:00Z",  # 3h gap: jump must NOT trigger spike
        ]
    )
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": [20.0, 21.0, 35.0, 10.0],
            "wind_direction_deg": [355.0, 5.0, 180.0, 10.0],
        }
    )
    flags = check_spikes(df, max_hourly_delta={"temperature_c": 10.0, "wind_direction_deg": 45.0})
    assert flags["temperature_c_spike"].tolist() == [False, False, True, False]
    # 355 -> 5 is only 10 deg circular delta (not a spike!); 5 -> 180 is 175 deg (spike!)
    assert flags["wind_direction_deg_spike"].tolist() == [False, False, True, False]


def test_stale_runs_detects_flatline_but_ignores_zero_precip_and_uv() -> None:
    df = pd.DataFrame(
        {
            "temperature_c": [25.0] * 12 + [26.0],
            "precipitation_mm": [0.0] * 13,
            "uv_index": [0.0] * 13,
            "pm2_5_ugm3": [50.0] * 5 + [51.0] * 8,
        }
    )
    flags = check_stale_runs(df, min_run_hours=12)
    assert flags["temperature_c_stale"].sum() == 12
    assert flags["precipitation_mm_stale"].sum() == 0
    assert flags["uv_index_stale"].sum() == 0
    assert flags["pm2_5_ugm3_stale"].sum() == 0


def test_timestamp_continuity_detects_gap_duplicate_and_offset() -> None:
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-01T00:00:00Z",
                "2026-12-01T00:00:00Z",  # duplicate
                "2026-12-01T01:15:00Z",  # non-hourly offset
                "2026-12-01T03:00:00Z",  # missing 02:00Z
            ],
            "temperature_c": [20.0, 20.0, 21.0, 22.0],
        }
    )
    rep = check_timestamp_continuity(df)
    assert rep.is_utc is True
    assert rep.duplicate_count == 1
    assert rep.non_hourly_count == 1
    assert rep.missing_hour_count == 1
    assert pd.Timestamp("2026-12-01T02:00:00Z") in rep.missing_hours


def test_run_quality_checks_clean_dataframe_passes_zero_issues() -> None:
    ts = pd.date_range("2026-12-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": np.linspace(20.0, 29.0, 10),
            "precipitation_mm": np.zeros(10),
            "uv_index": np.zeros(10),
            "pm2_5_ugm3": np.linspace(30.0, 39.0, 10),
        }
    )
    report = run_quality_checks(df)
    assert report.total_issues == 0
