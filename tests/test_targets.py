"""Tests for multi-horizon target shifting (off-by-one) and 24h purged chronological splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.training.targets import build_horizon_targets, time_based_split_with_purge


def test_target_shifting_no_off_by_one_and_forecast_only_flag() -> None:
    ts = pd.date_range("2026-12-01T00:00:00Z", periods=30, freq="h")
    # Distinct monotonic values make any off-by-one error instantly visible.
    vals = np.arange(30, dtype=float)
    precip = np.where(vals == 10, 0.2, 0.0)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "aqi": vals * 10.0,
            "temperature_c": vals,
            "precipitation_mm": precip,
            "relative_humidity_pct": vals,
            "uv_index": vals,
            "wind_speed_kmh": vals,
            "wind_dir_sin": np.zeros(30),
            "wind_dir_cos": np.ones(30),
        }
    )

    out = build_horizon_targets(df)
    # Row t=0 must see value at t=1 for t+1 and value at t=24 for t+24.
    assert out.loc[0, "y_temperature_c_t+1"] == 1.0
    assert out.loc[0, "y_temperature_c_t+24"] == 24.0
    assert out.loc[0, "y_aqi_t+1"] == 10.0
    assert out.loc[0, "y_aqi_t+24"] == 240.0
    # Row t=9 sees rain at t=10 (0.2 > 0.1 mm) for horizon t+1.
    assert out.loc[9, "y_rain_occurrence_t+1"] == 1.0
    assert out.loc[9, "y_rain_occurrence_t+2"] == 0.0
    # Rows 0..5 have all 24 horizons (5+24=29); rows 6..29 (24 rows!) are forecast_only.
    assert out["forecast_only"].sum() == 24
    assert bool(out.loc[5, "forecast_only"]) is False
    assert bool(out.loc[6, "forecast_only"]) is True


def test_time_based_split_enforces_24h_purge_gap() -> None:
    ts = pd.date_range("2026-10-01T00:00:00Z", periods=240, freq="h")
    vals = np.arange(240, dtype=float)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "aqi": vals,
            "temperature_c": vals,
            "precipitation_mm": np.zeros(240),
            "relative_humidity_pct": vals,
            "uv_index": vals,
            "wind_speed_kmh": vals,
            "wind_dir_sin": np.zeros(240),
            "wind_dir_cos": np.ones(240),
        }
    )
    wt = build_horizon_targets(df)
    sp = time_based_split_with_purge(wt, train_frac=0.60, val_frac=0.20, purge_hours=24)

    # Gap between last train input and first val input must be >= 25h (24 full purged hours).
    gap_tv = (sp.val["timestamp"].min() - sp.train["timestamp"].max()).total_seconds() / 3600.0
    gap_vt = (sp.test["timestamp"].min() - sp.val["timestamp"].max()).total_seconds() / 3600.0
    assert gap_tv >= 25.0
    assert gap_vt >= 25.0
    # Verify last train row's furthest target (t+24) never reaches val_start!
    assert sp.train["timestamp"].max() + pd.Timedelta(hours=24) < sp.val["timestamp"].min()
    assert len(sp.forecast_only) == 24
