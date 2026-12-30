"""Unit tests for timestamp alignment, unit conversions, and multi-source fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.fusion import (
    align_hourly_utc,
    circular_abs_diff_deg,
    convert_wind_ms_to_kmh,
    fuse_hourly_sources,
    sincos_to_wind_deg,
    wind_deg_to_sincos,
)


def test_align_hourly_utc_converts_tz_and_deduplicates() -> None:
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-01T05:00:00+05:00",  # == 00:00Z
                "2026-12-01T00:00:00+00:00",  # duplicate 00:00Z
                "2026-12-01T01:00:00+00:00",
            ],
            "temperature_c": [20.0, 22.0, 24.0],
        }
    )
    out = align_hourly_utc(df, dedupe_strategy="keep_last")
    assert len(out) == 2
    assert str(out["timestamp"].dt.tz) == "UTC"
    assert out.iloc[0]["temperature_c"] == 22.0

    out_mean = align_hourly_utc(df, dedupe_strategy="mean")
    assert out_mean.iloc[0]["temperature_c"] == 21.0


def test_align_hourly_utc_preserves_interval_ending_sum_convention() -> None:
    # A sub-hourly timestamp 12:15Z:
    # - instantaneous temperature rounds to 12:00Z
    # - interval-ending precipitation sum (preceding 1h) ceils to 13:00Z so it never leaks into 12:00Z!
    df = pd.DataFrame(
        {
            "timestamp": ["2026-12-01T12:15:00Z"],
            "temperature_c": [27.5],
            "precipitation_mm": [3.2],
        }
    )
    out = align_hourly_utc(df)
    ts_12 = pd.Timestamp("2026-12-01T12:00:00Z")
    ts_13 = pd.Timestamp("2026-12-01T13:00:00Z")

    row_12 = out[out["timestamp"] == ts_12].iloc[0]
    row_13 = out[out["timestamp"] == ts_13].iloc[0]
    assert row_12["temperature_c"] == pytest.approx(27.5)
    assert pd.isna(row_12["precipitation_mm"])
    assert pd.isna(row_13["temperature_c"])
    assert row_13["precipitation_mm"] == pytest.approx(3.2)


def test_unit_conversion_and_wind_sincos_roundtrip() -> None:
    assert convert_wind_ms_to_kmh(10.0) == pytest.approx(36.0)
    deg = pd.Series([0.0, 90.0, 180.0, 270.0, 359.0, np.nan])
    s, c = wind_deg_to_sincos(deg)
    back = sincos_to_wind_deg(s, c)
    for i in range(5):
        assert circular_abs_diff_deg(float(deg.iloc[i]), float(back.iloc[i])) < 1e-9
    assert pd.isna(back.iloc[5])


def test_fuse_preserves_raw_sources_drops_pop_and_tracks_source_used() -> None:
    ts = pd.date_range("2026-12-01T00:00:00Z", periods=4, freq="h")
    om_w = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_2m": [20.0, 21.0, 22.0, 23.0],
            "relative_humidity_2m": [60.0, 62.0, 64.0, 66.0],
            "precipitation": [0.0, 0.5, 0.0, 0.0],
            "pressure_msl": [1013.0, 1013.0, 1012.0, 1012.0],
            "cloud_cover": [10.0, 20.0, 30.0, 40.0],
            "wind_speed_10m": [12.0, 14.0, 10.0, 8.0],
            "wind_direction_10m": [350.0, 10.0, 20.0, 30.0],
            "precipitation_probability": [5.0, 80.0, 10.0, 0.0],  # MUST be dropped
        }
    )
    om_aq = pd.DataFrame(
        {
            "timestamp": ts,
            "us_aqi": [95.0, 102.0, 110.0, 105.0],
            "pm2_5": [30.0, 38.0, 42.0, 36.0],
            "pm10": [60.0, 70.0, 75.0, 68.0],
            "ozone": [50.0, 55.0, 60.0, 52.0],
            "nitrogen_dioxide": [20.0, 22.0, 25.0, 21.0],
            "sulphur_dioxide": [8.0, 9.0, 10.0, 8.0],
            "carbon_monoxide": [350.0, 380.0, 400.0, 370.0],
            "uv_index": [0.0, 0.0, 1.2, 3.4],
        }
    )
    ow_aq = pd.DataFrame(
        {
            "timestamp": ts,
            "ow_aqi_1_5": [3.0, 4.0, 4.0, 3.0],
            "pm2_5_ugm3": [45.0, 50.0, 52.0, 48.0],
        }
    )
    ow_w = pd.DataFrame(
        {
            "timestamp": pd.Series(["2026-12-01T01:15:00Z"]),
            "temperature_c": [21.8],
            "wind_speed_ms": [5.0],  # -> 18.0 km/h
            "rain_1h_mm": [0.4],     # interval-ending -> 02:00Z!
        }
    )
    aqicn = pd.DataFrame(
        {
            "observed_at_utc": pd.Series(["2026-12-01T01:00:00Z"]),
            "station_idx": [10111],
            "aqicn_aqi": [155.0],
        }
    )

    fused = fuse_hourly_sources(
        om_w,
        om_aq,
        ow_air_pollution=ow_aq,
        ow_weather=ow_w,
        aqicn_readings=aqicn,
        aqicn_station_label="qa_aqicn_10111",
    )

    # Forbidden precipitation_probability must never appear.
    assert not any("precipitation_probability" in c.lower() or c.lower() == "pop" for c in fused.columns)
    # Canonical weather comes strictly from Open-Meteo (not overwritten by OpenWeather).
    assert fused.loc[1, "temperature_c"] == pytest.approx(21.0)
    assert fused.loc[1, "ow_temperature_c"] == pytest.approx(21.8)
    assert fused.loc[1, "ow_wind_speed_kmh"] == pytest.approx(18.0)
    # Interval-ending ow_rain_1h_mm from 01:15Z landed at 02:00Z, NOT 01:00Z!
    assert pd.isna(fused.loc[1, "ow_rain_1h_mm"])
    assert fused.loc[2, "ow_rain_1h_mm"] == pytest.approx(0.4)
    # Raw columns preserved alongside canonical columns.
    assert "om_pm2_5_ugm3" in fused.columns
    assert "ow_pm2_5_ugm3" in fused.columns
    assert "ow_aqi_1_5" in fused.columns
    assert "om_us_aqi" in fused.columns
    assert fused.loc[1, "aqicn_aqi"] == pytest.approx(155.0)
    assert fused.loc[1, "aqi"] == pytest.approx(102.0)  # default: Open-Meteo us_aqi
    assert fused.loc[1, "aqi_source_used"] == "openmeteo_us_aqi"
    assert "aqi_epa2024_from_openmeteo" in fused.columns
    assert "qa_aqicn_10111" in fused.loc[1, "source_used"]
