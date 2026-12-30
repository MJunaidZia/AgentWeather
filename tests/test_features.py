"""Unit tests for strictly past-only feature engineering (`src/features/engineering.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import build_features_hourly


def _sample_fused(hours: int = 80) -> pd.DataFrame:
    ts = pd.date_range("2026-12-01T00:00:00Z", periods=hours, freq="h")
    idx = np.arange(hours, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "aqi": 150.0 + idx,
            "temperature_c": 15.0 + 5.0 * np.sin(idx * np.pi / 12.0),
            "relative_humidity_pct": 60.0 + 10.0 * np.cos(idx * np.pi / 12.0),
            "precipitation_mm": np.where(idx % 20 == 0, 0.5, 0.0),
            "pressure_hpa": 1015.0 + np.sin(idx * np.pi / 24.0),
            "cloud_cover_pct": np.full(hours, 25.0),
            "uv_index": np.maximum(0.0, 5.0 * np.sin(idx * np.pi / 12.0)),
            "wind_speed_kmh": 8.0 + 2.0 * np.cos(idx * np.pi / 6.0),
            "wind_dir_sin": np.zeros(hours),
            "wind_dir_cos": np.ones(hours),
            "pm2_5_ugm3": 100.0 + idx * 0.5,
            "pm10_ugm3": 160.0 + idx * 0.5,
            "o3_ugm3": 40.0 + np.sin(idx * np.pi / 12.0) * 10.0,
            "no2_ugm3": 50.0 + np.cos(idx * np.pi / 12.0) * 10.0,
            "so2_ugm3": np.full(hours, 20.0),
            "co_ugm3": np.full(hours, 1200.0),
        }
    )


def test_feature_correctness_rain_flag_and_local_cyclical_offsets() -> None:
    df = _sample_fused(60)
    f_delhi = build_features_hourly(df, city_slug="delhi", display_timezone="Asia/Kolkata")
    f_khi = build_features_hourly(df, city_slug="karachi", display_timezone="Asia/Karachi")

    # UTC 00:00 == 05:30 IST (Delhi) vs 05:00 PKT (Karachi) -> different hour_sin/cos!
    assert f_delhi.loc[0, "hour_sin"] == pytest.approx(np.sin(2 * np.pi * 5.5 / 24.0))
    assert f_khi.loc[0, "hour_sin"] == pytest.approx(np.sin(2 * np.pi * 5.0 / 24.0))
    assert abs(f_delhi.loc[0, "hour_sin"] - f_khi.loc[0, "hour_sin"]) > 1e-3

    # Exact lag, rolling, ROC, and binary rain_occurrence (> 0.1 mm)
    assert f_delhi.loc[48, "aqi_lag_24h"] == pytest.approx(f_delhi.loc[24, "aqi"])
    assert f_delhi.loc[48, "aqi_lag_48h"] == pytest.approx(f_delhi.loc[0, "aqi"])
    assert f_delhi.loc[48, "aqi_roc_3h"] == pytest.approx(3.0)
    assert f_delhi.loc[48, "aqi_roll_mean_3h"] == pytest.approx(df.loc[46:48, "aqi"].mean())
    assert f_delhi.loc[0, "rain_occurrence"] == 1.0
    assert f_delhi.loc[1, "rain_occurrence"] == 0.0
    assert "ingested_at" in f_delhi.columns
    assert not any("aqicn" in c.lower() or "precipitation_probability" in c.lower() for c in f_delhi.columns)


def test_features_have_zero_future_leakage() -> None:
    df1 = _sample_fused(72)
    df2 = df1.copy()
    t = 55
    df2.loc[t + 1 :, ["aqi", "temperature_c", "pm2_5_ugm3", "precipitation_mm"]] = 999.0

    f1 = build_features_hourly(df1, city_slug="delhi", display_timezone="Asia/Kolkata", ingested_at_utc=pd.Timestamp("2026-12-30T00:00:00Z"))
    f2 = build_features_hourly(df2, city_slug="delhi", display_timezone="Asia/Kolkata", ingested_at_utc=pd.Timestamp("2026-12-30T00:00:00Z"))
    pd.testing.assert_frame_equal(f1.iloc[: t + 1], f2.iloc[: t + 1])


def test_missing_precip_keeps_rain_occurrence_nan() -> None:
    df = _sample_fused(10)
    df.loc[3, "precipitation_mm"] = np.nan
    feats = build_features_hourly(df, city_slug="delhi", display_timezone="Asia/Kolkata")
    assert pd.isna(feats.loc[3, "rain_occurrence"])
