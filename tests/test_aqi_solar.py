"""Unit tests for EPA 2024 AQI calculator and pure-Python solar elevation helper."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.data.aqi import (
    compute_hourly_us_aqi_series,
    compute_us_aqi_2024,
    cross_check_aqi_qa,
    pm_nowcast_causal,
    pm_nowcast_single,
)
from src.data.solar import convert_utc_to_local, is_night_utc, solar_elevation_deg


def test_pm25_2024_breakpoints_key_boundaries() -> None:
    # May 2024 rule: Good upper bound is 9.0 (NOT legacy 12.0!).
    aqi_9, subs_9 = compute_us_aqi_2024(pm2_5_ugm3=9.0)
    assert aqi_9 == 50.0
    assert subs_9["pm2_5"] == 50.0

    aqi_91, _ = compute_us_aqi_2024(pm2_5_ugm3=9.1)
    assert aqi_91 == 51.0

    aqi_354, _ = compute_us_aqi_2024(pm2_5_ugm3=35.4)
    assert aqi_354 == 100.0

    aqi_1254, _ = compute_us_aqi_2024(pm2_5_ugm3=125.4)
    assert aqi_1254 == 200.0

    aqi_2254, _ = compute_us_aqi_2024(pm2_5_ugm3=225.4)
    assert aqi_2254 == 300.0

    aqi_3254, _ = compute_us_aqi_2024(pm2_5_ugm3=325.4)
    assert aqi_3254 == 500.0

    # Above max caps at 500.
    aqi_cap, _ = compute_us_aqi_2024(pm2_5_ugm3=600.0)
    assert aqi_cap == 500.0


def test_aqi_returns_max_subindex_across_pollutants() -> None:
    aqi, subs = compute_us_aqi_2024(pm2_5_ugm3=20.0, pm10_ugm3=200.0)
    assert "pm2_5" in subs and "pm10" in subs
    assert aqi == subs["pm10"]
    assert aqi > subs["pm2_5"]


def test_nowcast_is_strictly_causal() -> None:
    s1 = pd.Series([20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0])
    s2 = s1.copy()
    s2.iloc[6:] = 500.0

    nc1 = pm_nowcast_causal(s1)
    nc2 = pm_nowcast_causal(s2)
    pd.testing.assert_series_equal(nc1.iloc[:6], nc2.iloc[:6])


def test_nowcast_handles_stable_and_rapid_change() -> None:
    stable = [50.0] * 12
    assert pm_nowcast_single(stable) == pytest.approx(50.0)

    # Rapid jump weights recent hour heavily (weight floor = 0.5).
    rapid = [10.0] * 11 + [100.0]
    nc = pm_nowcast_single(rapid)
    assert nc is not None
    assert nc > 50.0


def test_hourly_us_aqi_series_dominant_pollutant_and_causality() -> None:
    ts = pd.date_range("2026-12-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "pm2_5_ugm3": [40.0] * 10,
            "pm10_ugm3": [50.0] * 10,
            "o3_ugm3": [60.0] * 10,
            "no2_ugm3": [20.0] * 10,
            "so2_ugm3": [10.0] * 10,
            "co_ugm3": [400.0] * 10,
        }
    )
    res1 = compute_hourly_us_aqi_series(df)
    assert (res1["aqi_epa2024"] > 100.0).all()
    assert (res1["aqi_epa2024_dominant"] == "pm2_5").all()

    df_mut = df.copy()
    df_mut.loc[5:, "pm2_5_ugm3"] = 300.0
    res2 = compute_hourly_us_aqi_series(df_mut)
    pd.testing.assert_frame_equal(res1.iloc[:5], res2.iloc[:5])


def test_hourly_us_aqi_pm_averaging_modes_match_causal_semantics() -> None:
    ts = pd.date_range("2026-12-01", periods=30, freq="h", tz="UTC")
    # Constant 35.4 ug/m3 for 24h then jump to 125.4 ug/m3:
    # - shifted_24h at index 24 sees ONLY the previous 24h (35.4 -> AQI 100)
    # - trailing_24h at index 24 includes index 24 (mean > 35.4 -> AQI > 100)
    # - nowcast_12h jumps much higher immediately
    pm25 = [35.4] * 24 + [125.4] * 6
    df = pd.DataFrame({"timestamp": ts, "pm2_5_ugm3": pm25})

    r_shift = compute_hourly_us_aqi_series(df, pm_averaging="shifted_24h")
    r_trail = compute_hourly_us_aqi_series(df, pm_averaging="trailing_24h")
    r_nc = compute_hourly_us_aqi_series(df, pm_averaging="nowcast_12h")

    assert r_shift.loc[24, "aqi_epa2024_pm2_5"] == 100.0
    assert r_trail.loc[24, "aqi_epa2024_pm2_5"] > 100.0
    assert r_nc.loc[24, "aqi_epa2024_pm2_5"] > r_trail.loc[24, "aqi_epa2024_pm2_5"]

    with pytest.raises(ValueError):
        compute_hourly_us_aqi_series(df, pm_averaging="bad_mode")


@pytest.mark.parametrize(
    ("lat", "lon", "tz_name", "expected_offset_min"),
    [
        (28.6139, 77.2090, "Asia/Kolkata", 330),
        (24.8607, 67.0011, "Asia/Karachi", 300),
    ],
)
def test_solar_elevation_and_local_tz_for_both_cities(
    lat: float,
    lon: float,
    tz_name: str,
    expected_offset_min: int,
) -> None:
    noon_utc = datetime(2026, 6, 21, 7, 0, tzinfo=timezone.utc)
    midnight_utc = datetime(2026, 12, 21, 20, 0, tzinfo=timezone.utc)

    assert solar_elevation_deg(noon_utc, lat=lat, lon=lon) > 65.0
    assert is_night_utc(noon_utc, lat=lat, lon=lon) is False

    assert solar_elevation_deg(midnight_utc, lat=lat, lon=lon) < -40.0
    assert is_night_utc(midnight_utc, lat=lat, lon=lon) is True

    local = convert_utc_to_local(pd.Series([pd.Timestamp(noon_utc)]), tz_name)
    assert int(local.iloc[0].utcoffset().total_seconds() // 60) == expected_offset_min


def test_cross_check_aqi_qa_warns_above_five() -> None:
    ok_res = cross_check_aqi_qa(pd.Series([150.0] * 48), pd.Series([148.0] * 48))
    assert ok_res["warning"] is False
    assert ok_res["mean_abs_diff"] == 2.0

    warn_res = cross_check_aqi_qa(pd.Series([150.0] * 48), pd.Series([142.0] * 48))
    assert warn_res["warning"] is True
    assert warn_res["mean_abs_diff"] == 8.0
