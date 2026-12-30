"""Unit tests for strictly causal imputation policy (no future leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.fusion import circular_abs_diff_deg, wind_deg_to_sincos
from src.data.imputation import apply_causal_imputation

TEST_LAT = 28.6139
TEST_LON = 77.2090


def _make_base_frame(hours: int = 24 * 16, start: str = "2026-12-01T00:00:00Z") -> pd.DataFrame:
    ts = pd.date_range(start=start, periods=hours, freq="h", tz="UTC")
    hour_of_day = ts.hour.to_numpy(dtype=float)
    temp = 22.0 + 5.0 * np.sin((hour_of_day - 4.0) * np.pi / 12.0)
    precip = np.zeros(hours, dtype=float)
    uv = np.maximum(0.0, 7.0 * np.sin((hour_of_day - 2.0) * np.pi / 12.0))
    wind_deg = np.full(hours, 270.0)
    w_sin, w_cos = wind_deg_to_sincos(pd.Series(wind_deg))
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": temp,
            "precipitation_mm": precip,
            "uv_index": uv,
            "wind_direction_deg": wind_deg,
            "wind_dir_sin": w_sin.to_numpy(),
            "wind_dir_cos": w_cos.to_numpy(),
        }
    )


def test_imputation_tiers_1_2_3_and_max_gap() -> None:
    df = _make_base_frame(hours=24 * 16)
    # Place distinct gaps starting well after day 14 so past same-hour history exists.
    # Tier 1: 2h gap at idx 340..341
    df.loc[340:341, "temperature_c"] = np.nan
    # Tier 2: 4h gap at idx 345..348
    df.loc[345:348, "temperature_c"] = np.nan
    # Tier 3: 10h gap at idx 352..361 (first 2=tier1, next 4=tier2, last 4=tier3)
    df.loc[352:361, "temperature_c"] = np.nan

    # Tier 4 (>24h): fresh frame with 26h gap
    df_long = _make_base_frame(hours=24 * 17)
    df_long.loc[340:365, "temperature_c"] = np.nan

    res = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)
    assert res.loc[340, "temperature_c_impute_method"] == "tier1_ffill"
    assert res.loc[341, "temperature_c_impute_method"] == "tier1_ffill"
    assert bool(res.loc[340, "temperature_c_was_imputed"]) is True

    assert res.loc[347, "temperature_c_impute_method"] == "tier2_past_same_hour_mean"
    assert res.loc[348, "temperature_c_impute_method"] == "tier2_past_same_hour_mean"

    assert res.loc[359, "temperature_c_impute_method"] == "tier3_past_same_hour_median"
    assert res.loc[361, "temperature_c_impute_method"] == "tier3_past_same_hour_median"

    res_long = apply_causal_imputation(df_long, lat=TEST_LAT, lon=TEST_LON)
    assert res_long.loc[364, "temperature_c_impute_method"] == "unimputed_max_gap"
    assert pd.isna(res_long.loc[364, "temperature_c"])
    assert bool(res_long.loc[364, "temperature_c_was_imputed"]) is False


def test_start_of_series_gap_never_backfills() -> None:
    df = _make_base_frame(hours=48)
    df.loc[0:2, "temperature_c"] = np.nan
    res = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)
    for i in (0, 1, 2):
        assert pd.isna(res.loc[i, "temperature_c"])
        assert bool(res.loc[i, "temperature_c_was_imputed"]) is False
        assert res.loc[i, "temperature_c_impute_method"] == "unimputed_start_gap"


def test_precipitation_never_interpolated_or_filled() -> None:
    df = _make_base_frame(hours=24)
    df.loc[5:6, "precipitation_mm"] = np.nan
    df.loc[4, "precipitation_mm"] = 2.0
    df.loc[7, "precipitation_mm"] = 6.0

    res = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)
    assert pd.isna(res.loc[5, "precipitation_mm"])
    assert pd.isna(res.loc[6, "precipitation_mm"])
    assert bool(res.loc[5, "precipitation_mm_was_imputed"]) is False
    assert res.loc[5, "precipitation_mm_impute_method"] == "unimputed_precip_policy"


def test_uv_night_imputed_to_zero_even_at_start_of_series() -> None:
    # 20:00 UTC == 01:00 PKT (night in Karachi)
    df = _make_base_frame(hours=6, start="2026-12-21T19:00:00Z")
    df.loc[0:2, "uv_index"] = np.nan
    res = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)
    for i in (0, 1, 2):
        assert res.loc[i, "uv_index"] == 0.0
        assert bool(res.loc[i, "uv_index_was_imputed"]) is True
        assert res.loc[i, "uv_index_impute_method"] == "night_zero"


def test_wind_direction_wraparound_uses_sincos() -> None:
    # Alternating 350 and 10 deg -> circular mean is 0 deg (North), NOT 180 deg (South)!
    df = _make_base_frame(hours=24 * 8)
    for day in range(7):
        idx = day * 24 + 5
        deg = 350.0 if day % 2 == 0 else 10.0
        s, c = wind_deg_to_sincos(pd.Series([deg]))
        df.loc[idx, "wind_direction_deg"] = deg
        df.loc[idx, "wind_dir_sin"] = float(s.iloc[0])
        df.loc[idx, "wind_dir_cos"] = float(c.iloc[0])

    # Create a 4h gap ending on day 7 hour 5 (index 7*24+5 = 173 -> Tier 2 past same-hour mean!)
    gap_start = 7 * 24 + 2
    gap_end = 7 * 24 + 5
    df.loc[gap_start:gap_end, ["wind_direction_deg", "wind_dir_sin", "wind_dir_cos"]] = np.nan

    res = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)
    imputed_deg = float(res.loc[gap_end, "wind_direction_deg"])
    # Must be close to 0 / 360 (North), nowhere near 180 (South)!
    assert circular_abs_diff_deg(imputed_deg, 0.0) < 15.0
    assert circular_abs_diff_deg(imputed_deg, 180.0) > 160.0
    assert np.hypot(res.loc[gap_end, "wind_dir_sin"], res.loc[gap_end, "wind_dir_cos"]) == pytest.approx(1.0)


def test_no_future_leakage_strictly_causal() -> None:
    df = _make_base_frame(hours=24 * 16)
    t_check = 350
    df.loc[348:350, "temperature_c"] = np.nan  # Tier 2 gap ending at t_check
    df.loc[349:350, "wind_direction_deg"] = np.nan
    df.loc[349:350, "wind_dir_sin"] = np.nan
    df.loc[349:350, "wind_dir_cos"] = np.nan

    res_orig = apply_causal_imputation(df, lat=TEST_LAT, lon=TEST_LON)

    # Radically mutate ALL rows strictly after t_check.
    df_future = df.copy()
    df_future.loc[t_check + 1 :, "temperature_c"] = 999.0
    df_future.loc[t_check + 1 :, "wind_direction_deg"] = 180.0
    df_future.loc[t_check + 1 :, "wind_dir_sin"] = 0.0
    df_future.loc[t_check + 1 :, "wind_dir_cos"] = -1.0

    res_future = apply_causal_imputation(df_future, lat=TEST_LAT, lon=TEST_LON)

    cols = ["temperature_c", "wind_direction_deg", "wind_dir_sin", "wind_dir_cos", "uv_index"]
    pd.testing.assert_frame_equal(
        res_orig.loc[:t_check, cols],
        res_future.loc[:t_check, cols],
    )
