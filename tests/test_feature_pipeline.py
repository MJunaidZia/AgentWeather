"""Tests for Phase 2 feature pipeline (lookback parity, obs-hour AQICN median, idempotency, partial failures)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.config import load_city_config
from src.data.aqicn import aggregate_aqicn_by_obs_hour
from src.pipelines.feature_pipeline import LIVE_LOOKBACK_HOURS, build_pipeline_tables


def _synthetic_om(hours: int = 24 * 16, start: str = "2026-12-10T00:00:00Z") -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.date_range(start=start, periods=hours, freq="h", tz="UTC")
    i = np.arange(hours, dtype=float)
    w = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_2m": 15.0 + 5.0 * np.sin(i * np.pi / 12.0),
            "relative_humidity_2m": 60.0 + 10.0 * np.cos(i * np.pi / 12.0),
            "precipitation": np.zeros(hours),
            "pressure_msl": np.full(hours, 1015.0),
            "cloud_cover": np.full(hours, 20.0),
            "wind_speed_10m": np.full(hours, 10.0),
            "wind_direction_10m": np.full(hours, 270.0),
        }
    )
    aq = pd.DataFrame(
        {
            "timestamp": ts,
            "us_aqi": 180.0 + 20.0 * np.sin(i * np.pi / 12.0),
            "pm2_5": 110.0 + 15.0 * np.sin(i * np.pi / 12.0),
            "pm10": 170.0 + 15.0 * np.sin(i * np.pi / 12.0),
            "ozone": np.full(hours, 40.0),
            "nitrogen_dioxide": np.full(hours, 35.0),
            "sulphur_dioxide": np.full(hours, 20.0),
            "carbon_monoxide": np.full(hours, 1200.0),
            "uv_index": np.maximum(0.0, 4.0 * np.sin(i * np.pi / 12.0)),
        }
    )
    return w, aq


def test_live_lookback_at_least_336h_and_matches_backfill_imputation() -> None:
    assert LIVE_LOOKBACK_HOURS >= 336
    cfg = load_city_config("delhi")
    w, aq = _synthetic_om(hours=24 * 16)
    # Create an 8-hour gap (triggers Tier 3 14-day trailing same-hour median!) near the end.
    gap_start = 24 * 15 + 2
    gap_end = 24 * 15 + 9
    w.loc[gap_start:gap_end, "temperature_2m"] = np.nan

    ing = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    # 1. Full backfill run
    _, fused_bf, feat_bf, _ = build_pipeline_tables(
        city_cfg=cfg, om_weather=w, om_aq=aq, ingested_at_utc=ing
    )

    # 2. Live run: pass ONLY the last 24h newly fetched + 336h trailing history from fused_bf
    cutoff_new = w["timestamp"].iloc[24 * 15]
    w_new = w[w["timestamp"] >= cutoff_new].copy()
    aq_new = aq[aq["timestamp"] >= cutoff_new].copy()
    hist_lookback = fused_bf[
        (fused_bf["timestamp"] >= cutoff_new - pd.Timedelta(hours=LIVE_LOOKBACK_HOURS))
        & (fused_bf["timestamp"] < cutoff_new)
    ].copy()
    # Strip imputation flags from history? No, pipeline handles raw canonical values cleanly:
    hist_raw = hist_lookback.copy()
    hist_raw["om_temperature_c"] = hist_raw["temperature_c"]
    hist_raw["om_relative_humidity_pct"] = hist_raw["relative_humidity_pct"]
    hist_raw["om_precipitation_mm"] = hist_raw["precipitation_mm"]
    hist_raw["om_pressure_hpa"] = hist_raw["pressure_hpa"]
    hist_raw["om_cloud_cover_pct"] = hist_raw["cloud_cover_pct"]
    hist_raw["om_wind_speed_kmh"] = hist_raw["wind_speed_kmh"]
    hist_raw["om_wind_direction_deg"] = hist_raw["wind_direction_deg"]
    hist_raw["om_uv_index"] = hist_raw["uv_index"]
    hist_raw["om_us_aqi"] = hist_raw["aqi"]
    for pc in ("pm2_5_ugm3", "pm10_ugm3", "o3_ugm3", "no2_ugm3", "so2_ugm3", "co_ugm3"):
        hist_raw[f"om_{pc}"] = hist_raw[pc]

    _, fused_live, feat_live, _ = build_pipeline_tables(
        city_cfg=cfg,
        om_weather=w_new,
        om_aq=aq_new,
        history_fused=hist_raw,
        ingested_at_utc=ing,
        emit_from_utc=cutoff_new,
    )

    bf_slice = fused_bf[fused_bf["timestamp"] >= cutoff_new].reset_index(drop=True)
    pd.testing.assert_series_equal(bf_slice["temperature_c"], fused_live["temperature_c"], check_exact=False, atol=1e-9)
    pd.testing.assert_series_equal(bf_slice["temperature_c_was_imputed"], fused_live["temperature_c_was_imputed"])

    feat_bf_slice = feat_bf[feat_bf["timestamp"] >= cutoff_new].reset_index(drop=True)
    pd.testing.assert_series_equal(feat_bf_slice["aqi_lag_24h"], feat_live["aqi_lag_24h"])


def test_aqicn_ground_truth_never_mixes_different_obs_hours() -> None:
    now = datetime(2026, 12, 30, 6, 0, tzinfo=timezone.utc)
    readings = [
        {"station_idx": 10111, "observed_at_utc": pd.Timestamp("2026-12-30T01:00:00Z"), "aqicn_aqi": 100.0, "aqicn_iaqi_pm25": 100.0},
        {"station_idx": 2554, "observed_at_utc": pd.Timestamp("2026-12-30T05:00:00Z"), "aqicn_aqi": 200.0, "aqicn_iaqi_pm25": 200.0},
        {"station_idx": 10705, "observed_at_utc": pd.Timestamp("2026-12-30T05:00:00Z"), "aqicn_aqi": 220.0, "aqicn_iaqi_pm25": 220.0},
    ]
    df = aggregate_aqicn_by_obs_hour(readings, now_utc=now, max_age_hours=6.0)
    assert len(df) == 2
    r1 = df[df["timestamp"] == pd.Timestamp("2026-12-30T01:00:00Z")].iloc[0]
    r5 = df[df["timestamp"] == pd.Timestamp("2026-12-30T05:00:00Z")].iloc[0]
    assert r1["aqicn_gt_median_aqi"] == 100.0
    assert r1["aqicn_gt_station_count"] == 1
    assert r5["aqicn_gt_median_aqi"] == 210.0
    assert r5["aqicn_gt_station_count"] == 2


def test_partial_source_failure_logs_error_row_and_keeps_raw_key_intact() -> None:
    cfg = load_city_config("delhi")
    w, aq = _synthetic_om(hours=48)
    ing = datetime(2026, 12, 12, 0, 15, tzinfo=timezone.utc)
    aqicn_r = [
        {"station_idx": 10111, "observed_at_utc": pd.Timestamp("2026-12-11T19:00:00Z"), "aqicn_aqi": 177.0, "aqicn_iaqi_pm25": 177.0}
    ]
    raw_df, _, _, summary = build_pipeline_tables(
        city_cfg=cfg,
        om_weather=w,
        om_aq=aq,
        aqicn_parsed_readings=aqicn_r,
        source_errors={"openweather_weather": "Timeout"},
        ingested_at_utc=ing,
    )
    assert summary["source_errors"] == {"openweather_weather": "Timeout"}
    ow_err = raw_df[raw_df["source"] == "openweather_weather"]
    assert len(ow_err) == 1
    assert "error:" in ow_err.iloc[0]["raw_status"]
    assert pd.isna(ow_err.iloc[0]["temperature_c"])

    # AQICN snapshot_hour (00:00Z) != obs_time (19:00Z) -> age_hours_at_ingest frozen at ~5.25h!
    aq_row = raw_df[raw_df["source"] == "aqicn_10111"].iloc[0]
    assert aq_row["snapshot_hour"] == pd.Timestamp("2026-12-12T00:00:00Z")
    assert aq_row["obs_time"] == pd.Timestamp("2026-12-11T19:00:00Z")
    assert aq_row["age_hours_at_ingest"] == pytest.approx(5.25)
    assert bool(aq_row["is_fresh"]) is True


def test_delta_write_6h_is_idempotent_and_matches_full_write() -> None:
    cfg = load_city_config("delhi")
    w, aq = _synthetic_om(hours=24 * 16)
    ing = datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc)
    emit_to = pd.Timestamp(w["timestamp"].iloc[-1])
    emit_from = emit_to - pd.Timedelta(hours=5)  # 6 newest hours

    _, fused_full, feat_full, _ = build_pipeline_tables(
        city_cfg=cfg, om_weather=w, om_aq=aq, ingested_at_utc=ing
    )
    _, fused_delta1, feat_delta1, _ = build_pipeline_tables(
        city_cfg=cfg, om_weather=w, om_aq=aq, ingested_at_utc=ing, emit_from_utc=emit_from, emit_to_utc=emit_to
    )
    _, fused_delta2, feat_delta2, _ = build_pipeline_tables(
        city_cfg=cfg, om_weather=w, om_aq=aq, ingested_at_utc=ing, emit_from_utc=emit_from, emit_to_utc=emit_to
    )

    assert len(fused_delta1) == 6
    assert len(feat_delta1) == 6
    pd.testing.assert_frame_equal(fused_delta1, fused_delta2)
    pd.testing.assert_frame_equal(feat_delta1, feat_delta2)

    full_slice = fused_full[fused_full["timestamp"] >= emit_from].reset_index(drop=True)
    feat_slice = feat_full[feat_full["timestamp"] >= emit_from].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_slice, fused_delta1)
    pd.testing.assert_frame_equal(feat_slice, feat_delta1)
