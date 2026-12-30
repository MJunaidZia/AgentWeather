"""Idempotent live & backfill feature pipeline writing to Hopsworks Feature Store.

CLI usage:
    python -m src.pipelines.feature_pipeline --mode live
    python -m src.pipelines.feature_pipeline --mode live --dry-run
    python -m src.pipelines.feature_pipeline --mode backfill --start 2026-12-01 --end 2026-12-30

Key invariants:
- `LIVE_LOOKBACK_HOURS = max(IMPUTATION_MAX_LOOKBACK_HOURS=336, FEATURE_MAX_LOOKBACK_HOURS=48) = 336h`.
- `raw_observations` PK = `(city, source, snapshot_hour)` preserves exact ingestion snapshots
  and freezes AQICN `age_hours_at_ingest` alongside `obs_time`.
- Ground-truth `aqicn_gt_median_aqi` is computed strictly across fresh stations sharing the
  SAME observation hour (`obs_time` floored UTC), never mixed across hours.
- `fused_hourly` and `features_hourly` carry `ingested_at` (UTC) for revision auditing.
- Partial upstream API failures are logged and flagged (`raw_status="error"`), never fabricated.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.config import CityConfig, load_city_config
from src.data.aqi import cross_check_aqi_qa
from src.data.aqicn import AqicnClient, aggregate_aqicn_by_obs_hour, parse_station_reading
from src.data.fusion import OM_AQ_COLUMN_MAP, OM_WEATHER_COLUMN_MAP, align_hourly_utc, fuse_hourly_sources
from src.data.imputation import apply_causal_imputation
from src.data.openmeteo import OpenMeteoClient, parse_hourly_series
from src.data.openweather import OpenWeatherClient, parse_air_pollution, parse_current_weather
from src.data.quality import run_quality_checks
from src.features.engineering import FEATURE_MAX_LOOKBACK_HOURS, build_features_hourly
from src.utils.hopsworks_conn import connect_hopsworks, normalize_hopsworks_utc_timestamps

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
IMPUTATION_MAX_LOOKBACK_HOURS = 14 * 24  # Tier 3 trailing 14-day same-hour median = 336h
LIVE_LOOKBACK_HOURS = max(IMPUTATION_MAX_LOOKBACK_HOURS, FEATURE_MAX_LOOKBACK_HOURS)

FG_RAW = ("raw_observations", 1)
FG_FUSED = ("fused_hourly", 1)
FG_FEATURES = ("features_hourly", 1)

RAW_METRIC_COLS: tuple[str, ...] = (
    "temperature_c",
    "relative_humidity_pct",
    "precipitation_mm",
    "pressure_hpa",
    "cloud_cover_pct",
    "wind_speed_kmh",
    "wind_direction_deg",
    "uv_index",
    "us_aqi",
    "pm2_5_ugm3",
    "pm10_ugm3",
    "o3_ugm3",
    "no2_ugm3",
    "so2_ugm3",
    "co_ugm3",
    "ow_aqi_1_5",
    "aqicn_aqi",
    "aqicn_iaqi_pm25",
    "aqicn_iaqi_pm10",
    "aqicn_iaqi_o3",
    "aqicn_iaqi_no2",
    "aqicn_iaqi_so2",
    "aqicn_iaqi_co",
)

FUSED_STORE_COLS: tuple[str, ...] = (
    "city",
    "timestamp",
    "temperature_c",
    "relative_humidity_pct",
    "precipitation_mm",
    "pressure_hpa",
    "cloud_cover_pct",
    "wind_speed_kmh",
    "wind_direction_deg",
    "wind_dir_sin",
    "wind_dir_cos",
    "uv_index",
    "pm2_5_ugm3",
    "pm10_ugm3",
    "o3_ugm3",
    "no2_ugm3",
    "so2_ugm3",
    "co_ugm3",
    "aqi",
    "aqi_epa2024_from_openmeteo",
    "aqi_qa_warning",
    "aqicn_gt_median_aqi",
    "aqicn_gt_station_count",
    "aqicn_gt_outlier_ids",
    "ow_temperature_c",
    "ow_pm2_5_ugm3",
    "ow_aqi_1_5",
    "temperature_c_was_imputed",
    "relative_humidity_pct_was_imputed",
    "precipitation_mm_was_imputed",
    "pressure_hpa_was_imputed",
    "cloud_cover_pct_was_imputed",
    "wind_speed_kmh_was_imputed",
    "wind_dir_sin_was_imputed",
    "wind_dir_cos_was_imputed",
    "uv_index_was_imputed",
    "pm2_5_ugm3_was_imputed",
    "pm10_ugm3_was_imputed",
    "o3_ugm3_was_imputed",
    "no2_ugm3_was_imputed",
    "so2_ugm3_was_imputed",
    "co_ugm3_was_imputed",
    "aqi_was_imputed",
    "source_used",
    "quality_flag_count",
    "ingested_at",
)


def build_raw_observations_table(
    *,
    city_slug: str,
    ingested_at_utc: pd.Timestamp,
    snapshot_hour_utc: pd.Timestamp,
    om_weather: pd.DataFrame | None = None,
    om_aq: pd.DataFrame | None = None,
    ow_weather: pd.DataFrame | None = None,
    ow_aq: pd.DataFrame | None = None,
    aqicn_parsed_readings: list[dict[str, Any]] | None = None,
    source_errors: dict[str, str] | None = None,
    max_age_hours: float = 6.0,
) -> pd.DataFrame:
    """Build normalized `raw_observations` rows keyed by `(city, source, snapshot_hour)`."""
    rows: list[dict[str, Any]] = []
    errors = source_errors or {}

    def _base_row(source: str, snap_hr: pd.Timestamp, obs_time: pd.Timestamp | None, status: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "city": city_slug,
            "source": source,
            "snapshot_hour": snap_hr,
            "obs_time": obs_time,
            "ingested_at": ingested_at_utc,
            "age_hours_at_ingest": (
                round((ingested_at_utc - obs_time).total_seconds() / 3600.0, 3) if obs_time is not None else np.nan
            ),
            "station_idx": np.nan,
            "is_fresh": False,
            "is_outlier": False,
            "raw_status": status,
        }
        for col in RAW_METRIC_COLS:
            row[col] = np.nan
        return row

    def _append_hourly_source(source: str, frame: pd.DataFrame | None, rename_map: dict[str, str] | None = None) -> None:
        if source in errors:
            rows.append(_base_row(source, snapshot_hour_utc, None, f"error:{errors[source][:80]}"))
            return
        if frame is None or frame.empty:
            return
        df = frame.rename(columns=rename_map) if rename_map else frame.copy()
        df = align_hourly_utc(df, ts_col="timestamp")
        for _, rec in df.iterrows():
            ts = pd.Timestamp(rec["timestamp"]).tz_convert("UTC")
            r = _base_row(source, ts, ts, "ok")
            r["is_fresh"] = True
            for col in RAW_METRIC_COLS:
                if col in rec.index and pd.notna(rec[col]):
                    r[col] = float(rec[col])
            rows.append(r)

    _append_hourly_source("openmeteo_weather", om_weather, OM_WEATHER_COLUMN_MAP)
    _append_hourly_source("openmeteo_aq", om_aq, OM_AQ_COLUMN_MAP)

    if ow_weather is not None and not ow_weather.empty:
        ow_w = ow_weather.copy()
        if "wind_speed_ms" in ow_w.columns and "wind_speed_kmh" not in ow_w.columns:
            ow_w["wind_speed_kmh"] = pd.to_numeric(ow_w["wind_speed_ms"], errors="coerce") * 3.6
        _append_hourly_source("openweather_weather", ow_w)
    elif "openweather_weather" in errors:
        rows.append(_base_row("openweather_weather", snapshot_hour_utc, None, f"error:{errors['openweather_weather'][:80]}"))

    _append_hourly_source("openweather_aq", ow_aq)

    for reading in aqicn_parsed_readings or []:
        sid = int(reading["station_idx"])
        src = f"aqicn_{sid}"
        obs_t = pd.Timestamp(reading["observed_at_utc"]).tz_convert("UTC") if reading.get("observed_at_utc") is not None else None
        r = _base_row(src, snapshot_hour_utc, obs_t, "ok")
        r["station_idx"] = float(sid)
        age_h = (ingested_at_utc - obs_t).total_seconds() / 3600.0 if obs_t is not None else None
        r["is_fresh"] = bool(age_h is not None and age_h < max_age_hours)
        for key in ("aqicn_aqi", "aqicn_iaqi_pm25", "aqicn_iaqi_pm10", "aqicn_iaqi_o3", "aqicn_iaqi_no2", "aqicn_iaqi_so2", "aqicn_iaqi_co"):
            if reading.get(key) is not None:
                r[key] = float(reading[key])
        rows.append(r)

    for src, err in errors.items():
        if src.startswith("aqicn_"):
            r = _base_row(src, snapshot_hour_utc, None, f"error:{err[:80]}")
            rows.append(r)

    return pd.DataFrame(rows)


def build_pipeline_tables(
    *,
    city_cfg: CityConfig,
    om_weather: pd.DataFrame | None,
    om_aq: pd.DataFrame | None,
    ow_weather: pd.DataFrame | None = None,
    ow_aq: pd.DataFrame | None = None,
    aqicn_parsed_readings: list[dict[str, Any]] | None = None,
    history_fused: pd.DataFrame | None = None,
    source_errors: dict[str, str] | None = None,
    ingested_at_utc: datetime | None = None,
    emit_from_utc: pd.Timestamp | None = None,
    emit_to_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Pure transformation turning raw payloads + optional history lookback into 3 FG DataFrames.

    Guarantees identical causal imputation & feature generation between live and backfill.
    """
    ing_ts = pd.Timestamp((ingested_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc))
    snap_hr = ing_ts.floor("h")

    raw_df = build_raw_observations_table(
        city_slug=city_cfg.slug,
        ingested_at_utc=ing_ts,
        snapshot_hour_utc=snap_hr,
        om_weather=om_weather,
        om_aq=om_aq,
        ow_weather=ow_weather,
        ow_aq=ow_aq,
        aqicn_parsed_readings=aqicn_parsed_readings,
        source_errors=source_errors,
        max_age_hours=city_cfg.aqicn.max_age_hours,
    )

    fused_new = fuse_hourly_sources(
        om_weather,
        om_aq,
        ow_air_pollution=ow_aq,
        ow_weather=ow_weather,
        aqicn_readings=None,
        aqi_strategy="openmeteo_us_aqi",
        aqicn_station_label=f"qa_aqicn_{city_cfg.slug}",
    )

    # Combine trailing history lookback (raw canonical values before imputation) with newly fetched hours.
    if history_fused is not None and not history_fused.empty:
        hist = history_fused.copy()
        hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
        # Keep only history rows strictly older than newly fetched rows unless filling missing slots.
        new_cols = [c for c in fused_new.columns if c in hist.columns or c == "timestamp"]
        combined = pd.concat([hist[new_cols], fused_new], ignore_index=True)
        combined = combined.sort_values("timestamp", kind="mergesort").drop_duplicates(subset=["timestamp"], keep="last")
        # Rebuild a continuous hourly UTC spine across lookback + new window.
        spine = pd.DataFrame(
            {"timestamp": pd.date_range(combined["timestamp"].min(), combined["timestamp"].max(), freq="h", tz="UTC")}
        )
        fused_full = spine.merge(combined, on="timestamp", how="left")
    else:
        fused_full = fused_new.copy()

    # Causal imputation over full lookback + new window (strictly past-only).
    imputed_df = apply_causal_imputation(
        fused_full,
        lat=city_cfg.lat,
        lon=city_cfg.lon,
    )

    # Attach AQICN ground-truth median STRICTLY keyed by OBSERVATION hour (never mixed across hours).
    gt_by_hour = aggregate_aqicn_by_obs_hour(
        aqicn_parsed_readings or [],
        now_utc=ing_ts.to_pydatetime(),
        max_age_hours=city_cfg.aqicn.max_age_hours,
        min_required_pollutants=city_cfg.aqicn.min_required_pollutants,
        outlier_mad_multiplier=city_cfg.aqicn.outlier_mad_multiplier,
        outlier_min_abs_diff=city_cfg.aqicn.outlier_min_abs_diff,
    )
    if not gt_by_hour.empty:
        imputed_df = imputed_df.drop(
            columns=[c for c in ("aqicn_gt_median_aqi", "aqicn_gt_station_count", "aqicn_gt_outlier_ids") if c in imputed_df.columns]
        ).merge(gt_by_hour, on="timestamp", how="left")
    else:
        imputed_df["aqicn_gt_median_aqi"] = np.nan
        imputed_df["aqicn_gt_station_count"] = 0
        imputed_df["aqicn_gt_outlier_ids"] = ""

    # 48h QA cross-check: provider `us_aqi` vs our EPA-2024 24h-average AQI.
    qa_aqi = cross_check_aqi_qa(
        imputed_df.get("aqi", pd.Series(dtype=float)),
        imputed_df.get("aqi_epa2024_from_openmeteo", pd.Series(dtype=float)),
        window_hours=48,
        max_mean_abs_diff=5.0,
    )
    imputed_df["aqi_qa_warning"] = bool(qa_aqi["warning"])

    # Quality checks using city-specific YAML bounds.
    q_report = run_quality_checks(
        imputed_df,
        bounds=city_cfg.quality.range_bounds,
        max_hourly_delta=city_cfg.quality.max_hourly_delta,
        min_stale_hours=city_cfg.quality.min_stale_hours,
    )
    row_flag_counts = q_report.flags.sum(axis=1).astype(int) if not q_report.flags.empty else pd.Series(0, index=imputed_df.index)
    imputed_df["quality_flag_count"] = row_flag_counts
    imputed_df["city"] = city_cfg.slug
    imputed_df["ingested_at"] = ing_ts

    # Strictly past-only features computed over the full lookback + new window.
    features_full = build_features_hourly(
        imputed_df,
        city_slug=city_cfg.slug,
        display_timezone=city_cfg.display_timezone,
        ingested_at_utc=ing_ts,
    )

    # Slice output rows to target emit window (keeps lookback history untouched unless requested).
    fused_out = imputed_df.copy()
    feat_out = features_full.copy()
    if emit_from_utc is not None:
        fused_out = fused_out[fused_out["timestamp"] >= emit_from_utc].reset_index(drop=True)
        feat_out = feat_out[feat_out["timestamp"] >= emit_from_utc].reset_index(drop=True)
    if emit_to_utc is not None:
        fused_out = fused_out[fused_out["timestamp"] <= emit_to_utc].reset_index(drop=True)
        feat_out = feat_out[feat_out["timestamp"] <= emit_to_utc].reset_index(drop=True)

    # Enforce consistent column projection & dtypes for Hopsworks Feature Store.
    for col in FUSED_STORE_COLS:
        if col not in fused_out.columns:
            fused_out[col] = False if col.endswith("_was_imputed") or col == "aqi_qa_warning" else np.nan
    fused_out["aqicn_gt_station_count"] = pd.to_numeric(fused_out["aqicn_gt_station_count"], errors="coerce").fillna(0).astype("int64")
    fused_out["aqicn_gt_outlier_ids"] = fused_out["aqicn_gt_outlier_ids"].fillna("").astype(str)
    fused_out["source_used"] = fused_out["source_used"].fillna("none").astype(str)
    fused_out = fused_out[list(FUSED_STORE_COLS)]

    summary = {
        "raw_rows": len(raw_df),
        "fused_rows": len(fused_out),
        "feature_rows": len(feat_out),
        "aqi_qa_48h_mad": qa_aqi["mean_abs_diff"],
        "aqi_qa_warning": qa_aqi["warning"],
        "quality_total_issues": q_report.total_issues,
        "source_errors": dict(source_errors or {}),
    }
    return raw_df, fused_out, feat_out, summary


def ensure_feature_groups(fs: Any, *, time_travel_format: str = "ICEBERG") -> dict[str, Any]:
    """Create or retrieve the 3 Phase 2 Hopsworks Feature Groups.

    Uses `time_travel_format="ICEBERG"` because Hopsworks 5.2.5 defaults to `DELTA`
    which requires `deltalake`, whereas `pyiceberg` is already installed with
    `hopsworks[python]>=5.2,<5.3` (no extra compiled package needed).
    """
    fg_raw = fs.get_or_create_feature_group(
        name=FG_RAW[0],
        version=FG_RAW[1],
        primary_key=["city", "source", "snapshot_hour"],
        event_time="snapshot_hour",
        online_enabled=False,
        time_travel_format=time_travel_format,
        description="Raw hourly observations per source and AQICN station (UTC, offline source of truth).",
    )
    fg_fused = fs.get_or_create_feature_group(
        name=FG_FUSED[0],
        version=FG_FUSED[1],
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=False,
        time_travel_format=time_travel_format,
        description="Canonical fused hourly weather/AQ with causal imputation flags and obs-hour AQICN QA (UTC).",
    )
    fg_features = fs.get_or_create_feature_group(
        name=FG_FEATURES[0],
        version=FG_FEATURES[1],
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=True,
        time_travel_format=time_travel_format,
        description="Derived strictly past-only ML features + unshifted targets (UTC, rebuildable from fused_hourly).",
    )
    return {"raw": fg_raw, "fused": fg_fused, "features": fg_features}


def _read_fused_lookback(fg_fused: Any, *, city_slug: str, since_utc: pd.Timestamp) -> pd.DataFrame | None:
    """Read trailing lookback rows from `fused_hourly` for causal live imputation/lags."""
    try:
        df = fg_fused.read()
    except Exception as exc:  # noqa: BLE001 - empty freshly-created FG raises on first read
        logger.info("No existing fused_hourly lookback read (%s); starting fresh.", type(exc).__name__)
        return None
    if df is None or df.empty:
        return None
    df = normalize_hopsworks_utc_timestamps(df, ("timestamp", "ingested_at"))
    sub = df[(df["city"] == city_slug) & (df["timestamp"] >= since_utc)].copy()
    return sub if not sub.empty else None


def fetch_sources(
    city_cfg: CityConfig,
    *,
    mode: str,
    start_date: str | None,
    end_date: str | None,
    past_days: int = 2,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, list[dict[str, Any]], dict[str, str]]:
    """Fetch source payloads with partial-failure isolation (never fabricate missing sources)."""
    errors: dict[str, str] = {}
    om = OpenMeteoClient(timeout=25.0)
    om_w: pd.DataFrame | None = None
    om_aq: pd.DataFrame | None = None
    ow_w: pd.DataFrame | None = None
    ow_aq: pd.DataFrame | None = None
    aqicn_readings: list[dict[str, Any]] = []

    try:
        if mode == "backfill":
            assert start_date and end_date
            raw_w = om.fetch_historical_forecast_weather(city_cfg.lat, city_cfg.lon, start_date=start_date, end_date=end_date)
        else:
            raw_w = om.fetch_forecast_weather(city_cfg.lat, city_cfg.lon, past_days=past_days, forecast_days=1)
        om_w = parse_hourly_series(raw_w)
    except Exception as exc:  # noqa: BLE001
        errors["openmeteo_weather"] = f"{type(exc).__name__}: {exc}"

    try:
        if mode == "backfill":
            assert start_date and end_date
            raw_aq = om.fetch_air_quality(city_cfg.lat, city_cfg.lon, start_date=start_date, end_date=end_date)
        else:
            raw_aq = om.fetch_air_quality(city_cfg.lat, city_cfg.lon, past_days=past_days, forecast_days=1)
        om_aq = parse_hourly_series(raw_aq)
    except Exception as exc:  # noqa: BLE001
        errors["openmeteo_aq"] = f"{type(exc).__name__}: {exc}"

    if mode == "live":
        ow_key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
        if ow_key:
            ow = OpenWeatherClient(ow_key, timeout=20.0)
            try:
                ow_w = pd.DataFrame([parse_current_weather(ow.fetch_current_weather(city_cfg.lat, city_cfg.lon))])
            except Exception as exc:  # noqa: BLE001
                errors["openweather_weather"] = f"{type(exc).__name__}: {exc}"
            try:
                ow_aq = parse_air_pollution(ow.fetch_current_air_pollution(city_cfg.lat, city_cfg.lon))
            except Exception as exc:  # noqa: BLE001
                errors["openweather_aq"] = f"{type(exc).__name__}: {exc}"

        aq_tok = os.environ.get("AQICN_API_KEY", "").strip()
        if aq_tok:
            for sid in city_cfg.aqicn.all_station_ids:
                try:
                    raw_feed = AqicnClient(aq_tok, station_id=sid, timeout=15.0).fetch_station_feed()
                    aqicn_readings.append(parse_station_reading(raw_feed))
                except Exception as exc:  # noqa: BLE001
                    errors[f"aqicn_{sid}"] = f"{type(exc).__name__}: {exc}"

    return om_w, om_aq, ow_w, ow_aq, aqicn_readings, errors


def run_pipeline(
    *,
    mode: str,
    start_date: str | None = None,
    end_date: str | None = None,
    dry_run: bool = False,
    city_slug: str | None = None,
    lookback_hours: int = LIVE_LOOKBACK_HOURS,
) -> dict[str, Any]:
    """Execute one live or backfill feature pipeline run."""
    if mode not in {"live", "backfill"}:
        raise ValueError("mode must be 'live' or 'backfill'.")
    if lookback_hours < LIVE_LOOKBACK_HOURS:
        raise ValueError(f"lookback_hours must be >= {LIVE_LOOKBACK_HOURS}h for live/backfill parity.")
    if mode == "backfill" and (not start_date or not end_date):
        raise ValueError("--start and --end (YYYY-MM-DD) are required in backfill mode.")

    load_dotenv(REPO_ROOT / ".env")
    cfg = load_city_config(city_slug)
    now_utc = datetime.now(timezone.utc)
    current_hour_utc = pd.Timestamp(now_utc).floor("h")

    # Fetch 15 days in live mode when store has no lookback yet so first live run is complete.
    live_past_days = 15
    om_w, om_aq, ow_w, ow_aq, aqicn_readings, errors = fetch_sources(
        cfg,
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        past_days=live_past_days,
    )

    emit_to = current_hour_utc if mode == "live" else None
    emit_from = (current_hour_utc - pd.Timedelta(hours=48)) if mode == "live" else None

    if dry_run:
        raw_df, fused_df, feat_df, summary = build_pipeline_tables(
            city_cfg=cfg,
            om_weather=om_w,
            om_aq=om_aq,
            ow_weather=ow_w,
            ow_aq=ow_aq,
            aqicn_parsed_readings=aqicn_readings,
            source_errors=errors,
            ingested_at_utc=now_utc,
            emit_from_utc=emit_from,
            emit_to_utc=emit_to,
        )
        print(f"[DRY-RUN] {cfg.name} ({mode}): raw={len(raw_df)}, fused={len(fused_df)}, features={len(feat_df)}, qa_48h_mad={summary['aqi_qa_48h_mad']}, errors={errors}")
        return summary

    with connect_hopsworks() as hw:
        fgs = ensure_feature_groups(hw.feature_store)
        hist_lookback = None
        if mode == "live":
            since = current_hour_utc - pd.Timedelta(hours=lookback_hours)
            hist_lookback = _read_fused_lookback(fgs["fused"], city_slug=cfg.slug, since_utc=since)
            if hist_lookback is not None and not hist_lookback.empty:
                emit_from = current_hour_utc - pd.Timedelta(hours=48)
            else:
                # Bootstrap first live run: emit all fetched hours (keeps lookback seeded in store!).
                emit_from = None

        raw_df, fused_df, feat_df, summary = build_pipeline_tables(
            city_cfg=cfg,
            om_weather=om_w,
            om_aq=om_aq,
            ow_weather=ow_w,
            ow_aq=ow_aq,
            aqicn_parsed_readings=aqicn_readings,
            history_fused=hist_lookback,
            source_errors=errors,
            ingested_at_utc=now_utc,
            emit_from_utc=emit_from,
            emit_to_utc=emit_to,
        )

        # Clip raw_observations in live mode to avoid uploading future forecast hours past current hour.
        if mode == "live" and not raw_df.empty:
            raw_df = raw_df[raw_df["snapshot_hour"] <= current_hour_utc].reset_index(drop=True)

        if not raw_df.empty:
            fgs["raw"].insert(raw_df, write_options={"wait_for_job": True})
        if not fused_df.empty:
            fgs["fused"].insert(fused_df, write_options={"wait_for_job": True})
        if not feat_df.empty:
            fgs["features"].insert(feat_df, write_options={"wait_for_job": True})

        summary["raw_rows"] = len(raw_df)
        print(
            f"[LIVE-FS] {cfg.name} ({mode}): upserted raw={len(raw_df)}, fused={len(fused_df)}, "
            f"features={len(feat_df)}, qa_48h_mad={summary['aqi_qa_48h_mad']}, qa_warn={summary['aqi_qa_warning']}, "
            f"errors={errors}"
        )
        return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="AgentWeather hourly feature pipeline")
    parser.add_argument("--mode", choices=["live", "backfill"], required=True)
    parser.add_argument("--start", dest="start_date", help="Backfill start date YYYY-MM-DD (UTC)")
    parser.add_argument("--end", dest="end_date", help="Backfill end date YYYY-MM-DD (UTC)")
    parser.add_argument("--city", dest="city_slug", default=None, help="Optional city override slug")
    parser.add_argument("--dry-run", action="store_true", help="Compute without writing to Hopsworks")
    args = parser.parse_args(argv)
    run_pipeline(
        mode=args.mode,
        start_date=args.start_date,
        end_date=args.end_date,
        dry_run=args.dry_run,
        city_slug=args.city_slug,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
