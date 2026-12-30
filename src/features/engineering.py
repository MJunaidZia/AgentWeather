"""Strictly past-only feature engineering for `features_hourly` v1.

All features at UTC hour `t` depend ONLY on observations `<= t`.
Calendar cyclical features are computed in the city's LOCAL display timezone
(e.g., `Asia/Kolkata`, UTC+5:30) while the stored `timestamp` stays UTC.
Never emits `precipitation_probability` or any AQICN ground-truth column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.solar import convert_utc_to_local

LAG_HOURS: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48)
ROLLING_WINDOWS: tuple[int, ...] = (3, 6, 24)
ROC_HOURS: tuple[int, ...] = (1, 3, 24)
RAIN_THRESHOLD_MM = 0.1

FEATURE_MAX_LOOKBACK_HOURS = max(LAG_HOURS)  # 48h

BASE_STATE_AND_TARGET_COLS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "relative_humidity_pct",
    "precipitation_mm",
    "pressure_hpa",
    "cloud_cover_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_dir_sin",
    "wind_dir_cos",
    "pm2_5_ugm3",
    "pm10_ugm3",
    "o3_ugm3",
    "no2_ugm3",
    "so2_ugm3",
    "co_ugm3",
)

LAG_METRICS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "relative_humidity_pct",
    "precipitation_mm",
    "uv_index",
    "wind_speed_kmh",
    "wind_dir_sin",
    "wind_dir_cos",
    "pm2_5_ugm3",
)

ROLLING_METRICS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_kmh",
    "pm2_5_ugm3",
    "pressure_hpa",
)

ROC_METRICS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "relative_humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "pm2_5_ugm3",
)

FORBIDDEN_FEATURE_SUBSTRINGS: tuple[str, ...] = (
    "precipitation_probability",
    "aqicn_",
)


def build_features_hourly(
    fused_df: pd.DataFrame,
    *,
    city_slug: str,
    display_timezone: str,
    ingested_at_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly past-only features from a UTC-hourly fused DataFrame.

    Does not mutate `fused_df`. Assumes rows are on a regular hourly UTC cadence;
    sorts ascending defensively and reindexes no hidden gaps (caller passes continuous spine).
    """
    if fused_df.empty:
        return pd.DataFrame()
    if "timestamp" not in fused_df.columns:
        raise ValueError("fused_df must contain a 'timestamp' column.")

    work = fused_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(work["timestamp"], utc=True)
    local_ts = convert_utc_to_local(ts_utc, display_timezone)

    cols: dict[str, pd.Series | np.ndarray] = {
        "city": pd.Series([city_slug] * len(work), index=work.index, dtype="object"),
        "timestamp": ts_utc,
    }

    # 1. Local-time cyclical encodings
    local_hour = local_ts.dt.hour.to_numpy(dtype=float) + local_ts.dt.minute.to_numpy(dtype=float) / 60.0
    local_dow = local_ts.dt.dayofweek.to_numpy(dtype=float)
    local_month = local_ts.dt.month.to_numpy(dtype=float) - 1.0

    cols["hour_sin"] = np.sin(2.0 * np.pi * local_hour / 24.0)
    cols["hour_cos"] = np.cos(2.0 * np.pi * local_hour / 24.0)
    cols["dow_sin"] = np.sin(2.0 * np.pi * local_dow / 7.0)
    cols["dow_cos"] = np.cos(2.0 * np.pi * local_dow / 7.0)
    cols["month_sin"] = np.sin(2.0 * np.pi * local_month / 12.0)
    cols["month_cos"] = np.cos(2.0 * np.pi * local_month / 12.0)

    # 2. Base state & unshifted target columns
    numeric: dict[str, pd.Series] = {}
    for col in BASE_STATE_AND_TARGET_COLS:
        s = pd.to_numeric(work[col], errors="coerce") if col in work.columns else pd.Series(np.nan, index=work.index)
        numeric[col] = s.astype(float)
        cols[col] = numeric[col]

    # Derived binary rain occurrence target (NaN stays NaN so missing precip is never masked as 0!)
    precip = numeric["precipitation_mm"]
    rain_occ = np.where(precip.isna(), np.nan, (precip > RAIN_THRESHOLD_MM).astype(float))
    cols["rain_occurrence"] = pd.Series(rain_occ, index=work.index, dtype=float)

    # 3. Past-only lags
    for metric in LAG_METRICS:
        base = numeric[metric]
        for lag in LAG_HOURS:
            cols[f"{metric}_lag_{lag}h"] = base.shift(lag)

    # 4. Past-only rolling mean & std (min_periods=w prevents noisy warmup stats)
    for metric in ROLLING_METRICS:
        base = numeric[metric]
        for w in ROLLING_WINDOWS:
            roll = base.rolling(window=w, min_periods=w)
            cols[f"{metric}_roll_mean_{w}h"] = roll.mean()
            cols[f"{metric}_roll_std_{w}h"] = roll.std(ddof=0)

    for w in ROLLING_WINDOWS:
        cols[f"precip_roll_sum_{w}h"] = precip.rolling(window=w, min_periods=w).sum()

    # 5. Rate of change (past-only differences)
    for metric in ROC_METRICS:
        base = numeric[metric]
        for h in ROC_HOURS:
            cols[f"{metric}_roc_{h}h"] = base - base.shift(h)

    # 6. Pollutant domain features
    pm25 = numeric["pm2_5_ugm3"]
    pm10 = numeric["pm10_ugm3"]
    no2 = numeric["no2_ugm3"]
    o3 = numeric["o3_ugm3"]
    aqi = numeric["aqi"]

    cols["pm2_5_to_pm10_ratio"] = pm25 / np.maximum(pm10, 1.0)
    cols["pm_total_ugm3"] = pm25 + pm10
    cols["no2_o3_ratio"] = no2 / np.maximum(o3, 1.0)
    cols["pm2_5_lag_24h_diff"] = pm25 - pm25.shift(24)
    cols["aqi_vs_24h_mean"] = aqi - aqi.rolling(window=24, min_periods=24).mean()

    ingest_ts = (
        pd.Timestamp(ingested_at_utc).tz_convert("UTC")
        if ingested_at_utc is not None and pd.Timestamp(ingested_at_utc).tzinfo is not None
        else pd.Timestamp(ingested_at_utc, tz="UTC")
        if ingested_at_utc is not None
        else pd.Timestamp.now(tz="UTC")
    )
    cols["ingested_at"] = pd.Series([ingest_ts] * len(work), index=work.index)

    out = pd.DataFrame(cols)
    # Defensive invariant: never leak forbidden columns into features_hourly.
    for c in out.columns:
        low = c.lower()
        if low == "pop" or any(sub in low for sub in FORBIDDEN_FEATURE_SUBSTRINGS):
            raise RuntimeError(f"Forbidden column detected in features_hourly: '{c}'")
    return out
