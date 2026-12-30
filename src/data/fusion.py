"""Pure functions for UTC hourly alignment, unit conversion, and multi-source fusion.

Design principles:
- Canonical timestamps are always timezone-aware UTC (`datetime64[ns, UTC]`).
- Timestamp convention is preserved explicitly:
  - Instantaneous / mean variables are rounded to the nearest UTC hour.
  - Interval-ending sums (e.g., `precipitation_mm`, OpenWeather `rain_1h_mm`) are
    assigned with `ceil('h')` so a sum ending in hour H stays labeled at H and never
    leaks into the preceding hour H-1.
- Raw observations from every source are preserved alongside fused canonical columns
  so QA and retraining audits always see the exact inputs.
- No `precipitation_probability` feature is ever ingested or emitted.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.data.aqi import compute_hourly_us_aqi_series

MS_TO_KMH = 3.6

# Columns representing interval-ending accumulations (preceding 1h sum).
INTERVAL_ENDING_SUM_COLS: frozenset[str] = frozenset(
    {"precipitation", "precipitation_mm", "rain_1h_mm", "om_precipitation_mm", "ow_rain_1h_mm"}
)

OM_WEATHER_COLUMN_MAP: dict[str, str] = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "relative_humidity_pct",
    "precipitation": "precipitation_mm",
    "pressure_msl": "pressure_hpa",
    "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_direction_10m": "wind_direction_deg",
}

OM_AQ_COLUMN_MAP: dict[str, str] = {
    "us_aqi": "us_aqi",
    "pm2_5": "pm2_5_ugm3",
    "pm10": "pm10_ugm3",
    "ozone": "o3_ugm3",
    "nitrogen_dioxide": "no2_ugm3",
    "sulphur_dioxide": "so2_ugm3",
    "carbon_monoxide": "co_ugm3",
    "uv_index": "uv_index",
}

CANONICAL_METRIC_COLS: tuple[str, ...] = (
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
)


def convert_wind_ms_to_kmh(values: pd.Series | float | None) -> pd.Series | float | None:
    """Convert wind speed from m/s to km/h (exact factor 3.6)."""
    if values is None:
        return None
    if isinstance(values, pd.Series):
        return pd.to_numeric(values, errors="coerce") * MS_TO_KMH
    return float(values) * MS_TO_KMH


def wind_deg_to_sincos(deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Convert meteorological wind direction degrees [0, 360) to (sin, cos) series."""
    rad = np.deg2rad(pd.to_numeric(deg, errors="coerce"))
    sin_s = pd.Series(np.sin(rad), index=deg.index, dtype=float)
    cos_s = pd.Series(np.cos(rad), index=deg.index, dtype=float)
    return sin_s, cos_s


def sincos_to_wind_deg(sin_vals: pd.Series, cos_vals: pd.Series) -> pd.Series:
    """Reconstruct wind direction degrees in [0, 360) from (sin, cos) series."""
    s = pd.to_numeric(sin_vals, errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(cos_vals, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(s), np.nan, dtype=float)
    valid = np.isfinite(s) & np.isfinite(c) & ((s**2 + c**2) > 1e-12)
    deg = np.rad2deg(np.arctan2(s[valid], c[valid])) % 360.0
    out[valid] = deg
    return pd.Series(out, index=sin_vals.index, dtype=float)


def normalize_timestamp_to_utc(series: pd.Series) -> pd.Series:
    """Convert a timestamp column/Series (including mixed tz offsets) to timezone-aware UTC."""
    return pd.to_datetime(series, errors="raise", utc=True)


def align_hourly_utc(
    df: pd.DataFrame,
    *,
    ts_col: str = "timestamp",
    dedupe_strategy: str = "keep_last",
    interval_sum_cols: Iterable[str] = INTERVAL_ENDING_SUM_COLS,
) -> pd.DataFrame:
    """Align a DataFrame to unique UTC hourly timestamps while respecting interval convention.

    - If any column in `df` is an interval-ending sum (e.g., `precipitation_mm`, `rain_1h_mm`)
      and a row arrives with a sub-hourly timestamp (e.g. `12:15Z`), that sum belongs to the
      hour ending at `13:00Z` (`ceil('h')`), whereas instantaneous readings are aligned with
      `round('h')`. For frames containing both types, split-align cleanly so each metric
      preserves its exact physical timestamp convention.
    - Deduplication supports `'keep_last'`, `'keep_first'`, or `'mean'`.
    """
    if df.empty:
        out = df.copy()
        if ts_col in out.columns:
            out[ts_col] = pd.Series(dtype="datetime64[ns, UTC]")
        return out

    if ts_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{ts_col}'.")
    if dedupe_strategy not in {"keep_last", "keep_first", "mean"}:
        raise ValueError(f"Unsupported dedupe_strategy '{dedupe_strategy}'.")

    sum_set = set(interval_sum_cols)
    work = df.copy()
    raw_ts = normalize_timestamp_to_utc(work[ts_col])
    value_cols = [c for c in work.columns if c != ts_col]
    sum_cols = [c for c in value_cols if c in sum_set]
    inst_cols = [c for c in value_cols if c not in sum_set]

    # Fast path when all timestamps are already on exact hourly boundaries.
    if (raw_ts == raw_ts.dt.floor("h")).all():
        work[ts_col] = raw_ts
        return _dedupe_hourly(work, ts_col=ts_col, dedupe_strategy=dedupe_strategy)

    parts: list[pd.DataFrame] = []
    if inst_cols:
        inst_df = work[inst_cols].copy()
        inst_df[ts_col] = raw_ts.dt.round("h")
        parts.append(_dedupe_hourly(inst_df, ts_col=ts_col, dedupe_strategy=dedupe_strategy))
    if sum_cols:
        sum_df = work[sum_cols].copy()
        sum_df[ts_col] = raw_ts.dt.ceil("h")
        parts.append(_dedupe_hourly(sum_df, ts_col=ts_col, dedupe_strategy=dedupe_strategy))

    if not parts:
        return pd.DataFrame({ts_col: raw_ts.dt.round("h").drop_duplicates().sort_values().reset_index(drop=True)})

    merged = parts[0]
    for nxt in parts[1:]:
        merged = merged.merge(nxt, on=ts_col, how="outer")

    ordered_cols = [ts_col] + [c for c in value_cols if c in merged.columns]
    return merged[ordered_cols].sort_values(ts_col).reset_index(drop=True)


def _dedupe_hourly(df: pd.DataFrame, *, ts_col: str, dedupe_strategy: str) -> pd.DataFrame:
    ordered = df.sort_values(ts_col, kind="mergesort")
    if dedupe_strategy == "keep_last":
        return ordered.drop_duplicates(subset=[ts_col], keep="last").reset_index(drop=True)
    if dedupe_strategy == "keep_first":
        return ordered.drop_duplicates(subset=[ts_col], keep="first").reset_index(drop=True)
    # 'mean': average numeric columns, keep last for non-numeric metadata.
    num_cols = ordered.select_dtypes(include=[np.number]).columns.tolist()
    non_num_cols = [c for c in ordered.columns if c not in num_cols and c != ts_col]
    agg: dict[str, str] = {c: "mean" for c in num_cols}
    agg.update({c: "last" for c in non_num_cols})
    return ordered.groupby(ts_col, as_index=False, sort=True).agg(agg)


def fuse_hourly_sources(
    om_weather: pd.DataFrame | None,
    om_air_quality: pd.DataFrame | None,
    *,
    ow_air_pollution: pd.DataFrame | None = None,
    ow_weather: pd.DataFrame | None = None,
    aqicn_readings: pd.DataFrame | None = None,
    start_utc: pd.Timestamp | None = None,
    end_utc: pd.Timestamp | None = None,
    pollutant_fallback_to_openweather: bool = False,
    aqi_strategy: str = "openmeteo_us_aqi",
    aqicn_station_label: str = "qa_aqicn",
) -> pd.DataFrame:
    """Fuse aligned UTC hourly observations from Open-Meteo, OpenWeather, and AQICN.

    Fusion rules (enforcing training/serving consistency):
    - Weather metrics: canonical Open-Meteo (`om_*` raw kept alongside canonical cols).
      OpenWeather weather (`ow_*`) is preserved strictly for QA / live-fallback visibility,
      never silently mixed into training feature columns.
    - UV index: canonical Open-Meteo Air Quality (`om_uv_index`).
    - Pollutants: canonical Open-Meteo Air Quality (`om_*`). OpenWeather air pollution
      (`ow_*`) is always stored alongside; fallback is disabled by default so training and
      serving keep the same source family unless explicitly enabled.
    - AQI (`aqi`):
      - `'openmeteo_us_aqi'` (default canonical target per PROJECT_CONTEXT.md): uses
        Open-Meteo CAMS `us_aqi` directly (same column in history and live). Our
        `aqi_epa2024_from_openmeteo` (trailing 24h, May 2024 EPA breakpoints) is kept
        alongside as a QA cross-check (warn if 48h mean abs diff > 5.0).
      - `'epa2024_from_openmeteo'`: alternative mode using our computed EPA 2024 column.
    - AQICN (`aqicn_*`): stored strictly as an independent ground-station QA signal.
    """
    if aqi_strategy not in {"epa2024_from_openmeteo", "openmeteo_us_aqi"}:
        raise ValueError(f"Unsupported aqi_strategy '{aqi_strategy}'.")

    # Drop any forbidden precipitation_probability columns defensively.
    def _clean(frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if frame is None or frame.empty:
            return None
        drop_cols = [c for c in frame.columns if "precipitation_probability" in c.lower() or c.lower() == "pop"]
        return frame.drop(columns=drop_cols) if drop_cols else frame.copy()

    om_w = _rename_if_present(_clean(om_weather), OM_WEATHER_COLUMN_MAP)
    om_aq = _rename_if_present(_clean(om_air_quality), OM_AQ_COLUMN_MAP)
    ow_aq = _clean(ow_air_pollution)
    ow_w = _clean(ow_weather)
    aqicn = _clean(aqicn_readings)

    # Convert OpenWeather wind speed from m/s to km/h before prefixing.
    if ow_w is not None and "wind_speed_ms" in ow_w.columns:
        ow_w["wind_speed_kmh"] = convert_wind_ms_to_kmh(ow_w["wind_speed_ms"])

    aligned_frames: list[pd.DataFrame] = []
    om_w_a = _align_and_prefix(om_w, "om_", keep_cols=set(OM_WEATHER_COLUMN_MAP.values()))
    om_aq_a = _align_and_prefix(om_aq, "om_", keep_cols=set(OM_AQ_COLUMN_MAP.values()))
    ow_aq_a = _align_and_prefix(
        ow_aq,
        "ow_",
        keep_cols={"ow_aqi_1_5", "pm2_5_ugm3", "pm10_ugm3", "o3_ugm3", "no2_ugm3", "so2_ugm3", "co_ugm3"},
    )
    ow_w_a = _align_and_prefix(
        ow_w,
        "ow_",
        keep_cols={
            "temperature_c",
            "relative_humidity_pct",
            "pressure_hpa",
            "cloud_cover_pct",
            "wind_speed_kmh",
            "wind_direction_deg",
            "rain_1h_mm",
        },
    )
    aqicn_a = None
    if aqicn is not None and not aqicn.empty:
        aq = aqicn.copy()
        if "timestamp" not in aq.columns and "observed_at_utc" in aq.columns:
            aq = aq.rename(columns={"observed_at_utc": "timestamp"})
        aqicn_a = align_hourly_utc(aq, ts_col="timestamp")
        # Rename any unprefixed keys cleanly.
        aqicn_keep = ["timestamp"] + [c for c in aqicn_a.columns if c.startswith("aqicn_") or c == "station_idx"]
        aqicn_a = aqicn_a[[c for c in aqicn_keep if c in aqicn_a.columns]]

    for f in (om_w_a, om_aq_a, ow_aq_a, ow_w_a, aqicn_a):
        if f is not None and not f.empty:
            aligned_frames.append(f)

    if not aligned_frames and (start_utc is None or end_utc is None):
        raise ValueError("At least one non-empty source DataFrame or explicit start_utc/end_utc is required.")

    all_ts = pd.concat([f["timestamp"] for f in aligned_frames], ignore_index=True) if aligned_frames else pd.Series(dtype="datetime64[ns, UTC]")
    lo = _to_utc_hour(start_utc) if start_utc is not None else all_ts.min()
    hi = _to_utc_hour(end_utc) if end_utc is not None else all_ts.max()
    spine = pd.DataFrame({"timestamp": pd.date_range(start=lo, end=hi, freq="h", tz="UTC")})

    out = spine
    for f in (om_w_a, om_aq_a, ow_aq_a, ow_w_a, aqicn_a):
        if f is not None and not f.empty:
            out = out.merge(f, on="timestamp", how="left")

    # Canonical weather metrics: Open-Meteo only (consistent across backfill & live).
    weather_metrics = (
        "temperature_c",
        "relative_humidity_pct",
        "precipitation_mm",
        "pressure_hpa",
        "cloud_cover_pct",
        "wind_speed_kmh",
        "wind_direction_deg",
    )
    for col in weather_metrics:
        raw_col = f"om_{col}"
        if raw_col in out.columns:
            out[col] = pd.to_numeric(out[raw_col], errors="coerce")
        else:
            out[col] = np.nan
        out[f"{col}_source_used"] = np.where(out[col].notna(), "openmeteo", "missing")

    # Derive canonical wind sin/cos from wind_direction_deg.
    w_sin, w_cos = wind_deg_to_sincos(out["wind_direction_deg"])
    out["wind_dir_sin"] = w_sin
    out["wind_dir_cos"] = w_cos
    out["wind_dir_sin_source_used"] = out["wind_direction_deg_source_used"]
    out["wind_dir_cos_source_used"] = out["wind_direction_deg_source_used"]

    # UV index: Open-Meteo Air Quality only.
    if "om_uv_index" in out.columns:
        out["uv_index"] = pd.to_numeric(out["om_uv_index"], errors="coerce")
    else:
        out["uv_index"] = np.nan
    out["uv_index_source_used"] = np.where(out["uv_index"].notna(), "openmeteo_aq", "missing")

    # Pollutants: canonical Open-Meteo AQ, optional fallback to OpenWeather AQ.
    pollutants = ("pm2_5_ugm3", "pm10_ugm3", "o3_ugm3", "no2_ugm3", "so2_ugm3", "co_ugm3")
    for col in pollutants:
        om_col = f"om_{col}"
        ow_col = f"ow_{col}"
        om_vals = pd.to_numeric(out[om_col], errors="coerce") if om_col in out.columns else pd.Series(np.nan, index=out.index)
        if pollutant_fallback_to_openweather and ow_col in out.columns:
            ow_vals = pd.to_numeric(out[ow_col], errors="coerce")
            out[col] = om_vals.combine_first(ow_vals)
            out[f"{col}_source_used"] = np.where(
                om_vals.notna(),
                "openmeteo_aq",
                np.where(ow_vals.notna(), "openweather_fallback", "missing"),
            )
        else:
            out[col] = om_vals
            out[f"{col}_source_used"] = np.where(om_vals.notna(), "openmeteo_aq", "missing")

    # Always compute EPA 2024 AQI column alongside Open-Meteo's raw `om_us_aqi` for transparency.
    epa_df = compute_hourly_us_aqi_series(out)
    out["aqi_epa2024_from_openmeteo"] = epa_df["aqi_epa2024"]
    out["aqi_epa2024_dominant"] = epa_df["aqi_epa2024_dominant"]

    if aqi_strategy == "epa2024_from_openmeteo":
        out["aqi"] = out["aqi_epa2024_from_openmeteo"]
        out["aqi_source_used"] = np.where(out["aqi"].notna(), "epa2024_openmeteo_aq", "missing")
    else:
        raw_om_aqi = pd.to_numeric(out["om_us_aqi"], errors="coerce") if "om_us_aqi" in out.columns else pd.Series(np.nan, index=out.index)
        out["aqi"] = raw_om_aqi
        out["aqi_source_used"] = np.where(out["aqi"].notna(), "openmeteo_us_aqi", "missing")

    # Row-level source_used summary string.
    out["source_used"] = _build_row_source_summary(out, aqicn_station_label=aqicn_station_label)
    return out


def _build_row_source_summary(df: pd.DataFrame, *, aqicn_station_label: str = "qa_aqicn") -> pd.Series:
    summaries: list[str] = []
    for idx in range(len(df)):
        parts: list[str] = []
        if "temperature_c_source_used" in df.columns and df["temperature_c_source_used"].iloc[idx] != "missing":
            parts.append("weather=openmeteo")
        if "pm2_5_ugm3_source_used" in df.columns:
            p_src = str(df["pm2_5_ugm3_source_used"].iloc[idx])
            if p_src != "missing":
                parts.append(f"aq={p_src}")
        if "ow_temperature_c" in df.columns and pd.notna(df["ow_temperature_c"].iloc[idx]):
            parts.append("qa_ow_weather")
        if "ow_pm2_5_ugm3" in df.columns and pd.notna(df["ow_pm2_5_ugm3"].iloc[idx]):
            parts.append("qa_ow_aq")
        if "aqicn_aqi" in df.columns and pd.notna(df["aqicn_aqi"].iloc[idx]):
            parts.append(aqicn_station_label)
        summaries.append(";".join(parts) if parts else "none")
    return pd.Series(summaries, index=df.index, dtype="object")


def _rename_if_present(df: pd.DataFrame | None, mapping: dict[str, str]) -> pd.DataFrame | None:
    if df is None:
        return None
    rename_cols = {k: v for k, v in mapping.items() if k in df.columns and v not in df.columns}
    return df.rename(columns=rename_cols)


def _align_and_prefix(
    df: pd.DataFrame | None,
    prefix: str,
    *,
    keep_cols: set[str],
) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    cols = ["timestamp"] + [c for c in df.columns if c in keep_cols]
    subset = df[[c for c in cols if c in df.columns]].copy()
    aligned = align_hourly_utc(subset, ts_col="timestamp")
    rename_map: dict[str, str] = {}
    for col in aligned.columns:
        if col == "timestamp":
            continue
        if col.startswith(prefix):
            rename_map[col] = col
        else:
            rename_map[col] = f"{prefix}{col}"
    return aligned.rename(columns=rename_map)


def _to_utc_hour(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.floor("h")


def circular_abs_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return shortest unsigned angular difference in degrees in [0, 180]."""
    diff = abs((a_deg - b_deg) % 360.0)
    return min(diff, 360.0 - diff) if math.isfinite(diff) else float("nan")
