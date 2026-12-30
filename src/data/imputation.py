"""Strictly causal imputation policy (zero future leakage).

Gap-length tiers (consecutive missing hours, identical in backfill and live inference):
- Tier 0 (0h): observed, untouched.
- Tier 1 (1-2h): causal forward-fill (`ffill`) from the most recent valid hour.
- Tier 2 (3-6h): causal trailing same-hour-of-day mean over the past 7 days
  (`t-24, t-48, ..., t-168`), falling back to last valid value if no same-hour history.
- Tier 3 (7-24h): causal trailing same-hour-of-day median over the past 14 days
  (requires >= 2 valid historical same-hour points); otherwise remains NaN and flagged.
- Tier 4 (>24h): exceeds `max_gap_hours`; remains NaN and flagged.

Special physical rules:
- `precipitation_mm`: NEVER linearly interpolated and NEVER fabricated as 0.0 when missing;
  missing precipitation stays NaN with `unimputed_precip_policy`.
- `uv_index`: when missing and sun elevation <= -0.833° (pure-Python NOAA check in
  `src/data/solar.py`), deterministically imputed to `0.0` (`night_zero`). Daytime gaps
  use causal Tiers 1-4.
- `wind_direction_deg`: NEVER interpolated in degrees. `wind_dir_sin` and `wind_dir_cos`
  are imputed causally first (and unit-normalized for Tier 2/3 averages), then
  `wind_direction_deg` is reconstructed via `atan2(sin, cos) % 360`.
- Start-of-series gaps: NEVER backfilled (`bfill` leaks the future!). Left NaN with
  `unimputed_start_gap` (except nighttime `uv_index`, which is physically 0.0).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from src.data.fusion import sincos_to_wind_deg, wind_deg_to_sincos
from src.data.solar import is_night_utc

TIER1_MAX_HOURS = 2
TIER2_MAX_HOURS = 6
TIER3_MAX_HOURS = 24  # Also default max_gap_hours

DEFAULT_CAUSAL_IMPUTE_COLS: tuple[str, ...] = (
    "temperature_c",
    "relative_humidity_pct",
    "pressure_hpa",
    "cloud_cover_pct",
    "wind_speed_kmh",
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


def _causal_same_hour_stat(
    values: np.ndarray,
    idx: int,
    *,
    lookback_days: int,
    stat: str,
    min_count: int,
) -> float | None:
    """Aggregate strictly past observations at the same hour-of-day (t-24*k)."""
    samples: list[float] = []
    for k in range(1, lookback_days + 1):
        past_idx = idx - 24 * k
        if past_idx < 0:
            break
        v = values[past_idx]
        if math.isfinite(v):
            samples.append(float(v))
    if len(samples) < min_count:
        return None
    if stat == "mean":
        return float(np.mean(samples))
    if stat == "median":
        return float(np.median(samples))
    raise ValueError(f"Unsupported stat '{stat}'.")


def impute_series_causal(
    series: pd.Series,
    *,
    timestamps_utc: pd.Series | None = None,
    is_uv: bool = False,
    lat: float | None = None,
    lon: float | None = None,
    tier1_max: int = TIER1_MAX_HOURS,
    tier2_max: int = TIER2_MAX_HOURS,
    max_gap_hours: int = TIER3_MAX_HOURS,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Impute a single hourly series strictly causally.

    Returns:
        `(imputed_values, was_imputed_bool, impute_method_str, gap_hours_int)`
    """
    if is_uv and timestamps_utc is not None and (lat is None or lon is None):
        raise ValueError("lat and lon are required when is_uv=True for solar-elevation night imputation.")
    orig = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    n = len(orig)
    out = orig.copy()
    was_imputed = np.zeros(n, dtype=bool)
    methods: list[str] = ["observed"] * n
    gap_hours = np.zeros(n, dtype=int)

    ts_list = list(pd.to_datetime(timestamps_utc, utc=True)) if timestamps_utc is not None else None
    last_valid_val: float | None = None
    consecutive_missing = 0

    for i in range(n):
        val = orig[i]
        if math.isfinite(val):
            last_valid_val = float(val)
            consecutive_missing = 0
            continue

        consecutive_missing += 1
        gap_hours[i] = consecutive_missing

        # Physical rule for UV at night: independent of past observations & gap length.
        if is_uv and ts_list is not None and lat is not None and lon is not None and is_night_utc(ts_list[i], lat=lat, lon=lon):
            out[i] = 0.0
            was_imputed[i] = True
            methods[i] = "night_zero"
            continue

        # Tier 4: exceeded maximum gap length -> stay missing.
        if consecutive_missing > max_gap_hours:
            methods[i] = "unimputed_max_gap"
            continue

        # Tier 1 (1-2h): causal forward fill.
        if consecutive_missing <= tier1_max:
            if last_valid_val is not None:
                out[i] = last_valid_val
                was_imputed[i] = True
                methods[i] = "tier1_ffill"
            else:
                methods[i] = "unimputed_start_gap"
            continue

        # Tier 2 (3-6h): causal trailing 7-day same-hour mean (fallback: last valid).
        if consecutive_missing <= tier2_max:
            # Read strictly from `orig` (observed past values) so errors never compound across long gaps.
            past_mean = _causal_same_hour_stat(orig, i, lookback_days=7, stat="mean", min_count=1)
            if past_mean is not None:
                out[i] = past_mean
                was_imputed[i] = True
                methods[i] = "tier2_past_same_hour_mean"
            elif last_valid_val is not None:
                out[i] = last_valid_val
                was_imputed[i] = True
                methods[i] = "tier2_ffill_fallback"
            else:
                methods[i] = "unimputed_start_gap"
            continue

        # Tier 3 (7-max_gap_hours): causal trailing 14-day same-hour median (>=2 past points).
        past_median = _causal_same_hour_stat(orig, i, lookback_days=14, stat="median", min_count=2)
        if past_median is not None:
            out[i] = past_median
            was_imputed[i] = True
            methods[i] = "tier3_past_same_hour_median"
        elif last_valid_val is None:
            methods[i] = "unimputed_start_gap"
        else:
            methods[i] = "unimputed_insufficient_history"

    return (
        pd.Series(out, index=series.index, dtype=float),
        pd.Series(was_imputed, index=series.index, dtype=bool),
        pd.Series(methods, index=series.index, dtype="object"),
        pd.Series(gap_hours, index=series.index, dtype=int),
    )


def apply_causal_imputation(
    df: pd.DataFrame,
    *,
    lat: float,
    lon: float,
    ts_col: str = "timestamp",
    metrics: Sequence[str] = DEFAULT_CAUSAL_IMPUTE_COLS,
    tier1_max: int = TIER1_MAX_HOURS,
    tier2_max: int = TIER2_MAX_HOURS,
    max_gap_hours: int = TIER3_MAX_HOURS,
) -> pd.DataFrame:
    """Apply causal imputation across all configured metrics without mutating `df`.

    Assumes `df` is sorted ascending on UTC hourly timestamps; sorts a copy if needed.
    """
    if df.empty:
        return df.copy()
    if ts_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{ts_col}'.")

    out = df.sort_values(ts_col, kind="mergesort").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(out[ts_col], utc=True)

    # Ensure sin/cos columns exist if wind_direction_deg is present.
    if "wind_direction_deg" in out.columns and ("wind_dir_sin" not in out.columns or "wind_dir_cos" not in out.columns):
        s_col, c_col = wind_deg_to_sincos(out["wind_direction_deg"])
        out["wind_dir_sin"] = s_col
        out["wind_dir_cos"] = c_col

    # Track precipitation explicitly WITHOUT interpolating or filling with zero.
    if "precipitation_mm" in out.columns:
        precip = pd.to_numeric(out["precipitation_mm"], errors="coerce")
        p_gaps = _consecutive_missing_counts(precip)
        out["precipitation_mm"] = precip
        out["precipitation_mm_was_imputed"] = False
        out["precipitation_mm_gap_hours"] = p_gaps
        out["precipitation_mm_impute_method"] = np.where(
            precip.notna(),
            "observed",
            np.where(p_gaps > max_gap_hours, "unimputed_max_gap", "unimputed_precip_policy"),
        )

    for col in metrics:
        if col not in out.columns:
            continue
        vals, flag, method, gap = impute_series_causal(
            out[col],
            timestamps_utc=ts_utc,
            is_uv=(col == "uv_index"),
            lat=lat,
            lon=lon,
            tier1_max=tier1_max,
            tier2_max=tier2_max,
            max_gap_hours=max_gap_hours,
        )
        out[col] = vals
        out[f"{col}_was_imputed"] = flag
        out[f"{col}_impute_method"] = method
        out[f"{col}_gap_hours"] = gap

    # Normalize imputed (sin, cos) vector onto unit circle and reconstruct wind_direction_deg.
    if "wind_dir_sin" in out.columns and "wind_dir_cos" in out.columns:
        s_arr = out["wind_dir_sin"].to_numpy(dtype=float)
        c_arr = out["wind_dir_cos"].to_numpy(dtype=float)
        sin_flag = out.get("wind_dir_sin_was_imputed", pd.Series(False, index=out.index)).to_numpy(dtype=bool)
        cos_flag = out.get("wind_dir_cos_was_imputed", pd.Series(False, index=out.index)).to_numpy(dtype=bool)
        either_imp = sin_flag | cos_flag
        norm = np.hypot(s_arr, c_arr)
        valid_norm = either_imp & np.isfinite(norm) & (norm > 1e-6)
        s_arr[valid_norm] = s_arr[valid_norm] / norm[valid_norm]
        c_arr[valid_norm] = c_arr[valid_norm] / norm[valid_norm]
        out["wind_dir_sin"] = s_arr
        out["wind_dir_cos"] = c_arr

        if "wind_direction_deg" in out.columns:
            reconstructed = sincos_to_wind_deg(out["wind_dir_sin"], out["wind_dir_cos"])
            orig_deg = pd.to_numeric(out["wind_direction_deg"], errors="coerce")
            out["wind_direction_deg"] = orig_deg.combine_first(reconstructed)
            out["wind_direction_deg_was_imputed"] = orig_deg.isna() & reconstructed.notna()
            out["wind_direction_deg_gap_hours"] = _consecutive_missing_counts(orig_deg)
            out["wind_direction_deg_impute_method"] = np.where(
                orig_deg.notna(),
                "observed",
                out.get("wind_dir_sin_impute_method", "unimputed_start_gap"),
            )

    return out


def _consecutive_missing_counts(series: pd.Series) -> pd.Series:
    counts = np.zeros(len(series), dtype=int)
    run = 0
    for idx, is_na in enumerate(series.isna().to_numpy()):
        if is_na:
            run += 1
            counts[idx] = run
        else:
            run = 0
    return pd.Series(counts, index=series.index, dtype=int)
