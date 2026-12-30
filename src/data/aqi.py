"""US EPA AQI (2024 Final Rule) calculator and gas unit conversions.

Reference:
    U.S. EPA, "Technical Assistance Document for the Reporting of Daily Air Quality"
    and 40 CFR Part 58, Appendix G (PM2.5 breakpoints updated effective May 6, 2024,
    89 FR 16202).

All rolling/NowCast windows are strictly causal (past-only: ending at timestamp `t`)
so backfill and live hourly inference produce identical values with zero future leakage.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

# Standard molar mass conversions at 25 °C and 1 atm (EPA TAD standard conditions):
#   ppm = (ug/m3) * 24.45 / (MW * 1000)
#   ppb = (ug/m3) * 24.45 / MW
UGM3_PER_PPM_O3 = 1962.0   # MW(O3) = 48.00 g/mol
UGM3_PER_PPM_CO = 1145.0   # MW(CO) = 28.01 g/mol
UGM3_PER_PPB_NO2 = 1.88    # MW(NO2) = 46.01 g/mol
UGM3_PER_PPB_SO2 = 2.62    # MW(SO2) = 64.07 g/mol

# Breakpoint tuples: (C_lo, C_hi, I_lo, I_hi)
PM25_2024_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),  # 2024 rule: single linear segment for 301-500
)

PM10_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 54.0, 0, 50),
    (55.0, 154.0, 51, 100),
    (155.0, 254.0, 101, 150),
    (255.0, 354.0, 151, 200),
    (355.0, 424.0, 201, 300),
    (425.0, 504.0, 301, 400),
    (505.0, 604.0, 401, 500),
)

O3_8H_PPM_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.000, 0.054, 0, 50),
    (0.055, 0.070, 51, 100),
    (0.071, 0.085, 101, 150),
    (0.086, 0.105, 151, 200),
    (0.106, 0.200, 201, 300),
)

O3_1H_PPM_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.125, 0.164, 101, 150),
    (0.165, 0.204, 151, 200),
    (0.205, 0.404, 201, 300),
    (0.405, 0.504, 301, 400),
    (0.505, 0.604, 401, 500),
)

CO_8H_PPM_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 4.4, 0, 50),
    (4.5, 9.4, 51, 100),
    (9.5, 12.4, 101, 150),
    (12.5, 15.4, 151, 200),
    (15.5, 30.4, 201, 300),
    (30.5, 40.4, 301, 400),
    (40.5, 50.4, 401, 500),
)

NO2_1H_PPB_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 53.0, 0, 50),
    (54.0, 100.0, 51, 100),
    (101.0, 360.0, 101, 150),
    (361.0, 649.0, 151, 200),
    (650.0, 1249.0, 201, 300),
    (1250.0, 1649.0, 301, 400),
    (1650.0, 2049.0, 401, 500),
)

SO2_PPB_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 35.0, 0, 50),
    (36.0, 75.0, 51, 100),
    (76.0, 185.0, 101, 150),
    (186.0, 304.0, 151, 200),
    (305.0, 604.0, 201, 300),
    (605.0, 804.0, 301, 400),
    (805.0, 1004.0, 401, 500),
)


def _truncate(value: float, decimals: int) -> float:
    factor = 10**decimals
    return math.floor(value * factor + 1e-12) / factor


def _linear_subindex(
    concentration: float | None,
    breakpoints: Sequence[tuple[float, float, int, int]],
    *,
    decimals: int,
    cap_at_max: bool = True,
) -> float | None:
    """Apply EPA linear interpolation after required decimal truncation."""
    if concentration is None or not math.isfinite(concentration) or concentration < 0:
        return None
    conc = _truncate(float(concentration), decimals)
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= conc <= c_hi:
            val = ((i_hi - i_lo) / (c_hi - c_lo)) * (conc - c_lo) + i_lo
            return float(round(val))
    # Above the highest breakpoint: cap at 500 (or extrapolate if cap_at_max=False).
    if conc > breakpoints[-1][1]:
        if cap_at_max:
            return float(breakpoints[-1][3])
        c_lo, c_hi, i_lo, i_hi = breakpoints[-1]
        val = ((i_hi - i_lo) / (c_hi - c_lo)) * (conc - c_lo) + i_lo
        return float(round(val))
    return None


def pm_nowcast_single(values_oldest_to_newest: Sequence[float], *, min_recent_valid: int = 2) -> float | None:
    """Compute EPA NowCast concentration from the trailing 12 hourly values (oldest -> newest).

    Per EPA NowCast algorithm:
    - Requires at least 2 of the 3 most recent hours to be valid.
    - Weight factor w* = c_min / c_max; w = max(w*, 0.5).
    - Weighted average = sum(w^i * c_i) / sum(w^i) where i=0 is most recent hour.
    """
    window = list(values_oldest_to_newest)[-12:]
    if not window:
        return None
    # Reverse so index 0 is the current (most recent) hour t.
    rev = list(reversed(window))
    recent_3_valid = sum(1 for v in rev[:3] if v is not None and math.isfinite(v) and v >= 0)
    if recent_3_valid < min_recent_valid:
        return None

    valid = [float(v) for v in rev if v is not None and math.isfinite(v) and v >= 0]
    if not valid:
        return None
    c_max = max(valid)
    c_min = min(valid)
    if c_max == 0.0:
        return 0.0
    w_star = c_min / c_max
    weight = max(w_star, 0.5)

    num = 0.0
    den = 0.0
    for i, val in enumerate(rev):
        if val is None or not math.isfinite(val) or val < 0:
            continue
        w_i = weight**i
        num += w_i * float(val)
        den += w_i
    return num / den if den > 0 else None


def pm_nowcast_causal(series: pd.Series) -> pd.Series:
    """Compute strictly causal 12-hour EPA NowCast series (uses only t-11..t)."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for idx in range(len(values)):
        start = max(0, idx - 11)
        nc = pm_nowcast_single(values[start : idx + 1], min_recent_valid=1 if idx == 0 else 2)
        if nc is not None:
            out[idx] = nc
    return pd.Series(out, index=series.index, dtype=float)


def compute_us_aqi_2024(
    *,
    pm2_5_ugm3: float | None = None,
    pm10_ugm3: float | None = None,
    o3_8h_ugm3: float | None = None,
    o3_1h_ugm3: float | None = None,
    co_8h_ugm3: float | None = None,
    no2_1h_ugm3: float | None = None,
    so2_1h_ugm3: float | None = None,
    so2_24h_ugm3: float | None = None,
) -> tuple[float | None, dict[str, float]]:
    """Compute EPA 2024 US AQI and individual pollutant sub-indices from concentrations."""
    subindices: dict[str, float] = {}

    pm25_i = _linear_subindex(pm2_5_ugm3, PM25_2024_BREAKPOINTS, decimals=1)
    if pm25_i is not None:
        subindices["pm2_5"] = pm25_i

    pm10_i = _linear_subindex(pm10_ugm3, PM10_BREAKPOINTS, decimals=0)
    if pm10_i is not None:
        subindices["pm10"] = pm10_i

    o3_candidates: list[float] = []
    if o3_8h_ugm3 is not None and math.isfinite(o3_8h_ugm3) and o3_8h_ugm3 >= 0:
        o3_8h_i = _linear_subindex(o3_8h_ugm3 / UGM3_PER_PPM_O3, O3_8H_PPM_BREAKPOINTS, decimals=3)
        if o3_8h_i is not None and o3_8h_i <= 300:
            o3_candidates.append(o3_8h_i)
    if o3_1h_ugm3 is not None and math.isfinite(o3_1h_ugm3) and o3_1h_ugm3 >= 0:
        o3_1h_ppm = _truncate(o3_1h_ugm3 / UGM3_PER_PPM_O3, 3)
        if o3_1h_ppm >= 0.125:
            o3_1h_i = _linear_subindex(o3_1h_ppm, O3_1H_PPM_BREAKPOINTS, decimals=3)
            if o3_1h_i is not None:
                o3_candidates.append(o3_1h_i)
    if o3_candidates:
        subindices["o3"] = max(o3_candidates)

    if co_8h_ugm3 is not None and math.isfinite(co_8h_ugm3) and co_8h_ugm3 >= 0:
        co_i = _linear_subindex(co_8h_ugm3 / UGM3_PER_PPM_CO, CO_8H_PPM_BREAKPOINTS, decimals=1)
        if co_i is not None:
            subindices["co"] = co_i

    if no2_1h_ugm3 is not None and math.isfinite(no2_1h_ugm3) and no2_1h_ugm3 >= 0:
        no2_i = _linear_subindex(no2_1h_ugm3 / UGM3_PER_PPB_NO2, NO2_1H_PPB_BREAKPOINTS, decimals=0)
        if no2_i is not None:
            subindices["no2"] = no2_i

    # EPA rule: 1-hr SO2 defines AQI <= 200; 24-hr SO2 defines AQI > 200.
    so2_val: float | None = None
    if so2_1h_ugm3 is not None and math.isfinite(so2_1h_ugm3) and so2_1h_ugm3 >= 0:
        so2_1h_i = _linear_subindex(so2_1h_ugm3 / UGM3_PER_PPB_SO2, SO2_PPB_BREAKPOINTS, decimals=0)
        if so2_1h_i is not None and so2_1h_i <= 200:
            so2_val = so2_1h_i
    if so2_24h_ugm3 is not None and math.isfinite(so2_24h_ugm3) and so2_24h_ugm3 >= 0:
        so2_24h_i = _linear_subindex(so2_24h_ugm3 / UGM3_PER_PPB_SO2, SO2_PPB_BREAKPOINTS, decimals=0)
        if so2_24h_i is not None and (so2_24h_i > 200 or so2_val is None):
            so2_val = so2_24h_i
    if so2_val is not None:
        subindices["so2"] = so2_val

    if not subindices:
        return None, {}
    return max(subindices.values()), subindices


def compute_hourly_us_aqi_series(
    df: pd.DataFrame,
    *,
    pm2_5_col: str = "pm2_5_ugm3",
    pm10_col: str = "pm10_ugm3",
    o3_col: str = "o3_ugm3",
    co_col: str = "co_ugm3",
    no2_col: str = "no2_ugm3",
    so2_col: str = "so2_ugm3",
    pm_averaging: str = "trailing_24h",
) -> pd.DataFrame:
    """Compute strictly causal hourly 24h-average US AQI (EPA 2024 breakpoints).

    Used as the QA cross-check against Open-Meteo CAMS `us_aqi` (which is the canonical
    AQI target). Warn when mean absolute difference over the last 48h exceeds 5.0.
    Empirical 14-day comparison vs Open-Meteo `us_aqi_pm2_5`:
    - `nowcast_12h`:  corr=0.6556, MAE=18.68
    - `trailing_24h`: corr=0.9980, MAE=1.41
    - `shifted_24h`:  corr=0.9998, MAE=0.59

    Args:
        pm_averaging: One of `'trailing_24h'` (default canonical target), `'shifted_24h'`,
            or `'nowcast_12h'` (EPA real-time monitor NowCast).

    Assumes rows are sorted ascending by UTC timestamp with regular hourly cadence.
    Does not mutate the input DataFrame.
    """
    if pm_averaging not in {"trailing_24h", "shifted_24h", "nowcast_12h"}:
        raise ValueError(f"Unsupported pm_averaging '{pm_averaging}'.")

    n = len(df)
    pm25_raw = pd.to_numeric(df[pm2_5_col], errors="coerce") if pm2_5_col in df.columns else pd.Series(np.nan, index=df.index)
    pm10_raw = pd.to_numeric(df[pm10_col], errors="coerce") if pm10_col in df.columns else pd.Series(np.nan, index=df.index)

    if pm_averaging == "trailing_24h":
        pm25_agg = pm25_raw.rolling(24, min_periods=1).mean()
        pm10_agg = pm10_raw.rolling(24, min_periods=1).mean()
    elif pm_averaging == "shifted_24h":
        pm25_agg = pm25_raw.shift(1).rolling(24, min_periods=1).mean()
        pm10_agg = pm10_raw.shift(1).rolling(24, min_periods=1).mean()
    else:
        pm25_agg = pm_nowcast_causal(pm25_raw)
        pm10_agg = pm_nowcast_causal(pm10_raw)

    o3_1h = pd.to_numeric(df[o3_col], errors="coerce") if o3_col in df.columns else pd.Series(np.nan, index=df.index)
    o3_8h = o3_1h.rolling(8, min_periods=1).mean()
    co_1h = pd.to_numeric(df[co_col], errors="coerce") if co_col in df.columns else pd.Series(np.nan, index=df.index)
    co_8h = co_1h.rolling(8, min_periods=1).mean()
    no2_1h = pd.to_numeric(df[no2_col], errors="coerce") if no2_col in df.columns else pd.Series(np.nan, index=df.index)
    so2_1h = pd.to_numeric(df[so2_col], errors="coerce") if so2_col in df.columns else pd.Series(np.nan, index=df.index)
    so2_24h = so2_1h.rolling(24, min_periods=1).mean()

    aqi_vals = np.full(n, np.nan, dtype=float)
    pm25_sub = np.full(n, np.nan, dtype=float)
    pm10_sub = np.full(n, np.nan, dtype=float)
    dom_pol: list[str | None] = [None] * n

    for pos in range(n):
        aqi_v, subs = compute_us_aqi_2024(
            pm2_5_ugm3=None if pd.isna(pm25_agg.iloc[pos]) else float(pm25_agg.iloc[pos]),
            pm10_ugm3=None if pd.isna(pm10_agg.iloc[pos]) else float(pm10_agg.iloc[pos]),
            o3_8h_ugm3=None if pd.isna(o3_8h.iloc[pos]) else float(o3_8h.iloc[pos]),
            o3_1h_ugm3=None if pd.isna(o3_1h.iloc[pos]) else float(o3_1h.iloc[pos]),
            co_8h_ugm3=None if pd.isna(co_8h.iloc[pos]) else float(co_8h.iloc[pos]),
            no2_1h_ugm3=None if pd.isna(no2_1h.iloc[pos]) else float(no2_1h.iloc[pos]),
            so2_1h_ugm3=None if pd.isna(so2_1h.iloc[pos]) else float(so2_1h.iloc[pos]),
            so2_24h_ugm3=None if pd.isna(so2_24h.iloc[pos]) else float(so2_24h.iloc[pos]),
        )
        if aqi_v is not None:
            aqi_vals[pos] = aqi_v
            dom_pol[pos] = max(subs, key=lambda k: subs[k])
        if "pm2_5" in subs:
            pm25_sub[pos] = subs["pm2_5"]
        if "pm10" in subs:
            pm10_sub[pos] = subs["pm10"]

    return pd.DataFrame(
        {
            "aqi_epa2024": aqi_vals,
            "aqi_epa2024_pm2_5": pm25_sub,
            "aqi_epa2024_pm10": pm10_sub,
            "aqi_epa2024_dominant": dom_pol,
        },
        index=df.index,
    )


def cross_check_aqi_qa(
    provider_us_aqi: pd.Series,
    computed_epa2024: pd.Series,
    *,
    window_hours: int = 48,
    max_mean_abs_diff: float = 5.0,
) -> dict[str, float | int | bool | None]:
    """Compare Open-Meteo `us_aqi` vs our EPA-2024 24h-average AQI over the last `window_hours`.

    Flags a warning when mean absolute difference exceeds `max_mean_abs_diff` (default 5.0).
    """
    a = pd.to_numeric(provider_us_aqi, errors="coerce").tail(window_hours)
    b = pd.to_numeric(computed_epa2024, errors="coerce").tail(window_hours)
    valid = a.notna() & b.notna()
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"n_valid": 0, "mean_abs_diff": None, "warning": False}
    mad = float((a[valid] - b[valid]).abs().mean())
    return {"n_valid": n_valid, "mean_abs_diff": round(mad, 3), "warning": mad > max_mean_abs_diff}
