# AgentWeather Feature Catalog (`features_hourly` v1)

All features at row timestamp `t` (UTC) are **strictly past-only** (`<= t`).  
Future targets (`t+1 .. t+24`) are **never** stored here; they are created by shifting inside training scripts (Phase 3) with a **24-hour purge gap** between splits.

- **Local time basis:** `display_timezone` from `config/cities/<slug>.yaml` (`Asia/Kolkata`, UTC+5:30 for Delhi; `Asia/Karachi`, UTC+5:00 for Karachi). Storage stays **UTC**.
- **Forbidden columns:** `precipitation_probability` / `pop`, `aqicn_gt_median_aqi`, any raw `aqicn_*` station reading.
- **Lookback requirement:** `>= 48h` for lags/rolling/ROC, `>= 336h` (14 days) upstream for causal Tier 3 imputation.

---

## 1. Local-Time Cyclical Encodings (`6` features)

| Feature | Formula | Purpose |
| :--- | :--- | :--- |
| `hour_sin`, `hour_cos` | `sin/cos(2π * local_hour / 24)` | Smooth diurnal cycle (peak heat, UV, rush-hour NO2) |
| `dow_sin`, `dow_cos` | `sin/cos(2π * local_dayofweek / 7)` | Weekday vs weekend traffic/emissions pattern |
| `month_sin`, `month_cos` | `sin/cos(2π * (local_month - 1) / 12)` | Seasonality (Delhi winter smog vs monsoon vs summer) |

## 2. Current State & Target Columns (`17` columns, unshifted at `t`)

| Column | Role |
| :--- | :--- |
| `temperature_c`, `relative_humidity_pct`, `precipitation_mm`, `uv_index`, `wind_speed_kmh`, `wind_dir_sin`, `wind_dir_cos`, `aqi` | Base signals & Phase 3 regression targets (`t+1..t+24`) |
| `rain_occurrence` | Derived binary rain flag: `int(precipitation_mm > 0.1)` (NaN stays NaN!) — Phase 3 classification target |
| `pressure_hpa`, `cloud_cover_pct` | Auxiliary meteorological state features |
| `pm2_5_ugm3`, `pm10_ugm3`, `o3_ugm3`, `no2_ugm3`, `so2_ugm3`, `co_ugm3` | Pollutant concentrations (µg/m³) |

## 3. Autoregressive Lags (`1, 2, 3, 6, 12, 24, 48h` = `7 × 9 = 63` features)

Computed with `series.shift(lag)` for base metrics: `aqi`, `temperature_c`, `relative_humidity_pct`, `precipitation_mm`, `uv_index`, `wind_speed_kmh`, `wind_dir_sin`, `wind_dir_cos`, `pm2_5_ugm3`.  
Naming: `<metric>_lag_<h>h` (e.g., `aqi_lag_24h` is also the **seasonal-naive baseline** anchor).

## 4. Past-Only Rolling Mean & Std (`3, 6, 24h` = `6 × 6 = 36` features)

Computed with `series.rolling(window=w, min_periods=w).mean()` / `.std(ddof=0)` ending at `t` (no future values!) for: `aqi`, `temperature_c`, `relative_humidity_pct`, `wind_speed_kmh`, `pm2_5_ugm3`, `pressure_hpa`.  
Naming: `<metric>_roll_mean_<w>h`, `<metric>_roll_std_<w>h`.  
Plus `precip_roll_sum_3h`, `precip_roll_sum_6h`, `precip_roll_sum_24h` (cumulative recent rainfall, `3` features).

## 5. Rate of Change (`1, 3, 24h` = `3 × 6 = 18` features)

Computed as `series - series.shift(h)` for: `aqi`, `temperature_c`, `relative_humidity_pct`, `pressure_hpa`, `wind_speed_kmh`, `pm2_5_ugm3`.  
Naming: `<metric>_roc_<h>h` (e.g., falling `pressure_hpa_roc_3h` signals approaching rain; rising `pm2_5_ugm3_roc_3h` signals inversion buildup).

## 6. Pollutant Domain Features (`5` features)

| Feature | Formula | Physical Meaning |
| :--- | :--- | :--- |
| `pm2_5_to_pm10_ratio` | `pm2_5 / max(pm10, 1.0)` | High → combustion/smoke; low → coarse dust |
| `pm_total_ugm3` | `pm2_5 + pm10` | Combined particulate load |
| `no2_o3_ratio` | `no2 / max(o3, 1.0)` | Fresh traffic NOx vs photochemical ozone regime |
| `pm2_5_lag_24h_diff` | `pm2_5 - pm2_5_lag_24h` | Day-over-day particulate trend |
| `aqi_vs_24h_mean` | `aqi - aqi_roll_mean_24h` | Short-term deviation from trailing daily baseline |

## 7. Audit Metadata

`city` (PK), `timestamp` (PK, UTC `event_time`), `ingested_at` (UTC write timestamp).
