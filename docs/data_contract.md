# AgentWeather Canonical Hourly Data Contract (Phase 1)

**Primary key:** `timestamp` (`datetime64[ns, UTC]`, unique, sorted ascending, exact hourly boundary `HH:00:00+00:00`).  
**Display timezone:** `Asia/Karachi` (UTC+5, no daylight saving) — **conversion happens only in the UI/reports**, never in storage or models.  
**Forbidden feature:** `precipitation_probability` / `pop` is **never** ingested, stored as a feature, or passed to models (not consistently available historically).

Code enforcing this contract: [fusion.py](../src/data/fusion.py), [aqi.py](../src/data/aqi.py), [imputation.py](../src/data/imputation.py), [quality.py](../src/data/quality.py).

> **Note on folder structure:** `src/data/` holds Phase 1 ingestion clients, fusion, causal imputation, and quality checks; `src/features/` is reserved for Phase 2 feature engineering (updated in [README.md](../README.md#L18-L19)).

---

## 1. Canonical Feature & Target Columns

| Column Name | Dtype | Unit | Timestamp Convention | Live Source | History Source | Truth Source (Targets & Eval) | Karachi Valid Range |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `datetime64[ns, UTC]` | ISO 8601 UTC | Hour label `HH:00Z` | Normalized UTC | Normalized UTC | Primary key | Continuous hourly |
| `temperature_c` | `float64` | °C | **Instantaneous** at `HH:00Z` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[0.0, 50.0]` |
| `relative_humidity_pct` | `float64` | % | **Instantaneous** at `HH:00Z` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[5.0, 100.0]` |
| `precipitation_mm` | `float64` | mm | **Interval-ending sum** `(HH-1:00Z, HH:00Z]` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[0.0, 200.0]` |
| `rain_occurrence` *(derived Phase 2 target)* | `int8` / `bool` | `{0, 1}` | **Interval-ending** `(HH-1:00Z, HH:00Z]` | `precipitation_mm > 0.1` | `precipitation_mm > 0.1` | `precipitation_mm > 0.1` | `{0, 1}` |
| `pressure_hpa` | `float64` | hPa (MSL) | **Instantaneous** at `HH:00Z` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[960.0, 1045.0]` |
| `cloud_cover_pct` | `float64` | % | **Instantaneous** at `HH:00Z` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[0.0, 100.0]` |
| `wind_speed_kmh` | `float64` | km/h | **Instantaneous** at `HH:00Z` | Open-Meteo Forecast | Open-Meteo Historical Forecast | Open-Meteo Forecast (`past_days`) | `[0.0, 160.0]` |
| `wind_direction_deg` | `float64` | degrees `[0, 360)` | **Instantaneous** at `HH:00Z` (meteorological: FROM direction) | Open-Meteo Forecast | Open-Meteo Historical Forecast | Derived from `atan2(sin, cos) % 360` | `[0.0, 360.0]` |
| `wind_dir_sin` | `float64` | unitless `[-1, 1]` | **Instantaneous** at `HH:00Z` | `sin(radians(wind_direction_deg))` | `sin(radians(wind_direction_deg))` | Open-Meteo Forecast | `[-1.01, 1.01]` |
| `wind_dir_cos` | `float64` | unitless `[-1, 1]` | **Instantaneous** at `HH:00Z` | `cos(radians(wind_direction_deg))` | `cos(radians(wind_direction_deg))` | Open-Meteo Forecast | `[-1.01, 1.01]` |
| `uv_index` | `float64` | UV Index | **Interval-ending mean** `(HH-1:00Z, HH:00Z]` (preceding hour) | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 15.0]` |
| `pm2_5_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 1000.0]` |
| `pm10_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 2000.0]` |
| `o3_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 600.0]` |
| `no2_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 500.0]` |
| `so2_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 500.0]` |
| `co_ugm3` | `float64` | µg/m³ | **Instantaneous / hourly model step** at `HH:00Z` | Open-Meteo AQ (`cams_global`) | Open-Meteo AQ (`cams_global`, from `2022-08-04`) | Open-Meteo AQ (`cams_global`) | `[0.0, 20000.0]` |
| `aqi` | `float64` | US AQI `[0, 500]` | **Causal 24h trailing mean** `(HH-23:00Z .. HH:00Z]` | EPA 2024 breakpoints on CAMS pollutants | EPA 2024 breakpoints on CAMS pollutants | `aqi_epa2024_from_openmeteo` (`trailing_24h`) | `[0.0, 500.0]` |

> **Sub-hourly alignment rule (tested in `tests/test_fusion.py`):** If any source supplies a sub-hourly timestamp (e.g., `12:15Z`), **instantaneous** fields round to nearest hour (`12:00Z`), while **interval-ending sum** fields (`precipitation_mm`, `ow_rain_1h_mm`) use **`ceil('h')` (`13:00Z`)** so preceding-hour rainfall never leaks backward into `12:00Z`.
>
> **Delhi IST half-hour station timestamp rule:** Indian Standard Time (`Asia/Kolkata`, `UTC+5:30`) stations stamped at `:00 IST` (e.g., `11:00 IST`) arrive as **`:30 UTC`** (`05:30Z`) and are assigned to the **floored UTC hour** (`05:00Z`) for `aqicn_gt_median_aqi` aggregation. *(TODO: verify whether a 0h vs 1h lag better aligns `aqicn_gt_median_aqi` against CAMS `aqi` by cross-correlation once >= 14 days of live snapshots exist.)*

---

## 2. Raw Provenance Columns Stored Alongside Fused Rows

Every fused row keeps the unmerged source observations for auditing and drift/bias tracking:
- **Open-Meteo raw:** `om_temperature_c`, `om_relative_humidity_pct`, `om_precipitation_mm`, `om_pressure_hpa`, `om_cloud_cover_pct`, `om_wind_speed_kmh`, `om_wind_direction_deg`, `om_uv_index`, `om_pm2_5_ugm3`, `om_pm10_ugm3`, `om_o3_ugm3`, `om_no2_ugm3`, `om_so2_ugm3`, `om_co_ugm3`, `om_us_aqi`.
- **OpenWeather 2.5 raw (QA / live fallback only):** `ow_temperature_c`, `ow_relative_humidity_pct`, `ow_pressure_hpa`, `ow_cloud_cover_pct`, `ow_wind_speed_kmh` (converted from m/s × 3.6), `ow_wind_direction_deg`, `ow_rain_1h_mm`, `ow_aqi_1_5` *(1–5 categorical, NOT US AQI)*, `ow_pm2_5_ugm3`, `ow_pm10_ugm3`, `ow_o3_ugm3`, `ow_no2_ugm3`, `ow_so2_ugm3`, `ow_co_ugm3`.
- **AQICN `@11790` raw (QA only; station stale since `2025-03-04T11:00Z`):** `station_idx`, `aqicn_aqi`, `aqicn_iaqi_pm25`, `aqicn_temp_c`, `aqicn_humidity_pct`, `aqicn_pressure_hpa`, `aqicn_wind_ms`, `aqicn_dew_c`.
- **Derived AQI QA:** `aqi_epa2024_from_openmeteo`, `aqi_epa2024_dominant`.

---

## 3. Audit & Quality Metadata Columns

- **Provenance:** `source_used` (compact row summary) and `<metric>_source_used` (`"openmeteo"`, `"openmeteo_aq"`, `"epa2024_openmeteo_aq"`, `"openweather_fallback"`, `"missing"`).
- **Imputation:** `<metric>_was_imputed` (`bool`), `<metric>_impute_method` (`str`), `<metric>_gap_hours` (`int`). See [imputation_policy.md](imputation_policy.md).

---

## 4. US AQI Breakpoint Versioning

`aqi` uses **U.S. EPA 40 CFR Part 58, Appendix G (Final Rule effective May 6, 2024, 89 FR 16202)**:
- Key change vs legacy tables: `PM2.5` Good (`0–50`) upper bound lowered from `12.0` → **`9.0 µg/m³`**; Unhealthy (`151–200`) upper bound `150.4` → **`125.4 µg/m³`**; Very Unhealthy (`201–300`) upper bound `250.4` → **`225.4 µg/m³`**; Hazardous (`301–500`) single linear segment **`225.5–325.4 µg/m³`**.
- Trailing windows are strictly causal (ending at `t`): **24h trailing mean (`t-23..t`) for `PM2.5` / `PM10`** (matches Open-Meteo `us_aqi` at `corr=0.9980, MAE=1.41`; Open-Meteo itself uses `t-24..t-1`, `corr=0.9998, MAE=0.59`), 8h trailing mean for `O3` / `CO`, 1h for `NO2`, 1h (`AQI <= 200`) / 24h (`AQI > 200`) for `SO2`. (`nowcast_12h` and `shifted_24h` remain optional QA modes in `src/data/aqi.py`.)
- Gas conversions at EPA standard conditions (`25 °C`, `1 atm`): `O3: 1962 µg/m³/ppm`, `CO: 1145 µg/m³/ppm`, `NO2: 1.88 µg/m³/ppb`, `SO2: 2.62 µg/m³/ppb`.
