# Hopsworks Feature Store Design (Phase 2)

**Project:** `agentweatherjunaid` | **Host:** `eu-west.cloud.hopsworks.ai` | **Client:** `hopsworks==5.2.5`  
**Connection helper:** `src/utils/hopsworks_conn.py` (project-local gitignored `.hopsworks_certs/`, safe close).

---

## Verified Free-Tier Limits (2025–2026)

- **Projects:** 1 active serverless project (no credit card required).
- **Storage ceiling:** ~10–35 GB total across offline feature groups, metadata, and Model Registry.
- **Row / FG count:** No hard API limit on number of feature groups or rows; bounded by storage quota and multi-tenant RonDB online capacity.
- **Estimated AgentWeather footprint (3 years hourly ≈ 26,280 rows):** `< 50 MB` offline Parquet/Delta total — **< 0.5%** of free-tier storage.

---

## Feature Group Architecture (3 Core FGs for Phase 2)

All timestamps are stored in **UTC** (`event_time = "timestamp"`). Primary keys guarantee **idempotent upserts** on re-runs and late-data backfills.

| Feature Group (`name`, `v1`) | Primary Key | `event_time` | Online / Offline | Row Grain & Contents | Why Separate? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`raw_observations`** (`v1`) | `["city", "source", "timestamp"]` | `timestamp` | Offline only (`online_enabled=False`) | **One row per source per hour.** Sources: `openmeteo_weather`, `openmeteo_aq`, `openweather_weather`, `openweather_aq`, and one row **per AQICN station** (`aqicn_10111`, `aqicn_2554`, `aqicn_10705`, `aqicn_10124`) with `station_idx`, `observed_at_utc`, `age_hours`, `is_fresh`, `is_outlier`, raw metric columns (`float64`), `raw_status` (`ok`/`partial`/`error`). | Auditability, replayability, late-data correction, multi-station QA without mixing raw schemas or hitting online memory limits. |
| **`fused_hourly`** (`v1`) | `["city", "timestamp"]` | `timestamp` | Offline + Online (`online_enabled=True`) | **One row per city per hour.** Canonical fused weather, UV, pollutants, `aqi` (`om_us_aqi`, 24h-average AQI), `aqi_epa2024_qa`, `aqi_qa_warning`, `aqicn_gt_median_aqi` *(QA/cal only, never a feature/target)*, `wind_dir_sin`, `wind_dir_cos`, `*_was_imputed`, `*_impute_method`, `source_used`, `quality_flag_count`. | Single clean contract shared by EDA, dashboard, calibration, and feature engineering. Online enabled for fast latest-72h lookups. |
| **`features_hourly`** (`v1`) | `["city", "timestamp"]` | `timestamp` | Offline + Online (`online_enabled=True`) | **One row per city per hour.** Model-ready strictly past-only features computed identically in backfill and live: local-time cyclical encodings (`Asia/Kolkata` hour/dow/month sin/cos), wind sin/cos, lags (`1,2,3,6,12,24,48h`), rolling mean/std (`3,6,24h`), 1h/3h/24h rate of change, pollutant ratios/differences, plus unshifted current target columns (`aqi`, `temperature_c`, `precipitation_mm`, `rain_occurrence`, `relative_humidity_pct`, `uv_index`, `wind_speed_kmh`, `wind_dir_sin`, `wind_dir_cos`) for Phase 3 target shifting (`t+1..t+24`). | Prevents training-serving skew; online store lets hourly inference fetch the exact latest feature row in milliseconds. |

---

## Reserved Future Feature Groups (NOT created in Phase 2)

Logged here only to confirm free-tier headroom: `forecast_ledger_v1`, `agent_call_log_v1`, `pipeline_failure_log_v1`, `drift_log_v1` (created in Phases 4–5).

---

## Key Operational Rules

- **Primary key idempotency:** Re-running the same UTC hour overwrites via Hopsworks upsert — zero duplicate rows.
- **No leakage:** `features_hourly` stores features computable at time `t` using only observations `<= t`. Future targets `t+1..t+24` are shifted **during training only** (Phase 3), with a **24h purge gap** between train/val/test splits.
- **AQI ground-truth isolation:** `aqicn_gt_median_aqi` exists only in `raw_observations` and `fused_hourly` (QA/alert/calibration), **excluded** from `features_hourly` model inputs.
- **Online storage hygiene:** Only `fused_hourly` and `features_hourly` enable RonDB online serving (small width, 1 row/city/hour); bulky `raw_observations` stays offline-only.
