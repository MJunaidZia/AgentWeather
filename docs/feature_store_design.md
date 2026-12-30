# Hopsworks Feature Store Design (Phase 2 — Approved)

**Project:** `agentweatherjunaid` | **Host:** `eu-west.cloud.hopsworks.ai` | **Client:** `hopsworks==5.2.5`  
**Connection helper:** `src/utils/hopsworks_conn.py` (project-local gitignored `.hopsworks_certs/`, safe close, single UTC normalization helper `normalize_hopsworks_utc_timestamps()`).

---

## Verified Free-Tier Limits & Online Store Decision

- **Free-tier limits (2025–2026):** 1 active serverless project (no credit card), ~10–35 GB total storage; no hard row/FG count cap. Estimated 3-year hourly footprint (`~26,280` rows): `< 50 MB` (`< 0.5%`).
- **Online store (`online_enabled`):** Hopsworks Serverless includes managed RonDB online storage and supports `online_enabled=True` on small feature groups via the standard `.insert(df)` API (sync write path). Therefore:
  - `raw_observations` (`v1`): **offline-only** (`online_enabled=False`)
  - `fused_hourly` (`v1`): **offline-only** (`online_enabled=False`) — avoids unnecessary RonDB memory overhead
  - `features_hourly` (`v1`): **online + offline** (`online_enabled=True`, small single-row-per-hour grain for fast live inference; falls back gracefully to offline-only only if the cluster rejects it).
- **Table format (`time_travel_format="ICEBERG"`):** Hopsworks `5.2.5` defaults to `DELTA`, which requires installing `deltalake` (not installed). Using `ICEBERG` works cleanly with the already-installed `pyiceberg==0.12.0` via Hopsworks' materialization job (zero extra compiled dependencies).
- **UTC round-trip verification (`2026-12-30`):** Wrote `2026-12-30T05:00:00Z` / `2026-12-30T06:15:30Z` to `raw_observations` v1 and read back **`datetime64[us, Etc/UTC]`** with zero hour shift. Always pass reads through `normalize_hopsworks_utc_timestamps()` in `src/utils/hopsworks_conn.py`.

---

## Source of Truth & Versioning Policy

- **`raw_observations` (`v1`) and `fused_hourly` (`v1`)** are the immutable-keyed **sources of truth**.
- **`features_hourly` (`v1`)** is **derived and completely rebuildable** from `fused_hourly`. Any breaking change to the feature set creates a **new feature group version** (e.g., `v2`) rather than mutating `v1` in place.
- Every table carries **`ingested_at`** (UTC) to audit revisions and late-data overwrites.

---

## Feature Group Schemas

| Feature Group (`v1`) | Primary Key | `event_time` | Online | Grain & Key Columns |
| :--- | :--- | :--- | :---: | :--- |
| **`raw_observations`** | `["city", "source", "snapshot_hour"]` | `snapshot_hour` | `False` | 1 row per source per UTC hour. Sources: `openmeteo_weather`, `openmeteo_aq`, `openweather_weather`, `openweather_aq`, and each pinned station (`aqicn_10111`, `aqicn_2554`, `aqicn_10705`, `aqicn_10124`). Columns include `obs_time` (actual UTC observation timestamp), `ingested_at` (UTC write time), `age_hours_at_ingest` (frozen at ingestion so retries/later runs never overwrite age), `station_idx`, `is_fresh`, `is_outlier`, raw metric values, `raw_status` (`ok`/`partial`/`error`). |
| **`fused_hourly`** | `["city", "timestamp"]` | `timestamp` | `False` | 1 row per city per UTC hour. Canonical fused weather, UV, pollutants, `aqi` (`om_us_aqi`, 24h-average AQI), `aqi_epa2024_qa`, `aqi_qa_warning`, `aqicn_gt_median_aqi` *(keyed by **observation hour**, median over fresh same-obs-hour stations with MAD outlier filter — NEVER mixed across obs hours; QA/cal only)*, `aqicn_gt_station_count`, `aqicn_gt_outlier_ids`, `*_was_imputed`, `*_impute_method`, `source_used`, `quality_flag_count`, **`ingested_at`**. |
| **`features_hourly`** | `["city", "timestamp"]` | `timestamp` | `True` *(verified live)* | 1 row per city per UTC hour. Strictly past-only ML features (local-time cyclical encodings, wind sin/cos, lags 1/2/3/6/12/24/48h, rolling mean/std 3/6/24h, ROC 1/3/24h, pollutant ratios/sums) + unshifted current target columns (`aqi`, `temperature_c`, `precipitation_mm`, `rain_occurrence`, `relative_humidity_pct`, `uv_index`, `wind_speed_kmh`, `wind_dir_sin`, `wind_dir_cos`) + **`ingested_at`**. **NO** `aqicn_gt_median_aqi`, **NO** `precipitation_probability`. |

> **Why `(city, source, snapshot_hour)` for `raw_observations`?**  
> For AQICN, a station may report an older observation hour (e.g., `06:00Z` fetched at `11:00Z`, `age=5.0h`). Keying by `snapshot_hour` preserves **every** hourly fetch snapshot and freezes `age_hours_at_ingest`, while `obs_time` lets downstream QA align readings to their true observation hour for `aqicn_gt_median_aqi`.

---

## Live Lookback Rule (Parity with Backfill)

- Live mode loads **`LIVE_LOOKBACK_HOURS = max(IMPUTATION_MAX_LOOKBACK_HOURS=336, FEATURE_MAX_LOOKBACK_HOURS=48) = 336h` (14 days)** from `fused_hourly` (plus freshly fetched hours) before running causal imputation and feature engineering.
- That guarantees **exact parity** between live and backfill imputation (Tier 3 uses a 14-day trailing same-hour median) and all lag/rolling features.
- Tested directly in `tests/test_feature_pipeline.py` (gap imputed in live mode == same gap imputed in backfill mode).

---

## Reserved Future Feature Groups (NOT created in Phase 2)

`forecast_ledger_v1`, `agent_call_log_v1`, `pipeline_failure_log_v1`, `drift_log_v1` (Phases 4–5).
