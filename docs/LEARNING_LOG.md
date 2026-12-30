# Learning Log

Running summary of ML engineering concepts, design trade-offs, and practical lessons learned across phases.

---

## Phase 0 — Project Setup, Feature Stores, and API Architecture

- **Feature Store (Hopsworks):** A centralized repository for ML features and metadata that enforces identical feature definitions across offline training and online/hourly inference, preventing training-serving skew and enabling idempotent upserts by primary key (`timestamp`).
- **Training-Serving Skew:** A mismatch between how features are sourced or computed during training versus production inference. Selecting Open-Meteo for `uv_index` in both backfill and live ingestion, and excluding historical-unavailable `precipitation_probability` inputs, prevents this failure mode upfront.
- **Secret Hygiene:** Separating `.env` (gitignored) from `.env.example` (committed placeholders) and redacting sensitive tokens from exception/log strings prevents accidental credential leaks in terminal logs or GitHub Actions output.
- **Python Version Pinning:** Pinning Python (`3.12.10` in `.python-version`) after verifying compatibility with `hopsworks[python]` keeps local development and CI/CD runners aligned.

---

## Phase 1 — Data Sources, Fusion, Data Contract, and Causal Imputation

- **Never Assume API Freshness or Coverage:** Live verification caught two silent data disasters before writing a single model line: AQICN `@11790` stopped updating on `2025-03-04` (664.7 days stale), and OpenWeather's `/air_pollution/history` timed out with HTTP 504 on `2026-12-29`. Always audit **actual responses**, not just docs.
- **Station Pinning Beats City Names:** Querying WAQI with `keyword=karachi` matched two stations in Afyon, **Turkey** (`afion karachisar`). Pinning `feed/@11790/` prevents silent sensor swaps.
- **API Timestamp Traps:** AQICN's `time.v` stores *local* wall-clock time disguised as UTC epoch seconds (5-hour shift for Karachi). Always prefer ISO 8601 strings carrying explicit timezone offsets (`time.iso`).
- **Model-Family Skew Inside One Provider:** Even within Open-Meteo, `Archive (ERA5)` differs systematically from `Forecast` (`+7.14%` RH bias, `29.1°` wind-dir MAE). The **Historical Forecast API** matches live `Forecast(past_days)` identically (`0.0` bias, `1.0` corr), eliminating backfill-vs-serving skew.
- **Scale Mismatch vs Comparable Units:** OpenWeather's `1–5` AQI is a coarse qualitative index, not the `0–500` US AQI scale (values `3–5` overlapped `84–166` EPA AQI). Computing US AQI ourselves via versioned May 2024 EPA breakpoints + causal 12h NowCast keeps target semantics transparent and reproducible across history and live runs.
- **Interval-Ending vs Instantaneous Timestamps:** Rainfall (`precipitation_mm`, `rain_1h_mm`) accumulates over the *preceding* hour, so sub-hourly timestamps must `ceil('h')`, never `round('h')`, to keep targets aligned to the right hour.
- **Strictly Causal Imputation:** Using `bfill` or linear interpolation leaks future observations into past timestamps. Tiered forward-fill + past same-hour-of-day stats, `sin/cos` wind imputation (avoiding the `350°/10° → 180°` wraparound trap), NOAA pure-Python solar-elevation night=0 UV, and leaving missing precipitation as `NaN` preserve zero future leakage — verified by mutating all data after time `t` and asserting earlier imputed outputs stay identical.
- **Windows Application Control Discipline:** Isolating notebook execution to `nbclient` (dropping `nbconvert`/`turbohtml`) kept the local environment clean without touching OS security policies.
- **Silent Geo-Lookup Drift:** `feed/geo:lat;lon/` silently jumped `590 km` across the border to Ahmedabad, India (`idx=13747`) when Karachi `@11790` went offline — proving why pinning station ID **and** asserting observation freshness (`age <= 6h`) are mandatory.
- **Verify Window Definitions Empirically:** Comparing `nowcast_12h` vs `trailing_24h` vs `shifted_24h` against Open-Meteo's per-pollutant `us_aqi_*` sub-indices immediately explained the `corr 0.66 -> 0.9998` gap in one 5-second test.

---

## Phase 1b — Multi-City Config Refactor (Delhi) & Hopsworks Connection Helper

- **Teaching Notes:**
  - Separating **secrets** (`.env`) from **domain config** (`config/cities/*.yaml`) prevents leaking environment-specific settings and lets us switch cities without editing code.
  - Strict schema validation (`missing`/`unknown` keys raise `ConfigError`) catches silent typos like `max_age_hrs` immediately at startup.
  - Multi-station **median + MAD outlier filtering** protects live ground-truth QA from stuck/faulty sensors (we literally saw Hyderabad `@14135` report `aqi=10` next to `87–92`!).
  - Always computing cyclical calendar features in **local time** (`Asia/Kolkata`, UTC+5:30) while storing timestamps in **UTC** ensures "morning rush hour" aligns to human behavior without timezone/DST bugs.
  - One centralized `connect_hopsworks()` context manager guarantees project-local gitignored cert dirs, cross-OS CI compatibility, secret redaction, and safe connection teardown even after exceptions.
- **3 Concept-Check Questions (Phase 1b):**
  1. Why do we compute **median** (with MAD outlier removal) across fresh Delhi AQICN stations instead of the **mean**?
  2. If we store UTC timestamps in Hopsworks, why must `hour_sin`/`hour_cos` be computed in `Asia/Kolkata` (`UTC+5:30`) rather than UTC?
  3. Why is `raw_observations` configured as **offline-only** while `fused_hourly` and `features_hourly` enable **online serving** in Hopsworks?

---

## Phase 2 — Feature Store Design, Past-Only Features & Live Pipeline

- **Teaching Notes:**
  - **Live lookback parity (`>= 336h`):** Live mode must fetch/read as far back as the longest imputation window (14-day Tier 3 = `336h`), not just the longest lag (`48h`), otherwise live imputation diverges from backfill.
  - **Keying raw snapshots by `(city, source, snapshot_hour)`:** Freezes `age_hours_at_ingest` and preserves `obs_time` separately, so delayed station updates are auditable and never silently overwritten.
  - **Never mix observation hours in a median:** Grouping AQICN readings by `obs_time` floored to UTC hour avoids blending a `06:00` reading with an `11:00` reading inside one "ground-truth" number.
  - **Source of truth vs derived:** `raw_observations` + `fused_hourly` are durable truth; `features_hourly` is rebuildable (new feature set = new FG version). `ingested_at` on both makes late-data revisions auditable.
  - **Hopsworks UTC round-trip & `ICEBERG`:** Testing a 1-row write/read *before* running the pipeline caught the missing `deltalake` default immediately and confirmed Hopsworks returns `datetime64[us, Etc/UTC]` with zero shift.
- **3 Concept-Check Questions (Phase 2):**
  1. Why would a 72-hour live lookback cause training/serving skew even though the longest lag feature is only `48h`?
  2. Why is `rain_occurrence = (precipitation_mm > 0.1)` set to `NaN` when `precipitation_mm` is missing, rather than `0.0`?
  3. Why do we store **unshifted** target columns in `features_hourly` and shift `t+1..t+24` only during training with a 24h purge gap?
Ek point monitor aur 45 km ka grid model alag kyun hote hain (local traffic, industry, ozone chemistry)?
Jis station se comparison kiya gaya wo ab zinda nahi, to us comparison se aap kya seekh sakte ho aur kya nahi?
Jab kisi zinda ground truth ke baghair CAMS par train kar rahe ho, to alerts ke liye us ka kya risk hai?