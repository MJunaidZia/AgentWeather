# AgentWeather Data Sources Audit (Phase 1)

**Audit date:** `2026-12-29` | **Target location:** Karachi, Pakistan (`24.8607, 67.0011`, stored in **UTC**, display timezone `Asia/Karachi`, UTC+5, no DST).

All findings below combine **current official API documentation** and **live empirical probes** executed from `scripts/fetch_samples.py` and `notebooks/01_source_comparison.ipynb`.

---

## Summary Comparison Table

| Source / Endpoint | Key Fields | Units | Resolution | Timestamp Convention | Update Freq | History Depth (Karachi) | Rate Limits (Free Tier) | Known Gaps / Live Findings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenWeather 2.5 Weather** (`/data/2.5/weather`, `/forecast`) | `temp`, `humidity`, `pressure`, `clouds.all`, `wind.speed`, `wind.deg`, `rain.1h`/`3h` | °C, %, hPa, %, **m/s**, deg, mm | Current (~10 min) + 5d/3h forecast | `dt`: Unix UTC seconds; `rain.1h` = preceding 1h sum | ~10 min (current), 3h (forecast) | **None on free tier** (paid / One Call 3.0 requires card) | 60 calls/min, 1,000,000 calls/mo | No UV index; no free history; wind speed is **m/s** (must ×3.6); `wind_speed_kmh` biased `+8.66 km/h` vs Open-Meteo |
| **OpenWeather 2.5 Air Pollution** (`/air_pollution`, `/forecast`, `/history`) | `main.aqi` (1–5), `pm2_5`, `pm10`, `o3`, `no2`, `so2`, `co`, `no`, `nh3` | Index **1–5**; all gases/PM in **µg/m³** | Hourly | `dt`: Unix UTC seconds (instantaneous/hourly model step) | Hourly | Documented from **2020-11-27** | 60 calls/min, 1,000,000 calls/mo | **HTTP 504 / ReadTimeout on 2026-12-29** for 14d, 7d, AND 1d `/history` calls; `main.aqi` is 1–5 (NOT US AQI 0–500); PM2.5 biased `+25.5 µg/m³` vs CAMS |
| **AQICN / WAQI** (`/feed/@11790/`) | `aqi`, `dominentpol`, `iaqi.{pm25,t,h,p,w,dew}`, daily forecast | `aqi`/pollutants = EPA sub-index (NOT µg/m³); weather native | Station-dependent (~1h when active) | **QUIRK:** `time.v` encodes *local* wall-clock as UTC! Always parse **`time.iso`** | Hourly when active | **None in JSON API** (current + daily forecast; deep archive is web portal only) | ~1,000 req/min default, non-commercial fair use | **Station `@11790` stale since `2025-03-04T11:00:00Z` (664.7 days old)**; only reports `pm25` (no `pm10`/`o3`/`no2`/`so2`/`co`) |
| **Open-Meteo Weather Forecast** (`api.open-meteo.com/v1/forecast`) | `temperature_2m`, `relative_humidity_2m`, `precipitation`, `pressure_msl`, `cloud_cover`, `wind_speed_10m`, `wind_direction_10m` | °C, %, mm, hPa, %, km/h (requested), deg | Hourly | Explicit `timezone=UTC`; `precipitation` = **preceding 1h sum**; state vars = instantaneous | Hourly / model cycle (~6h IFS) | `past_days` up to **92 days** (past model runs) | 600/min, 5,000/h, 10,000/day (non-commercial, weighted by vars) | Free, no key; `past_days` returns stitched recent runs |
| **Open-Meteo Historical Forecast** (`historical-forecast-api.open-meteo.com/v1/forecast`) | Same schema as Weather Forecast API | Same as Forecast API | Hourly | Explicit `timezone=UTC`; identical to Forecast API | Seamless stitched archive | **Verified live `24/24` back to `2021-01-01`** for Karachi | Same free Open-Meteo limits | Best training backfill match to live Forecast (`0.0` bias, `0.0` MAE, `1.0` corr over 14d!) |
| **Open-Meteo Historical Archive** (`archive-api.open-meteo.com/v1/archive`) | Same weather vars (`ERA5` / `ERA5-Land` / default `best_match` seamless) | Same as Forecast API | Hourly | Explicit `timezone=UTC`; `precipitation` = preceding 1h sum | Daily reanalysis updates | Back to **1940** | Same free Open-Meteo limits | **Explicit `models=era5` lags 5–6 days** (verified: stopped at `2026-12-23T23:00Z` on `2026-12-29`). Significant skew vs Forecast (RH bias `+7.14%`, wind MAE `3.65 km/h`). Default `best_match` silently stitches IFS for recent days! |
| **Open-Meteo Air Quality** (`air-quality-api.open-meteo.com/v1/air-quality`, `domains=cams_global`) | `us_aqi`, `pm2_5`, `pm10`, `ozone`, `nitrogen_dioxide`, `sulphur_dioxide`, `carbon_monoxide`, `uv_index` | Unitless indices; all pollutants in **µg/m³** | Hourly (~45 km CAMS global grid) | Explicit `timezone=UTC`; `uv_index` = preceding 1h mean; pollutants = hourly model step | CAMS 12h forecast cycles | **Verified live start: `2022-08-04`** (`2022-08-03` = 0/24, `2022-08-04` = 24/24) | Same free Open-Meteo limits | Coarse ~45 km grid smooths local urban PM2.5 spikes (`-48` to `-83` AQI vs `@11790` on `2025-03-04T11:00Z`); live feed 96/96 non-null |

---

## Answers to Specific Audit Questions (1a–1d)

### 1(a). Does the free OpenWeather tier provide historical air pollution? Historical weather?
- **Historical air pollution: YES (in plan/docs, degraded live on 2026-12-29).** The free plan includes `/data/2.5/air_pollution/history` (60/min, 1M/mo) with documented depth back to **November 27, 2020** ([OpenWeather Air Pollution Docs](https://openweathermap.org/api/air-pollution)). **Empirical caveat:** On `2026-12-29`, 14-day, 7-day, and 1-day requests all timed out (`ReadTimeout` at 15–30s or `HTTP 504 Gateway Time-out`).
- **Historical weather: NO on the free 2.5 tier.** Historical weather requires either **One Call API 3.0** (1,000 free calls/day, **credit card required**) or paid **History Bulk** / subscription plans ([OpenWeather Pricing](https://hyperresearch.ai)).

### 1(b). Does the free AQICN API provide any history?
- **NO programmatic history endpoint** in the free WAQI JSON API (`/feed/`). It returns current observations plus a short daily forecast summary (`forecast.daily`). Deep historical archives are hosted only on a separate manual web portal (`aqicn.org/historical/`), outside the real-time JSON API ([WAQI API Docs](https://aqicn.org/api/)).
- Default token limits follow fair-use non-commercial terms (~1,000 req/min with burst throttling; cached/archived redistribution restricted).

### 1(c). Open-Meteo history depth, UV availability, and recent-hour delay
- **Weather Archive (`models=era5`):** Documented back to **1940**; **live verified lag on `2026-12-29`:** last non-null hour was **`2026-12-23T23:00Z` (5–6 day lag)**. Calling Archive without `models=era5` silently falls back to `best_match` / seamless recent forecast data for the last ~6 days.
- **Historical Forecast (`historical-forecast-api.open-meteo.com/v1/forecast`):** Live verified `24/24` non-null for Karachi on `2021-01-01`, `2022-01-01`, `2022-04-01`, and `2023-01-01`. Over the 14-day window (`2026-12-10..2026-12-23`), it matched `Forecast(past_days=21)` with **`0.0` bias, `0.0` MAE, `1.0` correlation** across every weather metric.
- **Air Quality (`domains=cams_global`, incl. `us_aqi`, `pm2_5`, `uv_index`):** Live probed for Karachi:
  - `2022-08-03`: `0/24` non-null
  - **`2022-08-04`: `24/24` non-null** (exact usable start date for backfill!)
  - Live endpoint (`past_days=2, forecast_days=5`): `168/168` non-null (`2026-12-27T00:00Z .. 2027-01-02T23:00Z`), zero missing recent hours.
- **Important Skew Check (`Archive explicit ERA5` vs `Forecast(past_days=21)`, `n=336h`):**
  - `temperature_c`: bias `-0.485 °C`, MAE `1.106 °C`, corr `0.9586`
  - `relative_humidity_pct`: bias **`+7.140 %`**, MAE **`8.705 %`**, corr `0.9130`
  - `wind_speed_kmh`: bias **`+3.122 km/h`**, MAE **`3.654 km/h`**, corr `0.6927`
  - `wind_direction_deg`: circular bias `+6.009°`, MAE **`29.110°`**
  - `cloud_cover_pct`: bias `-1.682 %`, MAE `9.997 %`, corr `0.8413`
  - `pressure_hpa`: bias `-0.275 hPa`, MAE `0.291 hPa`, corr `0.9931`
  - `precipitation_mm`: bias `-0.001 mm`, MAE `0.002 mm`, corr `0.6402`
  - **Design takeaway:** Use **Open-Meteo Historical Forecast** (NOT `models=era5`) for weather backfill so training matches live Open-Meteo Forecast serving!

### 1(d). AQICN Station `@11790` Verification
- **Pinned endpoint:** `https://api.waqi.info/feed/@11790/` (never query by city name or `feed/geo:`!).
  - **Why `feed/geo:` gave varying readings (`117`, `160`):** `scripts/check_connectivity.py` originally queried `feed/geo:24.8607;67.0011/`, which **silently skipped dead Karachi `@11790` and resolved `590.1 km` away to `idx=13747` (`SAC ISRO Bopal, Ahmedabad, India`, live `aqi=160`, `age=4.0h`)**!
  - **Why city-name lookup is unsafe:** `/search/?keyword=karachi` returned two stations in Afyon, **Turkey** (`uid=4066`, `uid=14794`) alongside Karachi `uid=11790`.
- **Station name:** `Karachi US Consulate, Pakistan`
- **Coordinates & distance:** `(24.8415, 67.0091)` — **`2.282 km`** from target `(24.8607, 67.0011)` (haversine).
- **Attributions:** `Pakistan Air Quality Monitor - US EPA`, `World Air Quality Index Project`.
- **Reported `iaqi` keys:** `('dew', 'h', 'p', 'pm25', 't', 'w')` — **only `pm25` pollutant** (no `pm10`, `o3`, `no2`, `so2`, `co`).
- **Freshness (CRITICAL):** Last valid observation is **`2025-03-04T16:00:00+05:00` = `2025-03-04T11:00:00Z`** (**`15,958.5 h` ≈ 664.9 days stale** on `2026-12-29`). `scripts/check_connectivity.py` now pins `@11790` and **fails if reading age > 6 hours**.
- **Search for fresh AQICN stations (`/map/bounds/`):**
  - `24.6,66.6,25.2,67.5`: **0 stations**
  - `24.3,66.3,25.5,67.8`: **0 stations**
  - `23.0,64.0,27.0,70.0` (southern Sindh): **0 stations**
  - Pakistan-wide box `24.0,66.0,34.0,75.0`: 6 stations returned, **ALL in India** (`Jodhpur 623.6 km`, `Pali 645.1 km`, `Udaipur 670.4 km`, `Ajmer 786.8 km`, `Bathinda 981.6 km`, `Amritsar 1076.4 km`). **No new station pinned.**
- **Parser bug caught & fixed:** WAQI puts the *local* `+05:00` timestamp inside `time.v` (`1741104000`, which decodes as `16:00Z` instead of `11:00Z`). `src/data/aqicn.py` and `scripts/check_connectivity.py` strictly parse `time.iso` first.

### OpenAQ v3 Evaluation (Report Only — No Keys/Deps Added)
- **API & Cost:** OpenAQ v3 ([docs.openaq.org](https://docs.openaq.org/)) requires a **free API key** (`X-API-Key` header, registered at `explore.openaq.org/register`). Free rate limits: **60 req/min**, **2,000 req/hr**.
- **History depth:** Recent/aggregated hourly/daily data via REST API v3; multi-year archives via **Open Data on AWS S3** (avoids heavy API pagination).
- **Karachi coverage (to verify with key later):** Web records show low-cost AirGradient / PAQI / Hawanama nodes expanding across Pakistan in 2024–2026 (including `Tariq Road C KHI`, `Soomra Society, Scheme 33`). **Exact coordinates, active status, and pollutant lists must be verified via `/v3/locations` once a key is added** — note low-cost PM2.5 sensors are **not** reference-grade monitors without QA/calibration filtering.

---

## AQI Reconciliation: EPA 2024 NowCast vs Open-Meteo `us_aqi`

Open-Meteo's `us_aqi` equals `max(us_aqi_pm2_5, us_aqi_pm10, us_aqi_ozone, us_aqi_nitrogen_dioxide, us_aqi_sulphur_dioxide, us_aqi_carbon_monoxide)` **exactly (`MAE = 0.0000`, `max_abs = 0.0000`)**. Over our 14-day Karachi window (`2026-12-10..2026-12-23`), `us_aqi_pm2_5` was dominant in **336/336 hours**.

**Why our initial 12h NowCast only achieved `corr = 0.6556` (`MAE = 18.68`):**

| PM2.5 Window & Breakpoints | `n` | Bias | MAE | Max Abs Diff | Corr vs OM `us_aqi_pm2_5` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1h raw, EPA 2024 | 336 | +0.74 | 20.51 | — | 0.6011 |
| 12h NowCast, EPA 2024 | 336 | +0.77 | 18.68 | — | 0.6556 |
| 12h NowCast, EPA 2012 (legacy) | 336 | -0.72 | 18.96 | — | 0.6459 |
| 24h rolling mean, EPA 2012 (legacy) | 336 | -1.20 | 2.58 | — | 0.9875 |
| **`24h trailing (t-23..t)`, EPA 2024** | **313** | **+0.72** | **1.41** | **6.0** | **0.99800** |
| **`24h shifted (t-24..t-1)`, EPA 2024** | **312** | **+0.59** | **0.59** | **1.0** | **0.99983** |

- **Sub-index breakdown at `2025-03-04T11:00:00Z`:**
  - Raw CAMS: `PM2.5=19.6`, `PM10=59.5`, `O3=150.0`, `NO2=3.1`, `SO2=13.7`, `CO=403.0 µg/m³`.
  - Open-Meteo sub-indices: `us_aqi_pm2_5=113`, `us_aqi_pm10=84`, `us_aqi_ozone=50`, `us_aqi_no2=2`, `us_aqi_so2=7`, `us_aqi_co=5` → `us_aqi=113`.
  - Our `nowcast_12h` (EPA 2024): `pm2_5=78`, `pm10=63` (dropped sharply because current 1h PM2.5 had fallen to `19.6`).
  - Our `trailing_24h` (EPA 2024): 24h mean `PM2.5 = 39.84 µg/m³` → **`112`** (matches Open-Meteo `113` within 1 point!).
- **Single canonical target choice:** **`trailing_24h` (`t-23..t`, May 2024 EPA breakpoints)** in `src/data/aqi.py` — strictly causal, includes hour `t` without an extra 1h lag, transparent/versioned, and agrees with Open-Meteo `us_aqi` at **`corr = 0.9980, MAE = 1.41`**. *(We keep `shifted_24h` and `nowcast_12h` as optional modes for QA.)*

---

## OpenWeather History Retry & Wind Speed Bias Check

- **Single retry of `/data/2.5/air_pollution/history` (1-day `2026-12-20`, `timeout=25s`, `max_retries=0`):** Failed again with `ReadTimeout` at 25.0s on `2026-12-29` — endpoint remains degraded/unusable today.
- **Wind speed `+8.66 km/h` gap check:** Confirmed OpenWeather returns separate `wind.speed` and `wind.gust` fields in `m/s` (e.g., `2026-12-29 12:00Z`: `speed=8.03 m/s` = `28.91 km/h`, `gust=8.69 m/s`), and Open-Meteo `hourly_units` confirmed `wind_speed_10m` is `km/h` (`13.20 km/h` at `12:00Z`, ratio `2.19×`). Thus the gap is **NOT** a unit bug or gust substitution — it is a genuine upstream NWP/surface-parameterization disagreement between OpenWeather and Open-Meteo.

---

## Fusion Strategy Trade-Offs & Recommended Design

Options evaluated: **(a)** One canonical source, others for QA; **(b)** Bias-corrected average; **(c)** Priority with fallback; **(d)** Both as separate features.

| Metric Group | Recommended Option | Canonical / Truth Source (Targets & Realized-Error Eval) | Why (Trade-Off vs Alternatives) |
| :--- | :--- | :--- | :--- |
| **Weather** (`temp`, `humidity`, `precip`, `pressure`, `cloud_cover`, `wind_speed`, `wind_dir`) | **(a) One canonical source** | **Open-Meteo** (`Historical Forecast` for backfill, `Forecast` for live/realized-error) | OpenWeather has **no free weather history** and shows `8.66 km/h` wind bias / `0.32` RH corr vs Open-Meteo. Averaging (b) or dual features (d) would cause training-serving skew or require paid history. OpenWeather weather is stored strictly as `ow_*` **QA + live fallback visibility** (logged locally via `scripts/log_live_snapshot.py`). |
| **UV Index** (`uv_index`) | **(a) One canonical source** | **Open-Meteo Air Quality (`cams_global`)** | OpenWeather 2.5 lacks UV index; Open-Meteo AQ supplies identical `uv_index` in history (since `2022-08-04`) and live runs. |
| **Pollutants** (`pm2_5`, `pm10`, `o3`, `no2`, `so2`, `co`) | **(a) One canonical source** *(optional fallback flag off by default)* | **Open-Meteo Air Quality (`cams_global`)** | OpenWeather `/air_pollution/history` timed out (HTTP 504) on `2026-12-29` and exhibits large systematic biases vs CAMS (`PM2.5 +25.5`, `PM10 +97.6`, `O3 +45.6 µg/m³`). Priority fallback (c) is implemented behind `pollutant_fallback_to_openweather=False` so it is never silently mixed into training/serving. `ow_*` raw columns remain saved for QA. |
| **AQI Target** (`aqi`) | **(a) One canonical derivation** | **`aqi_epa2024_from_openmeteo`** (May 2024 EPA breakpoints + strictly causal 12h NowCast from Open-Meteo CAMS pollutants) | AQICN `@11790` has no API history AND has been offline since `2025-03-04` (cannot be target). OpenWeather `main.aqi` is a coarse 1–5 categorical index (values `3–5` overlapped `84–166` EPA AQI in our 96h test!). Computing EPA 2024 US AQI ourselves from CAMS pollutants guarantees identical, auditable, version-controlled target math in backfill and live runs, matching `om_us_aqi` with `bias=+0.93`, `MAE=18.53`, `corr=0.6578` (`om_us_aqi` is kept alongside for QA). |

> **Key Phase 1 Limitations & Ground-Truth Calibration Plan**
> 1. **Model-derived targets (not station observations):** Both weather (`Open-Meteo Historical Forecast` / `Forecast`) and air quality (`Open-Meteo CAMS ~45 km`) are numerical weather/atmospheric model outputs, not direct physical sensor readings. Forecasts therefore learn and are evaluated against model truth unless calibrated.
> 2. **Large OpenWeather vs CAMS pollutant disagreement:** Over our 96h overlap, OpenWeather exceeded CAMS by **`PM2.5 +25.5 µg/m³`**, **`PM10 +97.6 µg/m³`**, and **`O3 +45.6 µg/m³`** (with low correlations `0.23–0.44`). Neither model should be treated as ground truth without independent sensor verification.
> 3. **CAMS regional smoothing:** On `2025-03-04T11:00Z`, CAMS `us_aqi` (`113`) and EPA-2024 `trailing_24h` (`112`) were **`48–49` points below** the `@11790` US Consulate monitor (`161`).
> 4. **Calibration plan once ground truth exists:** Register a free OpenAQ v3 key (or other verified live Karachi reference station), accumulate ≥ 30–60 days of UTC-aligned overlap hours, fit a **time-split, leakage-free post-processing calibrator** (e.g., seasonal affine/quantile mapping + residual tree) from CAMS/weather features to ground PM2.5/AQI, evaluate out-of-sample RMSE/bias/MAE on held-out dates, and store `aqi_raw_cams` alongside `aqi_calibrated` so raw provenance is never overwritten.
