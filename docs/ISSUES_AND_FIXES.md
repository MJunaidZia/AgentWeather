# Issues and Fixes Log

Running log of architectural decisions, API constraints, bugs encountered, and fixes applied during AgentWeather development.

---

## [Phase 0] OpenWeather UV Index & Precipitation-Probability Source Split

- **Issue / Constraint:**
  1. OpenWeather's **One Call 3.0** API provides UV index (`uvi`), current weather, and hourly forecasts on a 1,000 calls/day free allowance, **but requires attaching a credit card / billing details**.
  2. OpenWeather's **2.5** APIs (`weather` and `air_pollution`) require **no credit card**, **but lack UV index (`uvi`)** in the free current-weather payload.
  3. Forecasted `precipitation_probability` (`pop`) from forecast endpoints is **not available in historical archives** for backfill training data. Using live `pop` as an input feature during serving while lacking it in historical training would introduce **training-serving skew**.
- **Decision / Fix:**
  - Use **OpenWeather 2.5** (`/data/2.5/weather` + `/data/2.5/air_pollution`) for core live weather and air-pollution pollutants (no card required).
  - Use **AQICN** (`/feed/geo:{lat};{lon}/`) as the primary AQI source.
  - Use **Open-Meteo** for **UV index (`uv_index`)** in **both** historical backfill and live hourly ingestion so training and serving read from the exact same physical/model source (eliminating training-serving skew on UV).
  - **Do not use any API's `precipitation_probability` as an input feature.** Instead, derive the binary rain-occurrence target from observed precipitation (`precipitation_mm > 0.1`) across every forecast horizon `t+1 .. t+24`, and evaluate predicted rain probability with Brier score and log-loss.
- **Impact:** Zero credit-card dependency, consistent UV feature semantics between backfill and live serving, and leakage-free/skew-free rain probability target definition.

---

## [Phase 1] `nbconvert>=7.18` Blocked by Windows Application Control (`turbohtml`)

- **Issue:** Installing `nbconvert==7.18.0` pulled in `turbohtml==1.18.2`, whose compiled DLL `_html` was blocked on import by Windows Application Control (`ImportError: DLL load failed while importing _html`).
- **Fix:** Uninstalled both `nbconvert` and `turbohtml` without changing any system security policy. Replaced `nbconvert` in `requirements-dev.txt` with exact pinned `nbclient==0.11.0`, `nbformat==5.11.1`, `ipykernel==6.31.0`, and `matplotlib==3.11.2` (explicitly avoiding `jupyter`/`notebook`/`jupyterlab` meta-packages). Verified `pip check` passes and `nbclient` executes kernels and saves PNG plot outputs cleanly.

## [Phase 1] AQICN Station `@11790` Stale + `time.v` Encodes Local Time as UTC

- **Issue 1 (Staleness & No Alternative Station):** Live verification of pinned station `@11790` (`Karachi US Consulate, Pakistan`, `2.282 km` away) showed its last valid observation was **`2025-03-04T16:00:00+05:00` (`2025-03-04T11:00:00Z`) — ~664.7 days stale**, reporting only `pm25` among pollutants. Searching AQICN for `karachi` returned no other Karachi stations (only two Turkey stations named `afion karachisar`).
- **Issue 2 (5-Hour Timezone Bug):** AQICN/WAQI stores **local wall-clock time** (`16:00`) inside the `time.v` Unix epoch (`1741104000`), which naively decodes to `16:00:00+00:00` instead of `11:00:00+00:00`.
- **Fix:** Updated `src/data/aqicn.py` to strictly prefer `time.iso` (explicit UTC offset) over `time.v` and added a regression test in `tests/test_clients.py`. Excluded AQICN from model targets/features; kept pinned by ID (`@11790`) strictly for QA/snapshot monitoring via `scripts/log_live_snapshot.py`.

## [Phase 1] OpenWeather `/data/2.5/air_pollution/history` HTTP 504 / ReadTimeout

- **Issue:** On `2026-12-29`, OpenWeather's historical air-pollution endpoint returned `ReadTimeout` (15–30s) and `HTTP 504 Gateway Time-out` on 14-day, 7-day, and 1-day requests, while current/forecast endpoints worked normally.
- **Fix:** Made Open-Meteo Air Quality (`cams_global`, verified non-null back to `2022-08-04`) the canonical pollutant & AQI source for both backfill and live runs. Kept OpenWeather AQ forecast (`96h`) for overlap comparison and live QA; fallback remains disabled by default (`pollutant_fallback_to_openweather=False`).

## [Phase 1] Open-Meteo Archive (`ERA5`) Lag & Skew vs Live Forecast

- **Issue:** Calling Open-Meteo's Archive API with explicit `models=era5` lags **5–6 days** behind real-time and shows substantial skew vs `Forecast(past_days)` over the same 14-day window (`relative_humidity_pct` bias `+7.14%`, `wind_speed_kmh` bias `+3.12 km/h`, `wind_direction_deg` MAE `29.11°`). Calling Archive *without* `models=era5` silently returns seamless recent forecast data for recent dates.
- **Fix:** Selected **Open-Meteo Historical Forecast API** (`historical-forecast-api.open-meteo.com/v1/forecast`, verified back to `2021-01-01`) as the weather backfill source (`0.0` bias, `0.0` MAE, `1.0` corr vs live `Forecast(past_days)` over 336 overlapping hours).

## [Phase 1] `pandas 2.3` Mixed-Timezone `pd.to_datetime` Bug

- **Issue:** `test_align_hourly_utc_converts_tz_and_deduplicates` caught an `AttributeError` when a single Series contained mixed offsets (`+05:00` and `+00:00`) because `pd.to_datetime(series)` without `utc=True` returned `object` dtype.
- **Fix:** Updated `normalize_timestamp_to_utc()` in `src/data/fusion.py` to call `pd.to_datetime(series, errors="raise", utc=True)`, clearing both the bug and the pandas `FutureWarning`.

## [Phase 1 Follow-Up] `feed/geo:` Silently Jumped 590 km to Ahmedabad, India

- **Issue:** Earlier `scripts/check_connectivity.py` calls reported varying live AQI (`117`, `160`) while pinned `@11790` stayed dead at `161` (`2025-03-04`). Root cause: `check_connectivity.py` called `feed/geo:24.8607;67.0011/`, which silently skipped dead Karachi `@11790` and resolved **`590.1 km` away to `idx=13747` (`SAC ISRO Bopal, Ahmedabad, India`, live `aqi=160`)**. `/map/bounds/` confirmed **0 active WAQI stations** across Karachi and southern Sindh (`23.0..27.0 N, 64.0..70.0 E`).
- **Fix:** Updated `scripts/check_connectivity.py` to pin `feed/@11790/`, parse `time.iso` first, print `idx`, station name, `time.iso`, and age in hours, and **FAIL when reading age > 6 hours**.

## [Phase 1 Follow-Up] AQI Reconciliation: `nowcast_12h` vs Open-Meteo `24h` Mean

- **Issue:** Initial EPA-2024 `12h NowCast` agreed with Open-Meteo `us_aqi` at only `corr=0.6556`, `MAE=18.68`.
- **Root Cause & Fix:** Testing averaging windows and breakpoint versions against Open-Meteo's per-pollutant `us_aqi_*` variables showed Open-Meteo uses **EPA 2024 breakpoints** with a **24-hour rolling mean** (`t-24..t-1` → `corr=0.99983`, `MAE=0.587`, `max_abs=1.0`; `t-23..t` → `corr=0.99800`, `MAE=1.412`). Switched `compute_hourly_us_aqi_series()` default to canonical **`trailing_24h` (`t-23..t`)**, keeping `shifted_24h` and `nowcast_12h` as optional QA modes.

## [Phase 1 Follow-Up] OpenWeather Retry, Wind Bias, & Model-Derived Target Limitations

- **OpenWeather `air_pollution/history` retry:** Single 1-day retry (`2026-12-20`, `timeout=25s`, `max_retries=0`) returned `ReadTimeout` again on `2026-12-29`.
- **OpenWeather vs Open-Meteo wind (`+8.66 km/h`):** Confirmed OpenWeather separates `wind.speed` and `wind.gust` in `m/s` and Open-Meteo returns `wind_speed_10m` in `km/h` (no unit or gust bug; upstream model difference, e.g., `28.91` vs `13.20 km/h` at `2026-12-29T12:00Z`).
- **Known Limitations:** Targets are **model-derived** (Open-Meteo Historical Forecast + CAMS ~45 km), not direct physical ground-station observations. OpenWeather AQ differs strongly from CAMS (`PM2.5 +25.5 µg/m³`, `PM10 +97.6 µg/m³`, `O3 +45.6 µg/m³`). Once an independent live ground truth is verified (e.g., OpenAQ v3 Karachi station with free `X-API-Key`), calibrate CAMS-derived AQI on a held-out time split while retaining raw CAMS columns.

---

## [Phase 1b] Switched Active City from Karachi to Delhi

- **Reason for Switching:** A live 14-city South Asian survey (`2026-12-29..2026-12-30`) proved **all 4 Pakistan US Embassy/Consulate AQICN stations are dead/stale** (`Karachi @11790` Mar 2025, `Lahore @11765` Feb 2025, `Peshawar @11791` Mar 2025, `Islamabad @11739` Feb 2026), all reporting only `pm25`. By contrast, **Delhi** has **38 active stations within 25 km** reporting all **6 pollutants** (`pm25,pm10,o3,no2,so2,co`) with sub-hour freshness (`@10111` primary, backups `@2554`, `@10705`, `@10124`).
- **Fix:** Introduced strict multi-city YAML configuration (`config/settings.yaml`, `config/cities/delhi.yaml`, `config/cities/karachi.yaml`) and typed loader `src/config.py` (fails loudly on missing/unknown keys). Removed hardcoded Karachi defaults from `src/data/` and `scripts/` and removed `CITY_*` from `.env.example`. Kept `karachi.yaml` and Karachi fixtures as a tested second city. Added per-station AQICN freshness + median ground-truth aggregation with MAD outlier filtering (`max_age_hours=6`).
- **AQI Target Alignment:** Per `PROJECT_CONTEXT.md`, canonical AQI target is now **Open-Meteo CAMS `us_aqi` (24h-average AQI)** in both history and live, with our `aqi.py` (trailing 24h, May 2024 EPA breakpoints) retained as a QA cross-check (warn if 48h mean abs diff > 5.0).

---

## [Phase 2] Hopsworks 5.2.5 `DELTA` Default Missing `deltalake` Library

- **Issue:** `fs.get_or_create_feature_group(...)` defaulted to `time_travel_format="DELTA"`, failing with `Cannot use time_travel_format='DELTA': delta library is not installed.`
- **Fix:** Explicitly passed `time_travel_format="ICEBERG"` in `ensure_feature_groups()` (`pyiceberg==0.12.0` is already installed with `hopsworks[python]>=5.2,<5.3`, so zero new compiled packages were needed). Verified full write/materialize/read UTC round-trip: Hopsworks returns `datetime64[us, Etc/UTC]` with zero timezone shift, normalized via `normalize_hopsworks_utc_timestamps()` in `src/utils/hopsworks_conn.py`.
