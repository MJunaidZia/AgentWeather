# AgentWeather Causal Imputation Policy (Phase 1)

## Core Principle: Strictly Causal (Zero Future Leakage)

Every imputation rule must run **identically** during historical backfill and during live hourly GitHub Actions ingestion. Therefore:

- **Forbidden:** Backward-fill (`bfill`), centered rolling windows, bidirectional linear/spline interpolation, or dataset-wide means/medians. All of these peek into future timestamps `t+1, t+2, ...`, creating **look-ahead leakage** that looks artificially accurate in offline evaluation and fails catastrophically in live serving.
- **Allowed:** Only observations at `<= t`, plus deterministic astronomy from `(timestamp_utc, lat, lon)`.

Implementation: [imputation.py](../src/data/imputation.py) and [solar.py](../src/data/solar.py).

---

## Gap-Length Tiers (Consecutive Missing Hours)

Applied independently to continuous state variables (`temperature_c`, `relative_humidity_pct`, `pressure_hpa`, `cloud_cover_pct`, `wind_speed_kmh`, `wind_dir_sin`, `wind_dir_cos`, daytime `uv_index`, `pm2_5_ugm3`, `pm10_ugm3`, `o3_ugm3`, `no2_ugm3`, `so2_ugm3`, `co_ugm3`, `aqi`):

| Tier | Consecutive Missing Hours | Method | `impute_method` Tag | Rationale |
| :---: | :---: | :--- | :--- | :--- |
| **0** | `0` | Observed value, unchanged | `observed` | No missingness |
| **1** | `1 – 2 h` | Causal forward-fill (`ffill`) from last valid hour | `tier1_ffill` | Smooth hourly inertia; minimal error for short API blips |
| **2** | `3 – 6 h` | Past same-hour-of-day **mean** over trailing 7 days (`t-24k`, `k=1..7`, observed values only). Fallback: `ffill` if no same-hour history exists. | `tier2_past_same_hour_mean` / `tier2_ffill_fallback` | Preserves Karachi's strong diurnal cycle (sea breeze, temp, ozone) without reading future hours |
| **3** | `7 – 24 h` | Past same-hour-of-day **median** over trailing 14 days (requires `>= 2` observed points). Otherwise stays `NaN`. | `tier3_past_same_hour_median` / `unimputed_insufficient_history` | Robust against dust spikes/outliers over multi-hour outages |
| **4** | `> 24 h` | **Max-gap exceeded — leave `NaN`** | `unimputed_max_gap` | Extended outage should never fabricate an entire day+ of synthetic weather or pollution |

> **Why read strictly from *observed* past values in Tiers 2–3?** Reading from already-imputed values would compound errors recursively across repeated outages.

---

## Metric-Specific Physical Rules

### 1. Precipitation (`precipitation_mm`)
- **NEVER linearly interpolated** and **NEVER silently filled with `0.0`**.
- Rationale: Precipitation is sparse, bursty, and binary-thresholded for the rain target (`precipitation_mm > 0.1`). Interpolating between `0.0` and `5.0` fabricates fake drizzle; filling missing hours with `0.0` hides real rain events and biases Brier score / log-loss.
- Missing precipitation remains `NaN`, tagged `precipitation_mm_was_imputed = False`, `precipitation_mm_impute_method = "unimputed_precip_policy"` (or `"unimputed_max_gap"` if `> 24 h`).

### 2. UV Index (`uv_index`)
- **At night:** When solar elevation `<= -0.833°` (refraction-adjusted horizon, computed via pure-Python NOAA fractional-year equations in `src/data/solar.py` — zero compiled dependencies), missing `uv_index` is deterministically set to **`0.0`**, regardless of gap length or start-of-series position (`uv_index_impute_method = "night_zero"`).
- **During daytime:** Uses causal Tiers 1–4.

### 3. Wind Direction (`wind_direction_deg`)
- **NEVER imputed in degrees** (averaging `350°` and `10°` yields `180°` — the exact opposite compass direction!).
- Impute **`wind_dir_sin`** and **`wind_dir_cos`** separately using causal Tiers 1–4.
- Re-normalize `(sin, cos)` onto the unit circle (`hypot(sin, cos) == 1`) after imputation when magnitude `> 1e-6`.
- Reconstruct `wind_direction_deg = atan2(sin, cos) % 360`.

### 4. Start-of-Series Gaps
- When missing hours occur before the first valid observation, **do NOT backfill**.
- Leave `NaN` with `<metric>_was_imputed = False` and `<metric>_impute_method = "unimputed_start_gap"`.
- Exception: nighttime `uv_index` (`night_zero`), which needs no historical observations.

---

## Metadata & Audit Columns

Every imputed column emits three accompanying audit columns:
- `<metric>_was_imputed` (`bool`): `True` only when a missing value was replaced.
- `<metric>_impute_method` (`str`): Exact tier or unimputed reason tag.
- `<metric>_gap_hours` (`int`): Consecutive missing hour index within the current gap (`0` when observed).

Row-level source provenance is stored in `source_used` and per-metric `<metric>_source_used` columns emitted by `src/data/fusion.py`.

---

## Handling API Downtime During Live Hourly Runs

1. **Bounded retries:** Each API client uses `timeout` + exponential backoff (`max_retries=3`, retrying `429` and `5xx` only, never `4xx` auth/bad-request errors).
2. **Idempotent UTC-keyed writes:** Missing hours are represented explicitly on the regular UTC hourly spine; partial runs leave rows for failed sources as `NaN` without crashing the whole pipeline (and log failures cleanly without secrets).
3. **Recovery / backfill of short outages:** On the next successful hourly run, Open-Meteo Forecast (`past_days=2`) and Open-Meteo Air Quality (`past_days=2`) automatically supply the missed hours so short outages are replaced with real model values (and `was_imputed` resets to `False`).
4. **Prolonged outage (`> 24 h`):** Rows stay `NaN` with `unimputed_max_gap`, alerting downstream quality checks and Phase 2 training window filters (training drops sequences containing unimputed targets or excessive missingness).
