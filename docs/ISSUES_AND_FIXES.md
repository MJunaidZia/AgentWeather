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
