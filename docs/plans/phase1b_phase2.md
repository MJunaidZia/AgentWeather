# Batch Plan: Step 0 + Step 1 (`phase-1b`) + Step 2 (`phase-2`)

1. **Step 0:** Write `docs/PROJECT_CONTEXT.md`, `docs/PROGRESS.md`, and this plan; list `src/data` and `tests` trees; verify `PyYAML==6.0.5` import.
2. **Step 1 (Delhi refactor, `phase-1b`):**
   - Config: `config/cities/{delhi,karachi}.yaml`, `config/settings.yaml` (`active_city: delhi`), strict loader `src/config.py` (rejects missing/unknown keys).
   - Fetch 30d Delhi Open-Meteo (Historical Forecast + CAMS) + live AQICN (`@10111`, `@2554`, `@10705`, `@10124`) + OpenWeather once; derive Delhi quality bounds and create scrubbed Delhi fixtures in `tests/fixtures/`.
   - Code: remove hardcoded Karachi defaults from `src/data/` and `scripts/` (and `CITY_*` from env usage); add per-station AQICN freshness, median + MAD outlier ground-truth helper, `aqi.py` 48h QA cross-check (> 5 warn), local-time helper, and multi-station `log_live_snapshot.py`.
   - Note: AQI target switches to Open-Meteo `us_aqi` (per `PROJECT_CONTEXT.md`) with `aqi_epa2024_from_openmeteo` kept as QA cross-check.
   - Tests: parametrize key TZ/config/AQICN/quality checks over Delhi (`+05:30`) and Karachi (`+05:00`).
   - Docs: update `README.md`, `docs/data_sources.md`, `docs/data_contract.md`, `docs/ISSUES_AND_FIXES.md`, `docs/LEARNING_LOG.md`.
   - Verify: run `scripts/check_connectivity.py` and `pytest` once.
3. **Step 2 (Phase 2, `phase-2`):**
   - Create `src/utils/hopsworks_conn.py` (gitignored local cert dir, cross-OS, context-manager close) + mock tests.
   - Verify current Hopsworks Serverless free-tier limits; write `docs/feature_store_design.md`.
   - **STOP POINT 1:** show design (`<= 25` lines) and wait for `"go"` before creating any Hopsworks object.
   - After `"go"`: create feature groups, build `src/features/` + `docs/feature_catalog.md`, build `src/pipelines/feature_pipeline.py`, write tests, run `--mode live` once, verify row counts & 3-row sample.
