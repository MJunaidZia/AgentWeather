# AgentWeather Progress Checklist

- [x] Phase 0: Project setup, structure, connectivity checks (tag `phase-0`)
- [x] Phase 1: Initial data source audit, fusion, causal imputation, quality checks (Karachi)
- [x] **Step 0:** Create `docs/PROJECT_CONTEXT.md`, `docs/PROGRESS.md`, `docs/plans/phase1b_phase2.md`
- [x] **Step 1.1:** Pin `PyYAML==6.0.5` in `requirements.txt` & test-import `yaml` alone
- [x] **Step 1.2:** Create `config/cities/delhi.yaml`, `config/cities/karachi.yaml`, `config/settings.yaml`, and strict typed loader `src/config.py`
- [x] **Step 1.3:** Fetch 30d Delhi Open-Meteo data & live AQICN (`@10111`, `@2554`, `@10705`, `@10124`) to derive Delhi quality bounds and scrubbed fixtures
- [x] **Step 1.4:** Refactor `src/data/` (`aqicn.py`, `solar.py`, `imputation.py`, `quality.py`, `fusion.py`, `aqi.py`) to remove hardcoded Karachi defaults & add per-station AQICN freshness + median ground-truth + outlier rule + 48h AQI QA cross-check
- [x] **Step 1.5:** Refactor `scripts/` (`check_connectivity.py`, `fetch_samples.py`, `log_live_snapshot.py`) and `.env.example` to use `src/config.py` (no `CITY_*` in `.env` usage)
- [x] **Step 1.6:** Update `tests/` (parametrized over Delhi `+05:30` and Karachi `+05:00`, scrubbed Delhi fixtures), update docs, record teaching notes + 3 concept questions in `docs/LEARNING_LOG.md`
- [x] **Step 1.7:** Run `check_connectivity.py` and `pytest` once (phase-1b ready)
- [x] **Step 2.1:** Create `src/utils/hopsworks_conn.py` (project-local gitignored cert dir, Windows/Linux/CI safe, safe close) + unit tests
- [x] **Step 2.2:** Verify Hopsworks free-tier limits & write `docs/feature_store_design.md`
- [x] **STOP POINT 1:** Present Feature Store design (<= 25 lines) and wait for `"go"`
- [x] **Step 2.3:** Create Hopsworks Feature Groups (`raw_observations`, `fused_hourly`, `features_hourly`) with `time_travel_format="ICEBERG"` + UTC round-trip test
- [x] **Step 2.4:** Implement `src/features/` + `docs/feature_catalog.md` + unit tests (correctness, local-time cyclical, no leakage)
- [x] **Step 2.5:** Implement `src/pipelines/feature_pipeline.py` (`--mode live|backfill --start --end --dry-run`) + tests (336h lookback parity, obs-hour AQICN median, partial failures)
- [x] **Step 2.6:** Run live mode once against Hopsworks, verify row counts & 3-row sample, update `LEARNING_LOG.md`, give `phase-1b` and `phase-2` commit messages/tags
