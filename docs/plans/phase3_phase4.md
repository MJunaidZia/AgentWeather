# Batch Plan: Step 0 Hardening + Phase 3 (Backfill & Targets) + Phase 4 (EDA)

1. **Step 0 (Hardening):**
   - Pin `pyiceberg==0.12.0` in `requirements.txt`; add `live_write_hours: 6` to `config/settings.yaml` + `src/config.py`.
   - Update `src/pipelines/feature_pipeline.py`: read `>= 336h` lookback in live mode, **write only newest `live_write_hours` (6h)** to all 3 FGs; use `wait_for_job=False` by default in live mode (add `--wait` flag); test delta write idempotency & equality vs full write.
   - Smoke-test Feature View creation + small training-set read on `features_hourly` (ICEBERG); remove/filter `_utc_probe` row in `raw_observations`.
   - Document `:00 IST -> :30 UTC` floored UTC assignment + cross-corr TODO in `docs/data_contract.md`.
   - Create `.github/workflows/hourly_ingest.yml` (UTC cron + `workflow_dispatch`, Python 3.12, pip cache, timeout, concurrency, least-privilege permissions) + `docs/ci_cd.md`.
2. **Step 1 (Phase 3 — Backfill + Targets):**
   - Confirm 12-month Delhi footprint fits Hopsworks free tier (~8,760 rows << 10–35 GB).
   - Run `--mode backfill` in monthly chunks (resumable, idempotent, rate-limit aware) for last 12 months (`2025-12-30..2026-12-29` UTC); log gaps found.
   - Targets computed **at read time** from `features_hourly` (`y(t+1)..y(t+24)` per metric; rain `> 0.1 mm`; wind sin/cos; AQI = `us_aqi`); mark newest 24h `forecast_only`. Implement `src/training/targets.py` + Feature View + time-split (`24h` purge gap).
   - Tests: off-by-one synthetic target shifting, live == backfill feature parity, delta write idempotency.
   - Print data summary (row counts, missing/imputed rates, forecast-only count).
3. **Step 2 (Phase 4 — EDA, training period only):**
   - Install `statsmodels` (test-import alone; STOP if App Control blocks), execute `notebooks/02_eda.ipynb` once via `nbclient`, save figures in `reports/eda/` and write `reports/eda_summary.md` (incl. AQI 500-cap skew/transform & small-sample CAMS vs AQICN bias).
4. **Step 3 (Self-audit & close):**
   - Skeptical audit (leakage, skew, off-by-one, idempotency, silent exceptions); fix issues; update `docs/PROGRESS.md` & `docs/LEARNING_LOG.md`; report pytest tail + `phase-4` commit/tag.
