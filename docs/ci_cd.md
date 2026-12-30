# CI/CD Operations Guide (Phase 3 Hardening)

## Workflow: `.github/workflows/hourly_ingest.yml`

- **Trigger:** UTC cron `10 * * * *` (minute 10 past every hour) + manual `workflow_dispatch`.
- **Concurrency:** `group: agentweather-hourly-ingest`, `cancel-in-progress: false` (runs never overlap; a slow run finishes cleanly before the next starts).
- **Permissions:** Least-privilege `contents: read`.
- **Timeout:** 15 minutes (`wait_for_job=False` so CI uploads data and returns immediately without stalling on Spark/Iceberg materialization jobs).
- **Scope:** Live feature ingestion only (no forecasting or agents yet).

## Required GitHub Repository Secrets

Add these under **Settings → Secrets and variables → Actions → New repository secret**:

| Secret Name | What It Holds |
| :--- | :--- |
| `OPENWEATHER_API_KEY` | OpenWeather 2.5 API key (weather + air-pollution QA fallback) |
| `AQICN_API_KEY` | AQICN / WAQI API token (for pinned Delhi stations `@10111`, `@2554`, `@10705`, `@10124`) |
| `HOPSWORKS_API_KEY` | Hopsworks Serverless project API key |
| `HOPSWORKS_PROJECT` | Hopsworks project name (`agentweatherjunaid`) |
| `HOPSWORKS_HOST` | Hopsworks host (`eu-west.cloud.hopsworks.ai`) |

*(Note: `GROQ_API_KEY` is NOT needed until Phase 5 agents are wired into CI.)*

## First-Time Activation Steps

1. Make the repository public (for free GitHub Actions minutes) and add the 5 secrets above.
2. Run **Actions → Hourly Feature Ingestion → Run workflow** manually once to verify green status.
3. Let the hourly UTC cron continue running.

## Operational Guarantees

- **Skipped hours never corrupt data:** All 3 feature groups use deterministic UTC primary keys (`raw_observations`: `(city, source, snapshot_hour)`; `fused_hourly` & `features_hourly`: `(city, timestamp)`), and every live run reads `>= 336h` lookback and rewrites the newest `live_write_hours` (`6h`) idempotently to capture provider revisions.
- **AQICN ground-truth accumulation:** AQICN provides **no historical API**. `aqicn_gt_median_aqi` accumulates **only while this hourly workflow is actively running**. Any downtime leaves `NaN` for those observation hours (never fabricated).
