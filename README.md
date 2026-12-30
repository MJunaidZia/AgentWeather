# AgentWeather (Karachi)

End-to-end serverless ML and multi-agent system that forecasts a 24-hour trajectory
(AQI, temperature, precipitation, rain probability, humidity, UV index, wind speed,
and wind direction sin/cos) for **Delhi, India** (configured in `config/settings.yaml`;
Karachi kept as a tested second city config).

## Python Version

- Pinned Python version: **3.12.10** (see `.python-version`), verified compatible with `hopsworks[python]`.

## Repository Structure

- `.github/workflows/` — GitHub Actions CI/CD (hourly ingestion, daily training, drift-triggered training)
- `app/` — Streamlit dashboard (24h forecasts, weather report, EDA, SHAP/LIME, drift & agent logs)
- `docs/` — Project documentation, `ISSUES_AND_FIXES.md`, `LEARNING_LOG.md`, and final report
- `notebooks/` — Exploratory data analysis (EDA) notebooks
- `scripts/` — CLI utility scripts (connectivity checks, historical backfill runner)
- `src/data/` — Data ingestion clients, fusion, causal imputation, and quality checks
- `src/features/` — Leakage-safe feature engineering (Phase 2)
- `src/training/` — 24h target shifting, time-based splits, SARIMAX/ML/PyTorch models, Model Registry
- `src/explainability/` — SHAP and LIME forecast explanations
- `src/agents/` — LangGraph multi-agent system (Forecast, Alert, Weather Report, Drift)
- `src/logging/` — Hopsworks Feature Store loggers (Forecast Ledger, agent calls, failures, drift)
- `tests/` — Unit and integration test suite

## Quickstart (Phase 0)

1. Create and activate a Python 3.12.10 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your API keys (`.env` is gitignored):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Run unit tests and the connectivity check:
   ```powershell
   pytest
   python scripts/check_connectivity.py
   ```
