PROJECT: AgentWeather. 24-hour trajectory forecasts (hourly t+1..t+24) for Delhi, India
(lat 28.6139, lon 77.2090; display tz Asia/Kolkata UTC+5:30; storage always UTC).
Metrics: AQI, temperature, precipitation (mm) and rain probability (rain = precip > 0.1 mm),
humidity, UV index, wind speed, wind direction (as sin/cos).
STACK: Python 3.12 (Windows 11 locally, Linux in CI), scikit-learn, PyTorch CPU LSTM,
statsmodels SARIMAX, Hopsworks 5.2.x (host eu-west.cloud.hopsworks.ai, project
agentweatherjunaid), LangGraph, Groq LLM, GitHub Actions, Streamlit, SHAP + LIME.
DATA DECISIONS (from Phases 0-1, fixed unless you find a real problem):
- Weather features and targets: Open-Meteo Historical Forecast API for history and the
  Forecast API (past_days) for live, NOT Archive/ERA5 (systematic skew: humidity +7%,
  wind +3 km/h). OpenWeather weather = live fallback + QA only (no free history).
- AQI target: Open-Meteo CAMS us_aqi (provider definition; same column in history and
  live). Our own aqi.py (trailing 24h, May 2024 EPA breakpoints) is a QA cross-check
  (warn if mean abs diff over the last 48h > 5). Call it "24h-average AQI".
- AQICN has no history. Delhi stations are live: primary @10111, backups @2554, @10705,
  @10124. Ground-truth AQI = MEDIAN over fresh stations (age < max_age_hours) reporting
  pm25, with a documented outlier rule; store each station's raw reading separately.
  It is NEVER a feature or training target; it is for QA, alert evaluation and later
  calibration of CAMS AQI.
- Targets are model-derived, not observations (document as a limitation).
- Precipitation timestamps are interval-ending sums; follow docs/data_contract.md.
- Lessons: AQICN time.v is local time (use time.iso); never look up AQICN by city name
  or geo (the geo lookup silently jumped to another country); pin station IDs.
ENVIRONMENT RULES: pyarrow and hopsworks versions are pinned; never upgrade without
asking. Windows Application Control blocks some compiled packages: after installing ANY
package, test-import it alone; if blocked, STOP and tell me; never change system security
settings. Hopsworks connections go through ONE helper (src/utils/hopsworks_conn.py) with a
project-local gitignored certificate folder, working on Windows/Linux/CI, always closed
safely. Never print or log secrets; .env holds only secrets (city config lives in config/).
ENGINEERING RULES: no leakage (past-only lag/rolling features; time-based splits with a
24h purge gap; scalers/imputers fit on train only); live features must equal backfill
features for the same hours; modular, typed, tested, idempotent code; pytest must pass;
verify current library/API docs and free-tier limits instead of trusting memory; if
ambiguous or blocked, ask with options.
QUOTA RULES (I have limited quota): read only the files you need; keep chat output short
(test output tail, tables <= 15 lines); put teaching notes (<= 10 lines per step) and 3
concept-check questions in LEARNING_LOG.md, and say in chat only that they exist; do not
re-run live API calls, full tests or notebooks more than once per step unless something
failed; write a <= 25-line plan to docs/plans/<batch>.md and proceed immediately, stopping
ONLY at STOP POINTS or for a blocking question; update docs/PROGRESS.md after every step
so a new session can resume from the first unchecked step.
BRIEF REQUIREMENTS: hourly feature pipeline into the Hopsworks Feature Store (raw + features,
documented imputation); backfill; training of >= 3 families (SARIMAX, Ridge/RF, LSTM) with a
seasonal-naive baseline (value at T-24h), RMSE/MAE/R2 per metric and per horizon, Model
Registry with champion-only-if-better; ONE LangGraph graph with 4 agents (Forecast, Alert,
Weather Report, Drift) sharing state in the Forecast Ledger; LLM calls with retries and
template fallbacks; logs in the Feature Store (Forecast Ledger, agent call log, failure
log, drift log); GitHub Actions hourly + daily + drift-triggered training; public Streamlit
dashboard (forecasts, report, Agent Activity + alerts, EDA, SHAP/LIME, drift, failed
calls); final report. We build in batches; at the end of each batch give me the commit
message and tag; I commit myself.
