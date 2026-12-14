# Learning Log

Running summary of ML engineering concepts, design trade-offs, and practical lessons learned across phases.

---

## Phase 0 — Project Setup, Feature Stores, and API Architecture

- **Feature Store (Hopsworks):** A centralized repository for ML features and metadata that enforces identical feature definitions across offline training and online/hourly inference, preventing training-serving skew and enabling idempotent upserts by primary key (`timestamp`).
- **Training-Serving Skew:** A mismatch between how features are sourced or computed during training versus production inference. Selecting Open-Meteo for `uv_index` in both backfill and live ingestion, and excluding historical-unavailable `precipitation_probability` inputs, prevents this failure mode upfront.
- **Secret Hygiene:** Separating `.env` (gitignored) from `.env.example` (committed placeholders) and redacting sensitive tokens from exception/log strings prevents accidental credential leaks in terminal logs or GitHub Actions output.
- **Python Version Pinning:** Pinning Python (`3.12.10` in `.python-version`) after verifying compatibility with `hopsworks[python]` keeps local development and CI/CD runners aligned.
