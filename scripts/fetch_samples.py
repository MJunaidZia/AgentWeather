"""Fetch small raw JSON samples for the active city into data/samples/<slug>/ (gitignored).

Reads coordinates and pinned AQICN station IDs from `config/` (never `.env`).
Never prints secret values.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_city_config
from src.data.aqicn import AqicnClient, aggregate_aqicn_ground_truth, extract_station_metadata, parse_station_reading
from src.data.openmeteo import OpenMeteoClient
from src.data.openweather import OpenWeatherClient


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = load_city_config()
    samples_dir = ROOT / "data" / "samples" / cfg.slug
    ow_key = os.environ["OPENWEATHER_API_KEY"]
    aqicn_token = os.environ["AQICN_API_KEY"]

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end_overlap = (now_utc - timedelta(days=1)).date()
    start_overlap = end_overlap - timedelta(days=29)

    ow = OpenWeatherClient(ow_key, timeout=25.0)
    om = OpenMeteoClient(timeout=25.0)

    print(f"Fetching samples for {cfg.name} ({cfg.lat}, {cfg.lon}) | {start_overlap} .. {end_overlap}")

    _write_json(samples_dir / "openweather_current_weather.json", ow.fetch_current_weather(cfg.lat, cfg.lon))
    _write_json(samples_dir / "openweather_forecast_weather.json", ow.fetch_forecast_weather(cfg.lat, cfg.lon))
    _write_json(samples_dir / "openweather_current_air_pollution.json", ow.fetch_current_air_pollution(cfg.lat, cfg.lon))
    _write_json(samples_dir / "openweather_forecast_air_pollution.json", ow.fetch_forecast_air_pollution(cfg.lat, cfg.lon))

    readings: list[dict] = []
    for sid in cfg.aqicn.all_station_ids:
        feed = AqicnClient(aqicn_token, station_id=sid).fetch_station_feed()
        _write_json(samples_dir / f"aqicn_{sid}.json", feed)
        meta = extract_station_metadata(feed, target_lat=cfg.lat, target_lon=cfg.lon)
        parsed = parse_station_reading(feed)
        readings.append(parsed)
        print(f"  AQICN @{meta.idx}: {meta.name!r}, dist={meta.distance_km} km, aqi={parsed['aqicn_aqi']}, iso={meta.local_time_iso}")

    gt = aggregate_aqicn_ground_truth(
        readings,
        now_utc=datetime.now(timezone.utc),
        max_age_hours=cfg.aqicn.max_age_hours,
        min_required_pollutants=cfg.aqicn.min_required_pollutants,
        outlier_mad_multiplier=cfg.aqicn.outlier_mad_multiplier,
        outlier_min_abs_diff=cfg.aqicn.outlier_min_abs_diff,
    )
    print(f"  Ground-truth median AQI={gt.median_aqi} (used={gt.station_count_used}/{gt.station_count_total}, outliers={gt.outlier_station_ids})")

    _write_json(
        samples_dir / "openmeteo_historical_forecast_30d.json",
        om.fetch_historical_forecast_weather(cfg.lat, cfg.lon, start_date=start_overlap.isoformat(), end_date=end_overlap.isoformat()),
    )
    _write_json(
        samples_dir / "openmeteo_air_quality_30d.json",
        om.fetch_air_quality(cfg.lat, cfg.lon, start_date=start_overlap.isoformat(), end_date=end_overlap.isoformat()),
    )
    _write_json(samples_dir / "openmeteo_forecast_live.json", om.fetch_forecast_weather(cfg.lat, cfg.lon, past_days=2, forecast_days=2))
    _write_json(samples_dir / "openmeteo_air_quality_live.json", om.fetch_air_quality(cfg.lat, cfg.lon, past_days=2, forecast_days=2))
    print(f"Saved samples to {samples_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
