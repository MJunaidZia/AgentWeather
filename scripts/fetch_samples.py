"""Fetch small raw JSON samples from all Phase 1 APIs into data/samples/ (gitignored).

Also verifies AQICN station @11790 metadata (name, coordinates, distance, freshness,
and reported pollutant keys) without ever printing secret values.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from src.data.aqicn import PINNED_KARACHI_STATION_ID, AqicnClient, extract_station_metadata
from src.data.openmeteo import OpenMeteoClient
from src.data.openweather import OpenWeatherClient

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "data" / "samples"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    load_dotenv(ROOT / ".env")
    lat = float(os.environ.get("CITY_LAT", "24.8607"))
    lon = float(os.environ.get("CITY_LON", "67.0011"))
    ow_key = os.environ["OPENWEATHER_API_KEY"]
    aqicn_token = os.environ["AQICN_API_KEY"]

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    # Use a 14-day window ending 6 days ago so Archive (ERA5 ~5d lag), Historical Forecast,
    # Forecast (past_days), Open-Meteo AQ, and OpenWeather AQ History all overlap cleanly!
    end_overlap = (now_utc - timedelta(days=6)).date()
    start_overlap = end_overlap - timedelta(days=13)

    ow = OpenWeatherClient(ow_key, timeout=30.0)
    aq = AqicnClient(aqicn_token, station_id=PINNED_KARACHI_STATION_ID)
    om = OpenMeteoClient()

    print(f"Fetching samples at {now_utc.isoformat()} (overlap: {start_overlap} .. {end_overlap})")

    # 1. OpenWeather 2.5 samples
    ow_weather_now = ow.fetch_current_weather(lat, lon)
    ow_weather_fc = ow.fetch_forecast_weather(lat, lon)
    ow_aq_now = ow.fetch_current_air_pollution(lat, lon)
    # Chunk historical air pollution into 7-day calls (14-day single call can exceed 15s read timeout).
    ow_aq_client_hist = OpenWeatherClient(ow_key, timeout=45.0)
    hist_records: list[dict] = []
    hist_coord: dict = {}
    chunk_start = start_overlap
    while chunk_start <= end_overlap:
        chunk_end = min(end_overlap, chunk_start + timedelta(days=6))
        print(f"  OpenWeather AQ history chunk: {chunk_start} .. {chunk_end}")
        try:
            chunk = ow_aq_client_hist.fetch_historical_air_pollution(
                lat,
                lon,
                start=datetime.combine(chunk_start, datetime.min.time(), tzinfo=timezone.utc),
                end=datetime.combine(chunk_end, datetime.max.time(), tzinfo=timezone.utc),
            )
            hist_coord = chunk.get("coord", hist_coord)
            hist_records.extend(chunk.get("list", []))
        except Exception as exc:  # noqa: BLE001
            print(f"  WARN chunk {chunk_start}..{chunk_end} failed: {exc}")
        chunk_start = chunk_end + timedelta(days=1)
    ow_aq_hist = {"coord": hist_coord, "list": hist_records}
    _write_json(SAMPLES_DIR / "openweather_current_weather.json", ow_weather_now)
    _write_json(SAMPLES_DIR / "openweather_forecast_weather.json", ow_weather_fc)
    _write_json(SAMPLES_DIR / "openweather_current_air_pollution.json", ow_aq_now)
    _write_json(SAMPLES_DIR / "openweather_history_air_pollution_14d.json", ow_aq_hist)

    # 2. AQICN pinned station @11790
    aqicn_feed = aq.fetch_station_feed()
    _write_json(SAMPLES_DIR / "aqicn_11790.json", aqicn_feed)
    meta = extract_station_metadata(aqicn_feed, target_lat=lat, target_lon=lon)
    age_min = (
        round((datetime.now(timezone.utc) - meta.observed_at_utc.to_pydatetime()).total_seconds() / 60.0, 1)
        if meta.observed_at_utc is not None
        else None
    )
    print(f"AQICN @{meta.idx}: name={meta.name!r}, coords=({meta.lat}, {meta.lon}), dist={meta.distance_km} km")
    print(f"  attributions={meta.attributions}")
    print(f"  observed_at_utc={meta.observed_at_utc} (age={age_min} min), iaqi_keys={meta.reported_iaqi_keys}")

    # 3. Open-Meteo samples (Archive vs Historical Forecast vs Forecast past_days vs Air Quality)
    om_fc_past = om.fetch_forecast_weather(lat, lon, past_days=21, forecast_days=2)
    om_hist_fc = om.fetch_historical_forecast_weather(
        lat, lon, start_date=start_overlap.isoformat(), end_date=end_overlap.isoformat()
    )
    om_archive = om.fetch_archive_weather(
        lat, lon, start_date=start_overlap.isoformat(), end_date=end_overlap.isoformat()
    )
    om_aq_14d = om.fetch_air_quality(
        lat,
        lon,
        start_date=start_overlap.isoformat(),
        end_date=end_overlap.isoformat(),
    )
    om_aq_live = om.fetch_air_quality(lat, lon, past_days=2, forecast_days=2)

    _write_json(SAMPLES_DIR / "openmeteo_forecast_past21d.json", om_fc_past)
    _write_json(SAMPLES_DIR / "openmeteo_historical_forecast_14d.json", om_hist_fc)
    _write_json(SAMPLES_DIR / "openmeteo_archive_14d.json", om_archive)
    _write_json(SAMPLES_DIR / "openmeteo_air_quality_14d.json", om_aq_14d)
    _write_json(SAMPLES_DIR / "openmeteo_air_quality_live.json", om_aq_live)

    # Probe how far back Open-Meteo Air Quality (CAMS) actually returns non-null data for Karachi
    probe_dates = ["2022-07-01", "2022-08-01", "2022-08-10", "2022-09-01", "2023-01-01"]
    print("Open-Meteo CAMS global history probe (Karachi):")
    for d in probe_dates:
        resp = om.fetch_air_quality(lat, lon, start_date=d, end_date=d)
        h = resp.get("hourly", {})
        pm25 = h.get("pm2_5", [])
        aqi = h.get("us_aqi", [])
        uv = h.get("uv_index", [])
        print(
            f"  {d}: pm2_5_nonnull={sum(x is not None for x in pm25)}/{len(pm25)}, "
            f"us_aqi_nonnull={sum(x is not None for x in aqi)}/{len(aqi)}, "
            f"uv_nonnull={sum(x is not None for x in uv)}/{len(uv)}"
        )

    # Probe Open-Meteo Historical Forecast earliest non-null year for Karachi
    print("Open-Meteo Historical Forecast depth probe (Karachi):")
    for d in ["2021-01-01", "2022-01-01", "2022-04-01", "2023-01-01"]:
        try:
            resp = om.fetch_historical_forecast_weather(lat, lon, start_date=d, end_date=d)
            temps = resp.get("hourly", {}).get("temperature_2m", [])
            print(f"  {d}: temp_nonnull={sum(x is not None for x in temps)}/{len(temps)}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {d}: ERROR {exc}")

    # Check most recent non-null hour in Open-Meteo Air Quality live feed
    aq_times = om_aq_live.get("hourly", {}).get("time", [])
    aq_pm25 = om_aq_live.get("hourly", {}).get("pm2_5", [])
    aq_aqi = om_aq_live.get("hourly", {}).get("us_aqi", [])
    aq_uv = om_aq_live.get("hourly", {}).get("uv_index", [])
    print(f"Saved samples to {SAMPLES_DIR}")
    print(f"Open-Meteo AQ live times: {aq_times[0]} .. {aq_times[-1]} ({len(aq_times)}h)")
    print(
        f"  non-null pm2_5={sum(x is not None for x in aq_pm25)}, "
        f"us_aqi={sum(x is not None for x in aq_aqi)}, uv_index={sum(x is not None for x in aq_uv)}"
    )
    print(f"OpenWeather AQ history records: {len(ow_aq_hist.get('list', []))}")
    print(f"Open-Meteo Archive hours: {len(om_archive.get('hourly', {}).get('time', []))}")
    print(f"Open-Meteo Historical Forecast hours: {len(om_hist_fc.get('hourly', {}).get('time', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
