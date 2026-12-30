"""Local-only live snapshot logger for QA accumulation over time.

Appends one UTC-timestamped JSONL record containing:
  - AQICN pinned station @11790 current reading (never queried by city name)
  - OpenWeather 2.5 current weather reading
  - OpenWeather 2.5 current air-pollution reading (for pollutant QA)

Writes to `data/snapshots/live_snapshots.jsonl` (gitignored). Never logs secrets.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.data.aqicn import PINNED_KARACHI_STATION_ID, AqicnClient, extract_station_metadata, parse_station_reading
from src.data.openweather import OpenWeatherClient, parse_air_pollution, parse_current_weather

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_PATH = ROOT / "data" / "snapshots" / "live_snapshots.jsonl"


def _json_safe(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def collect_snapshot(
    *,
    lat: float,
    lon: float,
    ow_client: OpenWeatherClient,
    aqicn_client: AqicnClient,
    collected_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Collect a single combined live snapshot from AQICN @11790 and OpenWeather 2.5."""
    ts = (collected_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

    aqicn_raw = aqicn_client.fetch_station_feed()
    aqicn_meta = extract_station_metadata(aqicn_raw, target_lat=lat, target_lon=lon)
    aqicn_parsed = {k: _json_safe(v) for k, v in parse_station_reading(aqicn_raw).items()}

    ow_weather_raw = ow_client.fetch_current_weather(lat, lon)
    ow_weather_parsed = {k: _json_safe(v) for k, v in parse_current_weather(ow_weather_raw).items()}

    ow_aq_raw = ow_client.fetch_current_air_pollution(lat, lon)
    ow_aq_df = parse_air_pollution(ow_aq_raw)
    ow_aq_parsed = {k: _json_safe(v) for k, v in ow_aq_df.iloc[0].to_dict().items()} if not ow_aq_df.empty else {}

    return {
        "collected_at_utc": ts.isoformat(),
        "lat": lat,
        "lon": lon,
        "aqicn_station_idx": aqicn_meta.idx,
        "aqicn_station_name": aqicn_meta.name,
        "aqicn": aqicn_parsed,
        "openweather_weather": ow_weather_parsed,
        "openweather_air_pollution": ow_aq_parsed,
    }


def append_snapshot(record: dict[str, Any], path: Path = DEFAULT_SNAPSHOT_PATH) -> Path:
    """Append a snapshot JSON object as a single JSONL line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def main() -> int:
    load_dotenv(ROOT / ".env")
    lat = float(os.environ.get("CITY_LAT", "24.8607"))
    lon = float(os.environ.get("CITY_LON", "67.0011"))
    ow_key = os.environ["OPENWEATHER_API_KEY"]
    aqicn_token = os.environ["AQICN_API_KEY"]

    record = collect_snapshot(
        lat=lat,
        lon=lon,
        ow_client=OpenWeatherClient(ow_key),
        aqicn_client=AqicnClient(aqicn_token, station_id=PINNED_KARACHI_STATION_ID),
    )
    out_path = append_snapshot(record)
    print(
        f"Logged snapshot at {record['collected_at_utc']} -> {out_path} "
        f"(AQICN @{record['aqicn_station_idx']} AQI={record['aqicn'].get('aqicn_aqi')}, "
        f"OW temp={record['openweather_weather'].get('temperature_c')} C)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
