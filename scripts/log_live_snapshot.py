"""Local-only live snapshot logger for QA accumulation over time.

Appends one UTC-timestamped JSONL record containing:
  - Every configured pinned AQICN station for the active city (freshness, raw reading, outlier flag)
  - Ground-truth median AQI across fresh eligible stations (QA/calibration only)
  - OpenWeather 2.5 current weather reading
  - OpenWeather 2.5 current air-pollution reading

Writes to `data/snapshots/<slug>_live_snapshots.jsonl` (gitignored). Never logs secrets.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CityConfig, load_city_config
from src.data.aqicn import AqicnClient, aggregate_aqicn_ground_truth, parse_station_reading
from src.data.openweather import OpenWeatherClient, parse_air_pollution, parse_current_weather


def _json_safe(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, tuple):
        return list(value)
    return value


def collect_snapshot(
    *,
    city_cfg: CityConfig,
    ow_client: OpenWeatherClient,
    aqicn_token: str,
    aqicn_clients: dict[int, AqicnClient] | None = None,
    collected_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Collect a single combined live snapshot across all configured AQICN stations + OpenWeather."""
    ts = (collected_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

    raw_readings: list[dict[str, Any]] = []
    station_errors: dict[str, str] = {}
    for sid in city_cfg.aqicn.all_station_ids:
        try:
            client = (
                aqicn_clients[sid]
                if aqicn_clients is not None and sid in aqicn_clients
                else AqicnClient(aqicn_token, station_id=sid)
            )
            raw_feed = client.fetch_station_feed()
            raw_readings.append(parse_station_reading(raw_feed))
        except Exception as exc:  # noqa: BLE001
            station_errors[str(sid)] = f"{type(exc).__name__}: {exc}"

    gt = aggregate_aqicn_ground_truth(
        raw_readings,
        now_utc=ts,
        max_age_hours=city_cfg.aqicn.max_age_hours,
        min_required_pollutants=city_cfg.aqicn.min_required_pollutants,
        outlier_mad_multiplier=city_cfg.aqicn.outlier_mad_multiplier,
        outlier_min_abs_diff=city_cfg.aqicn.outlier_min_abs_diff,
    )

    ow_weather_raw = ow_client.fetch_current_weather(city_cfg.lat, city_cfg.lon)
    ow_weather_parsed = {k: _json_safe(v) for k, v in parse_current_weather(ow_weather_raw).items()}

    ow_aq_raw = ow_client.fetch_current_air_pollution(city_cfg.lat, city_cfg.lon)
    ow_aq_df = parse_air_pollution(ow_aq_raw)
    ow_aq_parsed = {k: _json_safe(v) for k, v in ow_aq_df.iloc[0].to_dict().items()} if not ow_aq_df.empty else {}

    stations_serialized = [
        {k: _json_safe(v) for k, v in st.__dict__.items()} for st in gt.stations
    ]

    return {
        "collected_at_utc": ts.isoformat(),
        "city": city_cfg.slug,
        "lat": city_cfg.lat,
        "lon": city_cfg.lon,
        "aqicn_ground_truth_median_aqi": gt.median_aqi,
        "aqicn_station_count_fresh": gt.station_count_fresh,
        "aqicn_station_count_used": gt.station_count_used,
        "aqicn_outlier_station_ids": list(gt.outlier_station_ids),
        "aqicn_stations": stations_serialized,
        "aqicn_errors": station_errors,
        "openweather_weather": ow_weather_parsed,
        "openweather_air_pollution": ow_aq_parsed,
    }


def append_snapshot(record: dict[str, Any], path: Path) -> Path:
    """Append a snapshot JSON object as a single JSONL line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = load_city_config()
    ow_key = os.environ["OPENWEATHER_API_KEY"]
    aqicn_token = os.environ["AQICN_API_KEY"]

    record = collect_snapshot(
        city_cfg=cfg,
        ow_client=OpenWeatherClient(ow_key),
        aqicn_token=aqicn_token,
    )
    out_path = ROOT / "data" / "snapshots" / f"{cfg.slug}_live_snapshots.jsonl"
    append_snapshot(record, out_path)
    print(
        f"Logged {cfg.name} snapshot at {record['collected_at_utc']} -> {out_path} "
        f"(median AQI={record['aqicn_ground_truth_median_aqi']}, "
        f"used={record['aqicn_station_count_used']}/{len(cfg.aqicn.all_station_ids)}, "
        f"OW temp={record['openweather_weather'].get('temperature_c')} C)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
