"""Thin client for OpenWeather 2.5 Weather and Air Pollution endpoints.

Returns raw JSON dictionaries and never logs or exposes the API key.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from src.data._http import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT_SEC, ApiClientError, get_json_with_retry

OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"


def _to_unix_utc(value: datetime | int) -> int:
    """Convert a timezone-aware datetime (or Unix seconds int) to integer UTC epoch seconds."""
    if isinstance(value, int):
        return value
    if value.tzinfo is None:
        raise ValueError("datetime arguments must be timezone-aware (UTC recommended).")
    return int(value.astimezone(timezone.utc).timestamp())


class OpenWeatherClient:
    """HTTP client for OpenWeather 2.5 APIs (free tier compatible, no credit card)."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = OPENWEATHER_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        session: requests.Session | None = None,
    ) -> None:
        cleaned = (api_key or "").strip()
        if not cleaned:
            raise ValueError("OpenWeather API key must not be empty.")
        self._api_key = cleaned
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._session = session

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {**params, "appid": self._api_key}
        return get_json_with_retry(
            f"{self._base_url}/{path.lstrip('/')}",
            params=query,
            secrets=(self._api_key,),
            timeout=self._timeout,
            max_retries=self._max_retries,
            session=self._session,
        )

    def fetch_current_weather(self, lat: float, lon: float, *, units: str = "metric") -> dict[str, Any]:
        """Fetch raw JSON from GET /data/2.5/weather."""
        return self._get("weather", {"lat": lat, "lon": lon, "units": units})

    def fetch_forecast_weather(self, lat: float, lon: float, *, units: str = "metric") -> dict[str, Any]:
        """Fetch raw JSON from GET /data/2.5/forecast (5-day / 3-hour)."""
        return self._get("forecast", {"lat": lat, "lon": lon, "units": units})

    def fetch_current_air_pollution(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch raw JSON from GET /data/2.5/air_pollution."""
        return self._get("air_pollution", {"lat": lat, "lon": lon})

    def fetch_forecast_air_pollution(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch raw JSON from GET /data/2.5/air_pollution/forecast."""
        return self._get("air_pollution/forecast", {"lat": lat, "lon": lon})

    def fetch_historical_air_pollution(
        self,
        lat: float,
        lon: float,
        start: datetime | int,
        end: datetime | int,
    ) -> dict[str, Any]:
        """Fetch raw JSON from GET /data/2.5/air_pollution/history."""
        start_ts = _to_unix_utc(start)
        end_ts = _to_unix_utc(end)
        if end_ts < start_ts:
            raise ValueError("end timestamp must be >= start timestamp.")
        return self._get(
            "air_pollution/history",
            {"lat": lat, "lon": lon, "start": start_ts, "end": end_ts},
        )


def parse_current_weather(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse an OpenWeather 2.5 current-weather JSON payload into canonical-ish UTC fields.

    Units (with units='metric'): temperature °C, humidity %, pressure hPa,
    wind speed m/s (converted to km/h only during fusion), rain.1h mm (preceding 1h sum).
    """
    if "dt" not in payload or "main" not in payload:
        raise ApiClientError("OpenWeather current-weather payload missing required 'dt' or 'main' keys.")

    main = payload["main"]
    wind = payload.get("wind", {}) or {}
    clouds = payload.get("clouds", {}) or {}
    rain = payload.get("rain", {}) or {}

    return {
        "timestamp": pd.Timestamp(int(payload["dt"]), unit="s", tz="UTC"),
        "temperature_c": _to_float_or_none(main.get("temp")),
        "relative_humidity_pct": _to_float_or_none(main.get("humidity")),
        "pressure_hpa": _to_float_or_none(main.get("pressure")),
        "wind_speed_ms": _to_float_or_none(wind.get("speed")),
        "wind_direction_deg": _to_float_or_none(wind.get("deg")),
        "cloud_cover_pct": _to_float_or_none(clouds.get("all")),
        "rain_1h_mm": _to_float_or_none(rain.get("1h")),
        "rain_3h_mm": _to_float_or_none(rain.get("3h")),
        "station_name": payload.get("name"),
    }


def parse_air_pollution(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse an OpenWeather 2.5 air-pollution JSON payload (current, forecast, or history).

    Pollutant units from OpenWeather 2.5 are all µg/m³. `ow_aqi_1_5` is OpenWeather's
    1-5 qualitative index (NOT comparable to the 0-500 US AQI scale).
    """
    records = payload.get("list")
    if not isinstance(records, list):
        raise ApiClientError("OpenWeather air-pollution payload missing 'list' array.")

    rows: list[dict[str, Any]] = []
    for item in records:
        ts_raw = item.get("dt")
        if ts_raw is None:
            continue
        comps = item.get("components", {}) or {}
        main = item.get("main", {}) or {}
        rows.append(
            {
                "timestamp": pd.Timestamp(int(ts_raw), unit="s", tz="UTC"),
                "ow_aqi_1_5": _to_float_or_none(main.get("aqi")),
                "pm2_5_ugm3": _to_float_or_none(comps.get("pm2_5")),
                "pm10_ugm3": _to_float_or_none(comps.get("pm10")),
                "o3_ugm3": _to_float_or_none(comps.get("o3")),
                "no2_ugm3": _to_float_or_none(comps.get("no2")),
                "so2_ugm3": _to_float_or_none(comps.get("so2")),
                "co_ugm3": _to_float_or_none(comps.get("co")),
                "no_ugm3": _to_float_or_none(comps.get("no")),
                "nh3_ugm3": _to_float_or_none(comps.get("nh3")),
            }
        )

    columns = [
        "timestamp",
        "ow_aqi_1_5",
        "pm2_5_ugm3",
        "pm10_ugm3",
        "o3_ugm3",
        "no2_ugm3",
        "so2_ugm3",
        "co_ugm3",
        "no_ugm3",
        "nh3_ugm3",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
