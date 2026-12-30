"""Thin client for Open-Meteo Forecast, Historical Forecast, Archive, and Air Quality APIs.

Always requests explicit UTC timestamps (`timezone=UTC`) and never requests
`precipitation_probability` as a feature (not available consistently historically).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import requests

from src.data._http import DEFAULT_MAX_RETRIES, ApiClientError, get_json_with_retry

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

DEFAULT_WEATHER_HOURLY_VARS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
)

DEFAULT_AIR_QUALITY_HOURLY_VARS: tuple[str, ...] = (
    "us_aqi",
    "pm2_5",
    "pm10",
    "ozone",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "uv_index",
)


class OpenMeteoClient:
    """HTTP client for Open-Meteo non-commercial free endpoints (no API key required)."""

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        max_retries: int = DEFAULT_MAX_RETRIES,
        session: requests.Session | None = None,
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._session = session

    def fetch_forecast_weather(
        self,
        lat: float,
        lon: float,
        *,
        hourly: Sequence[str] = DEFAULT_WEATHER_HOURLY_VARS,
        past_days: int = 0,
        forecast_days: int = 2,
        models: str | None = None,
    ) -> dict[str, Any]:
        """Fetch raw JSON from the live Weather Forecast API (with optional `past_days`)."""
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(hourly),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
        }
        if models:
            params["models"] = models
        return self._get(OPENMETEO_FORECAST_URL, params)

    def fetch_historical_forecast_weather(
        self,
        lat: float,
        lon: float,
        *,
        start_date: str,
        end_date: str,
        hourly: Sequence[str] = DEFAULT_WEATHER_HOURLY_VARS,
        models: str | None = None,
    ) -> dict[str, Any]:
        """Fetch raw JSON from the Historical Forecast API (stitched past NWP runs)."""
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly),
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
        }
        if models:
            params["models"] = models
        return self._get(OPENMETEO_HISTORICAL_FORECAST_URL, params)

    def fetch_archive_weather(
        self,
        lat: float,
        lon: float,
        *,
        start_date: str,
        end_date: str,
        hourly: Sequence[str] = DEFAULT_WEATHER_HOURLY_VARS,
        models: str | None = None,
    ) -> dict[str, Any]:
        """Fetch raw JSON from the Historical Weather Archive API (ERA5 / ERA5-Land)."""
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly),
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
        }
        if models:
            params["models"] = models
        return self._get(OPENMETEO_ARCHIVE_URL, params)

    def fetch_air_quality(
        self,
        lat: float,
        lon: float,
        *,
        hourly: Sequence[str] = DEFAULT_AIR_QUALITY_HOURLY_VARS,
        start_date: str | None = None,
        end_date: str | None = None,
        past_days: int | None = None,
        forecast_days: int | None = None,
        domains: str = "cams_global",
    ) -> dict[str, Any]:
        """Fetch raw JSON from the Air Quality API (CAMS global/Europe)."""
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(hourly),
            "domains": domains,
            "timezone": "UTC",
        }
        if start_date is not None:
            params["start_date"] = start_date
        if end_date is not None:
            params["end_date"] = end_date
        if past_days is not None:
            params["past_days"] = past_days
        if forecast_days is not None:
            params["forecast_days"] = forecast_days
        return self._get(OPENMETEO_AIR_QUALITY_URL, params)

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = get_json_with_retry(
            url,
            params=params,
            secrets=(),
            timeout=self._timeout,
            max_retries=self._max_retries,
            session=self._session,
        )
        if payload.get("error") is True:
            raise ApiClientError(f"Open-Meteo returned error: {payload.get('reason', 'unknown')}")
        return payload


def parse_hourly_series(
    payload: dict[str, Any],
    *,
    column_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Parse an Open-Meteo `hourly` JSON block into a UTC-aware DataFrame."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ApiClientError("Open-Meteo payload missing 'hourly.time' array.")

    times = hourly["time"]
    if not isinstance(times, list):
        raise ApiClientError("Open-Meteo 'hourly.time' must be a list.")

    tz_name = str(payload.get("timezone", "UTC"))
    ts = pd.to_datetime(times, errors="raise")
    if ts.tz is None:
        ts = ts.tz_localize("UTC" if tz_name in {"UTC", "GMT"} else tz_name).tz_convert("UTC")
    else:
        ts = ts.tz_convert("UTC")

    data: dict[str, Any] = {"timestamp": ts}
    for key, values in hourly.items():
        if key == "time":
            continue
        if len(values) != len(times):
            raise ApiClientError(f"Open-Meteo column '{key}' length {len(values)} != time length {len(times)}.")
        target_col = column_map.get(key, key) if column_map else key
        data[target_col] = pd.to_numeric(pd.Series(values), errors="coerce")

    return pd.DataFrame(data)
