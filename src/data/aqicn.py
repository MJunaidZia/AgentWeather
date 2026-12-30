"""Thin client for AQICN / WAQI pinned strictly to a numeric station ID (`feed/@<idx>/`).

Never resolves stations by city name so upstream station reassignments cannot silently
change the physical sensor backing AgentWeather QA comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from src.data._http import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SEC,
    ApiClientError,
    get_json_with_retry,
    redact_secrets,
)

AQICN_BASE_URL = "https://api.waqi.info"
PINNED_KARACHI_STATION_ID = 11790


@dataclass(frozen=True)
class StationMetadata:
    """Verified metadata for a pinned AQICN monitoring station."""

    idx: int
    name: str
    lat: float | None
    lon: float | None
    distance_km: float | None
    attributions: tuple[str, ...]
    observed_at_utc: pd.Timestamp | None
    local_time_iso: str | None
    reported_iaqi_keys: tuple[str, ...]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(a)))


class AqicnClient:
    """HTTP client for AQICN/WAQI pinned by numeric station ID."""

    def __init__(
        self,
        token: str,
        *,
        station_id: int = PINNED_KARACHI_STATION_ID,
        base_url: str = AQICN_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        session: requests.Session | None = None,
    ) -> None:
        cleaned = (token or "").strip()
        if not cleaned:
            raise ValueError("AQICN API token must not be empty.")
        if not isinstance(station_id, int) or isinstance(station_id, bool) or station_id <= 0:
            raise ValueError("station_id must be a positive integer (never a city name).")
        self._token = cleaned
        self._station_id = station_id
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._session = session

    @property
    def station_id(self) -> int:
        return self._station_id

    def fetch_station_feed(self) -> dict[str, Any]:
        """Fetch raw JSON from GET /feed/@{station_id}/."""
        url = f"{self._base_url}/feed/@{self._station_id}/"
        payload = get_json_with_retry(
            url,
            params={"token": self._token},
            secrets=(self._token,),
            timeout=self._timeout,
            max_retries=self._max_retries,
            session=self._session,
        )
        if payload.get("status") != "ok":
            safe_detail = redact_secrets(str(payload.get("data", "unknown error")), (self._token,))
            raise ApiClientError(f"AQICN station @{self._station_id} returned status={payload.get('status')}: {safe_detail}")
        return payload


def extract_station_metadata(
    payload: dict[str, Any],
    *,
    target_lat: float | None = None,
    target_lon: float | None = None,
) -> StationMetadata:
    """Extract station identity, coordinates, distance, freshness, and reported keys."""
    if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
        raise ApiClientError("AQICN payload does not contain a valid 'data' object with status='ok'.")

    data = payload["data"]
    city = data.get("city", {}) or {}
    geo = city.get("geo")
    lat: float | None = None
    lon: float | None = None
    dist_km: float | None = None
    if isinstance(geo, list) and len(geo) == 2:
        lat = _to_float_or_none(geo[0])
        lon = _to_float_or_none(geo[1])
        if lat is not None and lon is not None and target_lat is not None and target_lon is not None:
            dist_km = round(haversine_km(target_lat, target_lon, lat, lon), 3)

    attributions = tuple(
        str(item.get("name", ""))
        for item in (data.get("attributions") or [])
        if isinstance(item, dict) and item.get("name")
    )
    time_block = data.get("time", {}) or {}
    # IMPORTANT: AQICN/WAQI's `time.v` epoch encodes LOCAL wall-clock time as if it were UTC
    # (e.g. "2025-03-04 16:00:00+05:00" has v=1741104000, which decodes to 16:00Z instead of 11:00Z!).
    # Always prefer `time.iso` (which carries the explicit UTC offset) over `time.v`.
    observed_utc: pd.Timestamp | None = None
    if time_block.get("iso"):
        observed_utc = pd.Timestamp(time_block["iso"]).tz_convert("UTC")
    elif time_block.get("s") and time_block.get("tz"):
        observed_utc = pd.Timestamp(f"{time_block['s']}{time_block['tz']}").tz_convert("UTC")
    elif time_block.get("v") is not None:
        observed_utc = pd.Timestamp(int(time_block["v"]), unit="s", tz="UTC")

    iaqi = data.get("iaqi", {}) or {}
    keys = tuple(sorted(str(k) for k in iaqi.keys()))

    return StationMetadata(
        idx=int(data["idx"]),
        name=str(city.get("name", "unknown")),
        lat=lat,
        lon=lon,
        distance_km=dist_km,
        attributions=attributions,
        observed_at_utc=observed_utc,
        local_time_iso=time_block.get("iso") or time_block.get("s"),
        reported_iaqi_keys=keys,
    )


def parse_station_reading(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse current reading from an AQICN station feed payload.

    NOTE: `iaqi` entries returned by AQICN are **sub-indices** (on EPA AQI scale for
    pollutants, or native units for weather fields like t/h/w/p), NOT raw µg/m³
    concentrations. Keep them clearly prefixed with `aqicn_`!
    """
    if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
        raise ApiClientError("AQICN payload does not contain a valid 'data' object with status='ok'.")

    data = payload["data"]
    time_block = data.get("time", {}) or {}
    # Prefer `time.iso` over `time.v` because WAQI encodes local wall-clock time in `time.v`.
    obs_utc: pd.Timestamp | None = None
    if time_block.get("iso"):
        obs_utc = pd.Timestamp(time_block["iso"]).tz_convert("UTC")
    elif time_block.get("s") and time_block.get("tz"):
        obs_utc = pd.Timestamp(f"{time_block['s']}{time_block['tz']}").tz_convert("UTC")
    elif time_block.get("v") is not None:
        obs_utc = pd.Timestamp(int(time_block["v"]), unit="s", tz="UTC")

    iaqi = data.get("iaqi", {}) or {}

    def _iaqi(key: str) -> float | None:
        entry = iaqi.get(key)
        if isinstance(entry, dict):
            return _to_float_or_none(entry.get("v"))
        return None

    return {
        "station_idx": int(data.get("idx", -1)),
        "observed_at_utc": obs_utc,
        "aqicn_aqi": _to_float_or_none(data.get("aqi")),
        "dominant_pollutant": data.get("dominentpol"),
        "aqicn_iaqi_pm25": _iaqi("pm25"),
        "aqicn_iaqi_pm10": _iaqi("pm10"),
        "aqicn_iaqi_o3": _iaqi("o3"),
        "aqicn_iaqi_no2": _iaqi("no2"),
        "aqicn_iaqi_so2": _iaqi("so2"),
        "aqicn_iaqi_co": _iaqi("co"),
        "aqicn_temp_c": _iaqi("t"),
        "aqicn_humidity_pct": _iaqi("h"),
        "aqicn_pressure_hpa": _iaqi("p"),
        "aqicn_wind_ms": _iaqi("w"),
        "aqicn_dew_c": _iaqi("dew"),
    }


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
