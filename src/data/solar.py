"""Pure-Python solar elevation and local-timezone helpers (no compiled dependencies).

Implements the NOAA approximate solar position equations (fractional year method)
solely to determine whether the sun is below the horizon so missing UV index values
can safely be imputed as 0.0 at night. Coordinates are always passed explicitly from
`CityConfig` (never hardcoded to one city).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd


def solar_elevation_deg(timestamp_utc: datetime, *, lat: float, lon: float) -> float:
    """Return solar elevation angle in degrees above the horizon for a UTC datetime."""
    if timestamp_utc.tzinfo is None:
        dt = timestamp_utc.replace(tzinfo=timezone.utc)
    else:
        dt = timestamp_utc.astimezone(timezone.utc)

    day_of_year = dt.timetuple().tm_yday
    hour_utc = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    is_leap = (dt.year % 4 == 0 and dt.year % 100 != 0) or (dt.year % 400 == 0)
    days_in_year = 366.0 if is_leap else 365.0

    gamma = (2.0 * math.pi / days_in_year) * (day_of_year - 1 + (hour_utc - 12.0) / 24.0)

    eq_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    true_solar_time = (hour_utc * 60.0 + eq_time + 4.0 * lon) % 1440.0
    hour_angle_deg = true_solar_time / 4.0 - 180.0
    hour_angle = math.radians(hour_angle_deg)

    lat_rad = math.radians(lat)
    cos_zenith = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle)
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_deg = math.degrees(math.acos(cos_zenith))
    return 90.0 - zenith_deg


def is_night_utc(
    timestamp_utc: datetime | pd.Timestamp,
    *,
    lat: float,
    lon: float,
    elevation_threshold_deg: float = -0.833,
) -> bool:
    """Return True when the sun is below the refraction-adjusted horizon (UV == 0)."""
    dt = timestamp_utc.to_pydatetime() if isinstance(timestamp_utc, pd.Timestamp) else timestamp_utc
    return solar_elevation_deg(dt, lat=lat, lon=lon) <= elevation_threshold_deg


def convert_utc_to_local(timestamps_utc: pd.Series, display_timezone: str) -> pd.Series:
    """Convert UTC timestamps to local wall-clock timezone (e.g. `Asia/Kolkata`, `Asia/Karachi`)."""
    tz = ZoneInfo(display_timezone)
    return pd.to_datetime(timestamps_utc, utc=True).dt.tz_convert(tz)
