"""Pure-Python solar elevation helper (no compiled dependencies).

Implements the standard NOAA approximate solar position equations (fractional year
method, accurate to ~0.1–0.5 degrees) solely to determine whether the sun is below
the horizon so UV index can safely be imputed as 0.0 at night.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

KARACHI_LAT = 24.8607
KARACHI_LON = 67.0011


def solar_elevation_deg(timestamp_utc: datetime, lat: float = KARACHI_LAT, lon: float = KARACHI_LON) -> float:
    """Return solar elevation angle in degrees above the horizon for a UTC datetime."""
    if timestamp_utc.tzinfo is None:
        dt = timestamp_utc.replace(tzinfo=timezone.utc)
    else:
        dt = timestamp_utc.astimezone(timezone.utc)

    day_of_year = dt.timetuple().tm_yday
    hour_utc = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    is_leap = (dt.year % 4 == 0 and dt.year % 100 != 0) or (dt.year % 400 == 0)
    days_in_year = 366.0 if is_leap else 365.0

    # Fractional year in radians (NOAA General Solar Position Calculations)
    gamma = (2.0 * math.pi / days_in_year) * (day_of_year - 1 + (hour_utc - 12.0) / 24.0)

    # Equation of time (minutes)
    eq_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    # Solar declination angle (radians)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    # True solar time (minutes) and hour angle (degrees -> radians)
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
    lat: float = KARACHI_LAT,
    lon: float = KARACHI_LON,
    *,
    elevation_threshold_deg: float = -0.833,
) -> bool:
    """Return True when the sun is below the refraction-adjusted horizon (UV == 0)."""
    dt = timestamp_utc.to_pydatetime() if isinstance(timestamp_utc, pd.Timestamp) else timestamp_utc
    return solar_elevation_deg(dt, lat=lat, lon=lon) <= elevation_threshold_deg
