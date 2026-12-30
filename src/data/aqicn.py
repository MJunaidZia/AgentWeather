"""Thin client for AQICN / WAQI pinned strictly to numeric station IDs (`feed/@<idx>/`).

Never resolves stations by city name or `geo:` coordinates so upstream station
reassignments cannot silently switch sensors across cities or countries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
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


@dataclass(frozen=True)
class StationEvaluation:
    """Freshness and eligibility evaluation for a single AQICN station reading."""

    station_idx: int
    station_name: str
    observed_at_utc: pd.Timestamp | None
    local_time_iso: str | None
    age_hours: float | None
    aqicn_aqi: float | None
    has_required_pollutants: bool
    is_fresh: bool
    is_eligible: bool
    is_outlier: bool
    dominant_pollutant: str | None
    iaqi_pm25: float | None
    iaqi_pm10: float | None
    iaqi_o3: float | None
    iaqi_no2: float | None
    iaqi_so2: float | None
    iaqi_co: float | None


@dataclass(frozen=True)
class GroundTruthSummary:
    """Median ground-truth AQICN AQI across fresh eligible stations (QA/calibration only)."""

    median_aqi: float | None
    station_count_total: int
    station_count_fresh: int
    station_count_used: int
    outlier_station_ids: tuple[int, ...]
    stations: tuple[StationEvaluation, ...]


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
        station_id: int,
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


def _parse_observed_utc(time_block: dict[str, Any]) -> pd.Timestamp | None:
    """Prefer `time.iso` because WAQI encodes local wall-clock time inside `time.v`."""
    if time_block.get("iso"):
        return pd.Timestamp(time_block["iso"]).tz_convert("UTC")
    if time_block.get("s") and time_block.get("tz"):
        return pd.Timestamp(f"{time_block['s']}{time_block['tz']}").tz_convert("UTC")
    if time_block.get("v") is not None:
        return pd.Timestamp(int(time_block["v"]), unit="s", tz="UTC")
    return None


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
    observed_utc = _parse_observed_utc(time_block)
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
    obs_utc = _parse_observed_utc(time_block)
    iaqi = data.get("iaqi", {}) or {}

    def _iaqi(key: str) -> float | None:
        entry = iaqi.get(key)
        if isinstance(entry, dict):
            return _to_float_or_none(entry.get("v"))
        return None

    return {
        "station_idx": int(data.get("idx", -1)),
        "station_name": str((data.get("city", {}) or {}).get("name", "unknown")),
        "observed_at_utc": obs_utc,
        "local_time_iso": time_block.get("iso") or time_block.get("s"),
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
        "reported_iaqi_keys": tuple(sorted(str(k) for k in iaqi.keys())),
    }


def evaluate_station_reading(
    reading: dict[str, Any],
    *,
    now_utc: datetime,
    max_age_hours: float,
    min_required_pollutants: Sequence[str] = ("pm25",),
) -> StationEvaluation:
    """Evaluate a single parsed AQICN reading for freshness and required pollutants."""
    ref_now = now_utc.astimezone(timezone.utc)
    obs = reading.get("observed_at_utc")
    obs_ts = pd.Timestamp(obs).tz_convert("UTC") if obs is not None else None
    age_h = (ref_now - obs_ts.to_pydatetime()).total_seconds() / 3600.0 if obs_ts is not None else None
    is_fresh = age_h is not None and age_h < max_age_hours

    keys = set(reading.get("reported_iaqi_keys") or ())
    if not keys:
        # Derive present pollutant keys from parsed columns if caller didn't attach raw keys.
        for pol in ("pm25", "pm10", "o3", "no2", "so2", "co"):
            if reading.get(f"aqicn_iaqi_{pol}") is not None:
                keys.add(pol)
    has_req = all(p.lower() in keys and reading.get(f"aqicn_iaqi_{p.lower()}") is not None for p in min_required_pollutants)
    aqi_val = _to_float_or_none(reading.get("aqicn_aqi"))
    eligible = is_fresh and has_req and aqi_val is not None

    return StationEvaluation(
        station_idx=int(reading.get("station_idx", -1)),
        station_name=str(reading.get("station_name", "unknown")),
        observed_at_utc=obs_ts,
        local_time_iso=reading.get("local_time_iso"),
        age_hours=round(age_h, 3) if age_h is not None else None,
        aqicn_aqi=aqi_val,
        has_required_pollutants=has_req,
        is_fresh=is_fresh,
        is_eligible=eligible,
        is_outlier=False,
        dominant_pollutant=reading.get("dominant_pollutant"),
        iaqi_pm25=reading.get("aqicn_iaqi_pm25"),
        iaqi_pm10=reading.get("aqicn_iaqi_pm10"),
        iaqi_o3=reading.get("aqicn_iaqi_o3"),
        iaqi_no2=reading.get("aqicn_iaqi_no2"),
        iaqi_so2=reading.get("aqicn_iaqi_so2"),
        iaqi_co=reading.get("aqicn_iaqi_co"),
    )


def aggregate_aqicn_ground_truth(
    readings: Sequence[dict[str, Any]],
    *,
    now_utc: datetime,
    max_age_hours: float = 6.0,
    min_required_pollutants: Sequence[str] = ("pm25",),
    outlier_mad_multiplier: float = 3.5,
    outlier_min_abs_diff: float = 50.0,
) -> GroundTruthSummary:
    """Compute MEDIAN ground-truth AQI across fresh, eligible stations with MAD outlier guard.

    Outlier rule (applied only when >= 3 eligible fresh stations exist):
        Let `m = median(aqis)` and `mad = median(|aqis - m|)`.
        Robust scale `sigma = 1.4826 * mad`.
        A station is flagged as an outlier iff:
            `|aqi - m| > max(outlier_min_abs_diff, outlier_mad_multiplier * sigma)`
        The ground-truth AQI is then the median over the non-outlier inliers (falling back
        to all eligible stations if all were somehow flagged).
    """
    evals = [
        evaluate_station_reading(
            r,
            now_utc=now_utc,
            max_age_hours=max_age_hours,
            min_required_pollutants=min_required_pollutants,
        )
        for r in readings
    ]
    fresh_count = sum(1 for e in evals if e.is_fresh)
    eligible = [e for e in evals if e.is_eligible and e.aqicn_aqi is not None]

    if not eligible:
        return GroundTruthSummary(
            median_aqi=None,
            station_count_total=len(evals),
            station_count_fresh=fresh_count,
            station_count_used=0,
            outlier_station_ids=(),
            stations=tuple(evals),
        )

    vals = np.array([float(e.aqicn_aqi) for e in eligible], dtype=float)
    base_med = float(np.median(vals))
    outlier_ids: set[int] = set()

    if len(eligible) >= 3:
        mad = float(np.median(np.abs(vals - base_med)))
        threshold = max(outlier_min_abs_diff, outlier_mad_multiplier * 1.4826 * mad)
        for e in eligible:
            if abs(float(e.aqicn_aqi) - base_med) > threshold:
                outlier_ids.add(e.station_idx)

    updated_evals: list[StationEvaluation] = []
    inlier_vals: list[float] = []
    for e in evals:
        is_out = e.station_idx in outlier_ids
        updated_evals.append(
            StationEvaluation(
                **{**e.__dict__, "is_outlier": is_out}
            )
        )
        if e.is_eligible and e.aqicn_aqi is not None and not is_out:
            inlier_vals.append(float(e.aqicn_aqi))

    final_vals = inlier_vals if inlier_vals else [float(e.aqicn_aqi) for e in eligible]
    return GroundTruthSummary(
        median_aqi=round(float(np.median(final_vals)), 2),
        station_count_total=len(evals),
        station_count_fresh=fresh_count,
        station_count_used=len(final_vals),
        outlier_station_ids=tuple(sorted(outlier_ids)),
        stations=tuple(updated_evals),
    )


def aggregate_aqicn_by_obs_hour(
    readings: Sequence[dict[str, Any]],
    *,
    now_utc: datetime,
    max_age_hours: float = 6.0,
    min_required_pollutants: Sequence[str] = ("pm25",),
    outlier_mad_multiplier: float = 3.5,
    outlier_min_abs_diff: float = 50.0,
) -> pd.DataFrame:
    """Group readings by OBSERVATION hour (`obs_time` floored UTC) and compute median per hour.

    Never mixes readings from different observation hours inside a single median.
    Only stations fresh at ingestion (`age < max_age_hours`) and reporting required
    pollutants enter the MAD-filtered median.
    """
    columns = [
        "timestamp",
        "aqicn_gt_median_aqi",
        "aqicn_gt_station_count",
        "aqicn_gt_outlier_ids",
    ]
    by_hour: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    for r in readings:
        obs = r.get("observed_at_utc")
        if obs is None:
            continue
        obs_hour = pd.Timestamp(obs).tz_convert("UTC").floor("h")
        by_hour.setdefault(obs_hour, []).append(r)

    rows: list[dict[str, Any]] = []
    for obs_hour in sorted(by_hour.keys()):
        gt = aggregate_aqicn_ground_truth(
            by_hour[obs_hour],
            now_utc=now_utc,
            max_age_hours=max_age_hours,
            min_required_pollutants=min_required_pollutants,
            outlier_mad_multiplier=outlier_mad_multiplier,
            outlier_min_abs_diff=outlier_min_abs_diff,
        )
        rows.append(
            {
                "timestamp": obs_hour,
                "aqicn_gt_median_aqi": gt.median_aqi,
                "aqicn_gt_station_count": int(gt.station_count_used),
                "aqicn_gt_outlier_ids": ",".join(str(x) for x in gt.outlier_station_ids) if gt.outlier_station_ids else "",
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
