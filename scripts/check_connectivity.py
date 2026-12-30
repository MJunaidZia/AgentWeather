"""Phase 0 API and Hopsworks connectivity check.

Verifies that each external service required by AgentWeather is reachable and
authenticated without ever printing secret values (API keys or tokens).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence
from urllib.parse import quote

import requests
from dotenv import load_dotenv

DEFAULT_TIMEOUT_SEC = 10
DEFAULT_CITY_LAT = "24.8607"
DEFAULT_CITY_LON = "67.0011"
DEFAULT_HOPSWORKS_HOST = "c.app.hopsworks.ai"
DEFAULT_AQICN_STATION_ID = "11790"
MAX_AQICN_AGE_HOURS = 6.0
REDACTED = "***REDACTED***"


@dataclass(frozen=True)
class CheckResult:
    """Result of a single connectivity check."""

    service: str
    status: str  # "PASS", "MISSING", or "FAIL"
    detail: str


def is_placeholder(value: str | None) -> bool:
    """Return True when an environment variable is unset or still a template placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    return lower.startswith("your_") or lower.endswith("_here") or cleaned in {"changeme", "placeholder"}


def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Mask every non-empty secret (raw and URL-encoded) in an output or error message."""
    sanitized = text
    candidates: list[str] = []
    for secret in secrets:
        if not secret or is_placeholder(secret):
            continue
        candidates.append(secret)
        encoded = quote(secret, safe="")
        if encoded != secret:
            candidates.append(encoded)

    # Replace longest strings first to avoid partial mask artifacts.
    for token in sorted(set(candidates), key=len, reverse=True):
        sanitized = sanitized.replace(token, REDACTED)
    return sanitized


def _get_json(
    url: str,
    params: dict[str, str],
    secrets: Sequence[str | None],
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> tuple[int, dict]:
    """Execute a GET request and return (status_code, parsed_json) with secret-safe errors."""
    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.status_code, response.json()
    except Exception as exc:  # noqa: BLE001 - wrap and redact before surfacing
        safe_msg = redact_secrets(str(exc), secrets)
        raise RuntimeError(f"{type(exc).__name__}: {safe_msg}") from None


def check_openweather_weather(lat: str, lon: str, api_key: str | None) -> CheckResult:
    """Verify OpenWeather 2.5 Current Weather endpoint."""
    service = "OpenWeather 2.5 (Weather)"
    if is_placeholder(api_key):
        return CheckResult(service, "MISSING", "OPENWEATHER_API_KEY is not set.")
    try:
        status_code, payload = _get_json(
            "https://api.openweathermap.org/data/2.5/weather",
            {"lat": lat, "lon": lon, "appid": api_key or "", "units": "metric"},
            secrets=[api_key],
        )
        city = payload.get("name", "unknown")
        return CheckResult(service, "PASS", f"HTTP {status_code}, resolved station '{city}'.")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", redact_secrets(str(exc), [api_key]))


def check_openweather_air_pollution(lat: str, lon: str, api_key: str | None) -> CheckResult:
    """Verify OpenWeather 2.5 Air Pollution endpoint."""
    service = "OpenWeather 2.5 (Air Pollution)"
    if is_placeholder(api_key):
        return CheckResult(service, "MISSING", "OPENWEATHER_API_KEY is not set.")
    try:
        status_code, payload = _get_json(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            {"lat": lat, "lon": lon, "appid": api_key or ""},
            secrets=[api_key],
        )
        items = len(payload.get("list", []))
        return CheckResult(service, "PASS", f"HTTP {status_code}, records returned={items}.")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", redact_secrets(str(exc), [api_key]))


def _parse_aqicn_obs_utc(time_block: dict) -> tuple[datetime | None, str]:
    """Parse AQICN timestamp preferring `time.iso` (WAQI `time.v` stores local wall-clock as UTC)."""
    iso_str = time_block.get("iso")
    if iso_str:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), str(iso_str)
    s_val = time_block.get("s")
    tz_val = time_block.get("tz")
    if s_val and tz_val:
        combined = f"{s_val}{tz_val}"
        return datetime.fromisoformat(combined).astimezone(timezone.utc), combined
    v_val = time_block.get("v")
    if v_val is not None:
        dt = datetime.fromtimestamp(int(v_val), tz=timezone.utc)
        return dt, dt.isoformat()
    return None, "unknown"


def check_aqicn(
    lat: str,
    lon: str,
    token: str | None,
    *,
    station_id: str | int = DEFAULT_AQICN_STATION_ID,
    max_age_hours: float = MAX_AQICN_AGE_HOURS,
    now_utc: datetime | None = None,
) -> CheckResult:
    """Verify pinned AQICN/WAQI station feed and fail if the observation is stale (>6h)."""
    service = f"AQICN (WAQI @{station_id})"
    if is_placeholder(token):
        return CheckResult(service, "MISSING", "AQICN_API_KEY is not set.")
    try:
        # Always pin by numeric station ID (never geo:/city name, which silently jumps stations).
        status_code, payload = _get_json(
            f"https://api.waqi.info/feed/@{station_id}/",
            {"token": token or ""},
            secrets=[token],
        )
        if payload.get("status") != "ok":
            err_detail = redact_secrets(str(payload.get("data", "unknown error")), [token])
            return CheckResult(service, "FAIL", f"API status={payload.get('status')}: {err_detail}")

        data = payload.get("data", {}) or {}
        idx = data.get("idx", "unknown")
        station_name = (data.get("city", {}) or {}).get("name", "unknown")
        aqi = data.get("aqi", "n/a")
        obs_utc, iso_label = _parse_aqicn_obs_utc(data.get("time", {}) or {})
        ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

        if obs_utc is None:
            return CheckResult(
                service,
                "FAIL",
                f"HTTP {status_code}, idx={idx} '{station_name}', AQI={aqi}, time.iso missing (age=unknown).",
            )

        age_hours = (ref_now - obs_utc).total_seconds() / 3600.0
        detail = (
            f"HTTP {status_code}, idx={idx} '{station_name}', AQI={aqi}, "
            f"time.iso={iso_label}, age={age_hours:.1f}h"
        )
        if age_hours > max_age_hours:
            return CheckResult(service, "FAIL", f"{detail} (STALE > {max_age_hours:.0f}h threshold)")
        return CheckResult(service, "PASS", detail)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", redact_secrets(str(exc), [token]))


def check_open_meteo(lat: str, lon: str) -> CheckResult:
    """Verify Open-Meteo free forecast endpoint (used for UV index and backfill)."""
    service = "Open-Meteo (UV Index)"
    try:
        status_code, payload = _get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": lat,
                "longitude": lon,
                "current": "uv_index",
                "hourly": "uv_index",
                "forecast_days": "1",
            },
            secrets=[],
        )
        uv_now = payload.get("current", {}).get("uv_index", "n/a")
        return CheckResult(service, "PASS", f"HTTP {status_code}, current uv_index={uv_now}.")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", str(exc))


def check_groq(api_key: str | None) -> CheckResult:
    """Verify Groq API authentication by listing available models without spending tokens."""
    service = "Groq LLM API"
    if is_placeholder(api_key):
        return CheckResult(service, "MISSING", "GROQ_API_KEY is not set.")
    try:
        from groq import Groq

        client = Groq(api_key=api_key, timeout=DEFAULT_TIMEOUT_SEC)
        models = client.models.list()
        count = len(getattr(models, "data", []) or [])
        return CheckResult(service, "PASS", f"Authenticated, {count} models available.")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", redact_secrets(str(exc), [api_key]))


def check_hopsworks(api_key: str | None, project_name: str | None, host: str) -> CheckResult:
    """Verify Hopsworks Serverless authentication, Feature Store, and Model Registry access."""
    service = "Hopsworks (FS + MR)"
    if is_placeholder(api_key):
        return CheckResult(service, "MISSING", "HOPSWORKS_API_KEY is not set.")
    if is_placeholder(project_name):
        return CheckResult(service, "MISSING", "HOPSWORKS_PROJECT is not set.")
    try:
        import hopsworks

        project = hopsworks.login(
            api_key_value=api_key,
            project=project_name,
            host=host,
        )
        fs = project.get_feature_store()
        mr = project.get_model_registry()
        return CheckResult(
            service,
            "PASS",
            f"Connected to project '{project.name}' (FS={fs.name}, MR={mr}).",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(service, "FAIL", redact_secrets(str(exc), [api_key]))


def run_all_checks(env: dict[str, str] | None = None) -> list[CheckResult]:
    """Run all Phase 0 connectivity checks using the provided env mapping or os.environ."""
    source = env if env is not None else os.environ
    lat = source.get("CITY_LAT", DEFAULT_CITY_LAT)
    lon = source.get("CITY_LON", DEFAULT_CITY_LON)
    ow_key = source.get("OPENWEATHER_API_KEY")
    aqicn_key = source.get("AQICN_API_KEY")
    groq_key = source.get("GROQ_API_KEY")
    hw_key = source.get("HOPSWORKS_API_KEY")
    hw_project = source.get("HOPSWORKS_PROJECT")
    hw_host = source.get("HOPSWORKS_HOST", DEFAULT_HOPSWORKS_HOST)

    checks: list[Callable[[], CheckResult]] = [
        lambda: check_openweather_weather(lat, lon, ow_key),
        lambda: check_openweather_air_pollution(lat, lon, ow_key),
        lambda: check_aqicn(lat, lon, aqicn_key),
        lambda: check_open_meteo(lat, lon),
        lambda: check_groq(groq_key),
        lambda: check_hopsworks(hw_key, hw_project, hw_host),
    ]
    return [fn() for fn in checks]


def main() -> int:
    """Load .env, run connectivity checks, print a safe summary, and return exit code."""
    load_dotenv()
    results = run_all_checks()

    print("AgentWeather Phase 0 Connectivity Check")
    print("-" * 60)
    for res in results:
        print(f"[{res.status:7s}] {res.service}: {res.detail}")
    print("-" * 60)

    failures = [r for r in results if r.status != "PASS"]
    print(f"Summary: {len(results) - len(failures)}/{len(results)} passed.")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
