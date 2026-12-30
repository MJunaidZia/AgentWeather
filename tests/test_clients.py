"""Offline unit tests for API clients, parsers, retries, and secret redaction.

Uses tiny scrubbed JSON fixtures in `tests/fixtures/` (never makes live HTTP calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from src.data._http import REDACTED, ApiClientError, get_json_with_retry, redact_secrets
from src.data.aqicn import (
    PINNED_KARACHI_STATION_ID,
    AqicnClient,
    extract_station_metadata,
    haversine_km,
    parse_station_reading,
)
from src.data.openmeteo import OpenMeteoClient, parse_hourly_series
from src.data.openweather import OpenWeatherClient, parse_air_pollution, parse_current_weather

FIXTURES = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_parse_openweather_current_weather_fixture() -> None:
    raw = _load_fixture("openweather_current_weather.json")
    parsed = parse_current_weather(raw)
    assert str(parsed["timestamp"].tz) == "UTC"
    assert parsed["station_name"] == "Karachi"
    assert parsed["temperature_c"] is not None
    assert parsed["wind_speed_ms"] is not None


def test_parse_openweather_air_pollution_fixture() -> None:
    raw = _load_fixture("openweather_air_pollution.json")
    df = parse_air_pollution(raw)
    assert len(df) == 3
    assert str(df["timestamp"].dt.tz) == "UTC"
    for col in ("ow_aqi_1_5", "pm2_5_ugm3", "pm10_ugm3", "o3_ugm3", "no2_ugm3", "so2_ugm3", "co_ugm3"):
        assert col in df.columns


def test_parse_aqicn_11790_fixture_and_station_pinning() -> None:
    raw = _load_fixture("aqicn_11790.json")
    meta = extract_station_metadata(raw, target_lat=24.8607, target_lon=67.0011)
    assert meta.idx == PINNED_KARACHI_STATION_ID
    assert "Karachi US Consulate" in meta.name
    assert meta.distance_km is not None and 1.0 < meta.distance_km < 5.0
    assert "pm25" in meta.reported_iaqi_keys
    assert "o3" not in meta.reported_iaqi_keys  # Only PM2.5 pollutant is reported

    reading = parse_station_reading(raw)
    assert reading["station_idx"] == 11790
    assert reading["aqicn_aqi"] == 161.0
    assert reading["dominant_pollutant"] == "pm25"
    assert str(reading["observed_at_utc"].tz) == "UTC"
    # Regression test: WAQI `time.v` encodes local +05:00 wall clock as UTC (16:00Z).
    # `time.iso` is "2025-03-04T16:00:00+05:00" == 11:00:00Z.
    assert reading["observed_at_utc"] == meta.observed_at_utc
    assert reading["observed_at_utc"].hour == 11

    # Must reject non-integer or invalid station IDs (never accept city names).
    with pytest.raises(ValueError):
        AqicnClient("tok", station_id="karachi")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AqicnClient("tok", station_id=0)


def test_haversine_km_zero_and_known_distance() -> None:
    assert haversine_km(24.8607, 67.0011, 24.8607, 67.0011) == pytest.approx(0.0, abs=1e-9)
    dist = haversine_km(24.8607, 67.0011, 24.8415, 67.0091)
    assert 2.0 < dist < 2.6


def test_parse_openmeteo_fixtures_utc() -> None:
    w_raw = _load_fixture("openmeteo_weather.json")
    w_df = parse_hourly_series(w_raw)
    assert len(w_df) == 4
    assert str(w_df["timestamp"].dt.tz) == "UTC"
    assert "temperature_2m" in w_df.columns
    assert "precipitation" in w_df.columns

    aq_raw = _load_fixture("openmeteo_air_quality.json")
    aq_df = parse_hourly_series(aq_raw)
    assert len(aq_df) == 4
    assert str(aq_df["timestamp"].dt.tz) == "UTC"
    assert "us_aqi" in aq_df.columns
    assert "uv_index" in aq_df.columns


def test_aqicn_client_uses_pinned_station_url() -> None:
    captured: dict = {}
    session = MagicMock()

    def fake_get(url, params=None, timeout=15.0):  # noqa: ANN001
        captured["url"] = url
        captured["params"] = params
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = _load_fixture("aqicn_11790.json")
        return resp

    session.get.side_effect = fake_get
    client = AqicnClient("secret-tok", station_id=11790, session=session)
    client.fetch_station_feed()
    assert captured["url"] == "https://api.waqi.info/feed/@11790/"
    assert captured["params"] == {"token": "secret-tok"}


def test_retry_backoff_and_secret_redaction() -> None:
    secret = "ow_super_secret+key/99"
    session = MagicMock()

    r503 = MagicMock()
    r503.status_code = 503
    r503.raise_for_status.side_effect = requests.HTTPError("503 Service Unavailable")

    r200 = MagicMock()
    r200.status_code = 200
    r200.raise_for_status.return_value = None
    r200.json.return_value = {"ok": True}

    session.get.side_effect = [r503, r200]
    slept: list[float] = []
    payload = get_json_with_retry(
        "https://api.example.com/test",
        params={"appid": secret},
        secrets=(secret,),
        max_retries=2,
        backoff_factor=0.5,
        session=session,
        sleep_fn=slept.append,
    )
    assert payload == {"ok": True}
    assert slept == [0.5]

    # Non-retryable 401 fails immediately and redacts secret.
    session401 = MagicMock()
    r401 = MagicMock()
    r401.status_code = 401
    r401.raise_for_status.side_effect = requests.HTTPError(f"401 for url ?appid={secret}")
    session401.get.return_value = r401
    with pytest.raises(ApiClientError) as exc_info:
        get_json_with_retry(
            "https://api.example.com/test",
            params={"appid": secret},
            secrets=(secret,),
            max_retries=3,
            session=session401,
            sleep_fn=lambda _: None,
        )
    assert session401.get.call_count == 1
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)
    assert redact_secrets(f"token={secret}", [secret]) == f"token={REDACTED}"


def test_openmeteo_client_never_requests_precipitation_probability() -> None:
    captured: dict = {}
    session = MagicMock()

    def fake_get(url, params=None, timeout=20.0):  # noqa: ANN001
        captured["params"] = params
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = _load_fixture("openmeteo_weather.json")
        return resp

    session.get.side_effect = fake_get
    om = OpenMeteoClient(session=session)
    om.fetch_forecast_weather(24.8607, 67.0011)
    assert "precipitation_probability" not in captured["params"]["hourly"]
    assert captured["params"]["timezone"] == "UTC"


def test_openweather_client_rejects_inverted_history_dates() -> None:
    ow = OpenWeatherClient("dummy-key")
    with pytest.raises(ValueError):
        ow.fetch_historical_air_pollution(24.8607, 67.0011, 200, 100)
