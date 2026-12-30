"""Offline unit tests for API clients, parsers, AQICN median/outlier rule, retries, and redaction.

Uses tiny scrubbed JSON fixtures in `tests/fixtures/` for BOTH Delhi and Karachi.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pandas as pd
import requests

from src.config import load_city_config
from src.data._http import REDACTED, ApiClientError, get_json_with_retry, redact_secrets
from src.data.aqicn import (
    AqicnClient,
    aggregate_aqicn_ground_truth,
    extract_station_metadata,
    haversine_km,
    parse_station_reading,
)
from src.data.openmeteo import OpenMeteoClient, parse_hourly_series
from src.data.openweather import OpenWeatherClient, parse_air_pollution, parse_current_weather

FIXTURES = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("slug", "ow_w_file", "ow_aq_file", "om_w_file", "om_aq_file"),
    [
        (
            "delhi",
            "delhi_openweather_current_weather.json",
            "delhi_openweather_air_pollution.json",
            "delhi_openmeteo_weather.json",
            "delhi_openmeteo_air_quality.json",
        ),
        (
            "karachi",
            "openweather_current_weather.json",
            "openweather_air_pollution.json",
            "openmeteo_weather.json",
            "openmeteo_air_quality.json",
        ),
    ],
)
def test_parsers_work_for_both_cities(
    slug: str,
    ow_w_file: str,
    ow_aq_file: str,
    om_w_file: str,
    om_aq_file: str,
) -> None:
    cfg = load_city_config(slug)
    ow_w = parse_current_weather(_load_fixture(ow_w_file))
    assert str(ow_w["timestamp"].tz) == "UTC"
    assert ow_w["temperature_c"] is not None

    ow_aq = parse_air_pollution(_load_fixture(ow_aq_file))
    assert not ow_aq.empty
    assert str(ow_aq["timestamp"].dt.tz) == "UTC"

    om_w = parse_hourly_series(_load_fixture(om_w_file))
    assert len(om_w) == 4
    assert str(om_w["timestamp"].dt.tz) == "UTC"

    om_aq = parse_hourly_series(_load_fixture(om_aq_file))
    assert len(om_aq) == 4
    assert str(om_aq["timestamp"].dt.tz) == "UTC"
    assert "us_aqi" in om_aq.columns
    assert cfg.slug == slug


def test_parse_delhi_and_karachi_aqicn_fixtures_and_time_iso_rule() -> None:
    d_raw = _load_fixture("delhi_aqicn_10111.json")
    d_cfg = load_city_config("delhi")
    d_meta = extract_station_metadata(d_raw, target_lat=d_cfg.lat, target_lon=d_cfg.lon)
    assert d_meta.idx == 10111
    assert d_meta.distance_km is not None and d_meta.distance_km < 10.0
    for pol in ("pm25", "pm10", "o3", "no2", "so2", "co"):
        assert pol in d_meta.reported_iaqi_keys

    k_raw = _load_fixture("aqicn_11790.json")
    k_cfg = load_city_config("karachi")
    k_meta = extract_station_metadata(k_raw, target_lat=k_cfg.lat, target_lon=k_cfg.lon)
    assert k_meta.idx == 11790
    k_reading = parse_station_reading(k_raw)
    # Regression test: WAQI `time.v` encodes local +05:00 wall clock as UTC (16:00Z).
    # `time.iso` is "2025-03-04T16:00:00+05:00" == 11:00:00Z.
    assert k_reading["observed_at_utc"] == k_meta.observed_at_utc
    assert k_reading["observed_at_utc"].hour == 11

    with pytest.raises(ValueError):
        AqicnClient("tok", station_id="delhi")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AqicnClient("tok", station_id=0)


def test_aqicn_median_ground_truth_and_outlier_filter() -> None:
    now = datetime(2026, 12, 30, 6, 0, tzinfo=timezone.utc)
    fresh_ts = pd.Timestamp("2026-12-30T05:30:00Z")
    stale_ts = pd.Timestamp("2026-12-29T18:00:00Z")  # 12h old (> 6h)

    readings = [
        {"station_idx": 10111, "station_name": "A", "observed_at_utc": fresh_ts, "aqicn_aqi": 200.0, "aqicn_iaqi_pm25": 200.0},
        {"station_idx": 2554, "station_name": "B", "observed_at_utc": fresh_ts, "aqicn_aqi": 205.0, "aqicn_iaqi_pm25": 205.0},
        {"station_idx": 10705, "station_name": "C", "observed_at_utc": fresh_ts, "aqicn_aqi": 210.0, "aqicn_iaqi_pm25": 210.0},
        {"station_idx": 10124, "station_name": "D_OUTLIER", "observed_at_utc": fresh_ts, "aqicn_aqi": 10.0, "aqicn_iaqi_pm25": 10.0},
        {"station_idx": 99999, "station_name": "E_STALE", "observed_at_utc": stale_ts, "aqicn_aqi": 450.0, "aqicn_iaqi_pm25": 450.0},
    ]
    gt = aggregate_aqicn_ground_truth(
        readings,
        now_utc=now,
        max_age_hours=6.0,
        min_required_pollutants=("pm25",),
        outlier_mad_multiplier=3.5,
        outlier_min_abs_diff=50.0,
    )
    assert gt.station_count_total == 5
    assert gt.station_count_fresh == 4
    assert gt.outlier_station_ids == (10124,)
    assert gt.station_count_used == 3
    assert gt.median_aqi == 205.0


def test_haversine_km_zero_and_known_distance() -> None:
    assert haversine_km(28.6139, 77.2090, 28.6139, 77.2090) == pytest.approx(0.0, abs=1e-9)
    dist = haversine_km(24.8607, 67.0011, 24.8415, 67.0091)
    assert 2.0 < dist < 2.6


def test_aqicn_client_uses_pinned_station_url() -> None:
    captured: dict = {}
    session = MagicMock()

    def fake_get(url, params=None, timeout=15.0):  # noqa: ANN001
        captured["url"] = url
        captured["params"] = params
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = _load_fixture("delhi_aqicn_10111.json")
        return resp

    session.get.side_effect = fake_get
    client = AqicnClient("secret-tok", station_id=10111, session=session)
    client.fetch_station_feed()
    assert captured["url"] == "https://api.waqi.info/feed/@10111/"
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
        resp.json.return_value = _load_fixture("delhi_openmeteo_weather.json")
        return resp

    session.get.side_effect = fake_get
    om = OpenMeteoClient(session=session)
    om.fetch_forecast_weather(28.6139, 77.2090)
    assert "precipitation_probability" not in captured["params"]["hourly"]
    assert captured["params"]["timezone"] == "UTC"


def test_openweather_client_rejects_inverted_history_dates() -> None:
    ow = OpenWeatherClient("dummy-key")
    with pytest.raises(ValueError):
        ow.fetch_historical_air_pollution(28.6139, 77.2090, 200, 100)
