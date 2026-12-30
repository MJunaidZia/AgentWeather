"""Unit tests for Phase 0 connectivity check script."""

from __future__ import annotations

import types
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from scripts import check_connectivity as cc
from src.config import load_city_config


def test_redact_secrets_masks_raw_and_url_encoded_tokens() -> None:
    secret = "sk_secret+123/abc"
    raw_msg = f"Failed GET https://api.example.com?token={secret}&encoded=sk_secret%2B123%2Fabc"
    cleaned = cc.redact_secrets(raw_msg, [secret])

    assert secret not in cleaned
    assert "sk_secret%2B123%2Fabc" not in cleaned
    assert cleaned.count(cc.REDACTED) == 2


def test_is_placeholder_detects_missing_and_template_values() -> None:
    assert cc.is_placeholder(None) is True
    assert cc.is_placeholder("") is True
    assert cc.is_placeholder("   ") is True
    assert cc.is_placeholder("your_openweather_api_key_here") is True
    assert cc.is_placeholder("real-api-key-98765") is False


def test_http_error_never_leaks_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "super-secret-openweather-key"

    def fake_get(*args, **kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError(f"401 Client Error for url: https://api.openweathermap.org/data/2.5/weather?appid={secret}")

    monkeypatch.setattr(cc.requests, "get", fake_get)
    result = cc.check_openweather_weather("28.6139", "77.2090", secret)

    assert result.status == "FAIL"
    assert secret not in result.detail
    assert cc.REDACTED in result.detail


def test_aqicn_invalid_token_returns_fail_without_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "secret-aqicn-token"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"status": "error", "data": f"Invalid key {secret}"}

    monkeypatch.setattr(cc.requests, "get", lambda *a, **kw: mock_resp)
    result = cc.check_aqicn("28.6139", "77.2090", secret, station_id=10111)

    assert result.status == "FAIL"
    assert secret not in result.detail
    assert cc.REDACTED in result.detail


def test_all_checks_pass_with_mocked_services(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, params=None, timeout=10):  # noqa: ANN001
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        if "openweathermap.org/data/2.5/weather" in url:
            resp.json.return_value = {"name": "Delhi"}
        elif "openweathermap.org/data/2.5/air_pollution" in url:
            resp.json.return_value = {"list": [{"main": {"aqi": 4}}]}
        elif "waqi.info" in url:
            assert "/feed/@10111/" in url
            fresh_iso = datetime.now(timezone.utc).isoformat()
            resp.json.return_value = {
                "status": "ok",
                "data": {
                    "idx": 10111,
                    "aqi": 180,
                    "city": {"name": "Major Dhyan Chand National Stadium, Delhi"},
                    "time": {"iso": fresh_iso},
                },
            }
        elif "open-meteo.com" in url:
            resp.json.return_value = {"current": {"temperature_2m": 16.5}}
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        return resp

    monkeypatch.setattr(cc.requests, "get", fake_get)

    fake_groq_module = types.SimpleNamespace(
        Groq=lambda **kwargs: types.SimpleNamespace(
            models=types.SimpleNamespace(
                list=lambda: types.SimpleNamespace(data=[{"id": "llama-3.3-70b-versatile"}])
            )
        )
    )
    fake_hopsworks_module = types.SimpleNamespace(
        login=lambda **kwargs: types.SimpleNamespace(
            name="agentweather",
            get_feature_store=lambda: types.SimpleNamespace(name="agentweather_fs"),
            get_model_registry=lambda: types.SimpleNamespace(name="agentweather_mr"),
        ),
        logout=lambda: None,
    )

    monkeypatch.setitem(__import__("sys").modules, "groq", fake_groq_module)
    monkeypatch.setitem(__import__("sys").modules, "hopsworks", fake_hopsworks_module)

    results = cc.run_all_checks(
        env={
            "OPENWEATHER_API_KEY": "real_ow_key",
            "AQICN_API_KEY": "real_aqicn_key",
            "GROQ_API_KEY": "real_groq_key",
            "HOPSWORKS_API_KEY": "real_hw_key",
            "HOPSWORKS_PROJECT": "agentweather",
        },
        city_cfg=load_city_config("delhi"),
    )

    assert len(results) == 6
    assert all(r.status == "PASS" for r in results)


def test_missing_keys_report_missing_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_open_meteo(url: str, params=None, timeout=10):  # noqa: ANN001
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"current": {"uv_index": 0.0}}
        return resp

    monkeypatch.setattr(cc.requests, "get", fake_open_meteo)

    results = cc.run_all_checks(
        env={
            "OPENWEATHER_API_KEY": "your_openweather_api_key_here",
            "AQICN_API_KEY": "",
            "GROQ_API_KEY": "your_groq_api_key_here",
            "HOPSWORKS_API_KEY": "your_hopsworks_api_key_here",
            "HOPSWORKS_PROJECT": "your_hopsworks_project_name_here",
        },
        city_cfg=load_city_config("delhi"),
    )
    by_service = {r.service: r.status for r in results}
    assert by_service["Open-Meteo (Weather + UV)"] == "PASS"
    assert by_service["OpenWeather 2.5 (Weather)"] == "MISSING"
    assert by_service["OpenWeather 2.5 (Air Pollution)"] == "MISSING"
    assert by_service["AQICN (WAQI @10111)"] == "MISSING"
    assert by_service["Groq LLM API"] == "MISSING"
    assert by_service["Hopsworks (FS + MR)"] == "MISSING"


def test_aqicn_stale_station_fails_and_prints_age(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "status": "ok",
        "data": {
            "idx": 11790,
            "aqi": 161,
            "city": {"name": "Karachi US Consulate, Pakistan"},
            "time": {"iso": "2025-03-04T16:00:00+05:00", "v": 1741104000},
        },
    }
    monkeypatch.setattr(cc.requests, "get", lambda *a, **kw: mock_resp)
    fixed_now = datetime(2025, 3, 4, 20, 0, tzinfo=timezone.utc)  # 9h after 11:00Z
    result = cc.check_aqicn("24.8607", "67.0011", "tok", station_id=11790, now_utc=fixed_now)
    assert result.status == "FAIL"
    assert "idx=11790" in result.detail
    assert "age=9.0h" in result.detail
    assert "STALE" in result.detail
