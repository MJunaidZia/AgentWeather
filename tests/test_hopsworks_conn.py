"""Unit tests for centralized Hopsworks connection helper (offline mocks)."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from src.utils.hopsworks_conn import HopsworksConnectionError, connect_hopsworks


def test_connect_hopsworks_sets_local_cert_dir_and_closes_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"logout_calls": 0, "cert_env_inside": None}
    cert_dir = tmp_path / "certs"

    def fake_login(**kwargs):  # noqa: ANN003
        state["cert_env_inside"] = os.environ.get("HOPSWORKS_CERT_DIR")
        assert kwargs["project"] == "demo_proj"
        return types.SimpleNamespace(
            name="demo_proj",
            get_feature_store=lambda: types.SimpleNamespace(name="demo_fs"),
            get_model_registry=lambda: types.SimpleNamespace(name="demo_mr"),
        )

    def fake_logout() -> None:
        state["logout_calls"] += 1

    monkeypatch.setitem(sys.modules, "hopsworks", types.SimpleNamespace(login=fake_login, logout=fake_logout))

    with connect_hopsworks(
        api_key="super-secret-hw-key",
        project_name="demo_proj",
        host="eu-west.cloud.hopsworks.ai",
        cert_dir=cert_dir,
    ) as hw:
        assert hw.project.name == "demo_proj"
        assert hw.feature_store.name == "demo_fs"
        assert cert_dir.is_dir()
        assert state["cert_env_inside"] == str(cert_dir.resolve())

    assert state["logout_calls"] == 1
    assert "HOPSWORKS_CERT_DIR" not in os.environ


def test_connect_hopsworks_closes_on_exception_and_redacts_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "hw-secret-token-xyz"
    state = {"logout_calls": 0}

    def fake_login(**kwargs):  # noqa: ANN003
        raise RuntimeError(f"Login failed with key {secret}")

    def fake_logout() -> None:
        state["logout_calls"] += 1

    monkeypatch.setitem(sys.modules, "hopsworks", types.SimpleNamespace(login=fake_login, logout=fake_logout))

    with pytest.raises(HopsworksConnectionError) as exc_info:
        with connect_hopsworks(api_key=secret, project_name="demo_proj", cert_dir=tmp_path / "certs"):
            pass

    assert secret not in str(exc_info.value)
    assert "***REDACTED***" in str(exc_info.value)
    assert state["logout_calls"] == 1


def test_connect_hopsworks_missing_env_raises() -> None:
    with pytest.raises(HopsworksConnectionError, match="HOPSWORKS_API_KEY"):
        with connect_hopsworks(env={}):
            pass
