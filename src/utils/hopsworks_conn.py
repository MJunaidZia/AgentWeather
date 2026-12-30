"""Single centralized Hopsworks Serverless connection helper.

Rules enforced:
- Works identically on Windows 11 locally, Linux, and GitHub Actions CI.
- Isolates Hopsworks TLS certificates inside a project-local gitignored folder
  (`.hopsworks_certs/`) instead of polluting user home directories.
- Always closes the connection cleanly on context exit (even on exception).
- Never logs or prints API key values.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from src.data._http import redact_secrets

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "eu-west.cloud.hopsworks.ai"
DEFAULT_CERT_DIR = REPO_ROOT / ".hopsworks_certs"


class HopsworksConnectionError(RuntimeError):
    """Raised when Hopsworks login or handle acquisition fails."""


@dataclass(frozen=True)
class HopsworksSession:
    """Active handles for a single Hopsworks project connection."""

    project: Any
    feature_store: Any
    model_registry: Any
    cert_dir: Path


def normalize_hopsworks_utc_timestamps(df: Any, columns: tuple[str, ...] | list[str]) -> Any:
    """Normalize timestamp columns returned by Hopsworks reads to tz-aware UTC.

    Hopsworks offline/online readers may return tz-naive UTC datetime64 values or
    mixed precision across backends. Handle it in this single helper everywhere.
    """
    import pandas as pd

    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        series = pd.to_datetime(out[col], errors="coerce")
        if series.dt.tz is None:
            out[col] = series.dt.tz_localize("UTC")
        else:
            out[col] = series.dt.tz_convert("UTC")
    return out


def _prepare_cert_dir(cert_dir: Path) -> Path:
    """Ensure the project-local certificate directory exists and configure Hopsworks env."""
    resolved = cert_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    # Hopsworks client reads these env vars cross-platform when initializing mTLS certs.
    os.environ["HOPSWORKS_CERT_DIR"] = str(resolved)
    return resolved


def _safe_logout(hopsworks_module: Any) -> None:
    """Close Hopsworks client session without masking an original exception."""
    try:
        logout_fn = getattr(hopsworks_module, "logout", None)
        if callable(logout_fn):
            logout_fn()
    except Exception as exc:  # noqa: BLE001 - best-effort cleanup
        logger.debug("Hopsworks logout raised non-fatal error: %s", type(exc).__name__)


@contextmanager
def connect_hopsworks(
    *,
    api_key: str | None = None,
    project_name: str | None = None,
    host: str | None = None,
    cert_dir: Path = DEFAULT_CERT_DIR,
    env: dict[str, str] | None = None,
) -> Iterator[HopsworksSession]:
    """Open a managed Hopsworks Serverless connection and always close it on exit."""
    source = env if env is not None else os.environ
    key = (api_key if api_key is not None else source.get("HOPSWORKS_API_KEY", "")).strip()
    proj = (project_name if project_name is not None else source.get("HOPSWORKS_PROJECT", "")).strip()
    target_host = (host if host is not None else source.get("HOPSWORKS_HOST", DEFAULT_HOST)).strip() or DEFAULT_HOST

    if not key:
        raise HopsworksConnectionError("HOPSWORKS_API_KEY is missing.")
    if not proj:
        raise HopsworksConnectionError("HOPSWORKS_PROJECT is missing.")

    prev_cert_env = os.environ.get("HOPSWORKS_CERT_DIR")
    local_certs = _prepare_cert_dir(cert_dir)
    hopsworks_mod: Any = None
    try:
        import hopsworks  # imported lazily so offline modules/tests never require it

        hopsworks_mod = hopsworks
        project = hopsworks.login(
            api_key_value=key,
            project=proj,
            host=target_host,
        )
        fs = project.get_feature_store()
        mr = project.get_model_registry()
        session = HopsworksSession(
            project=project,
            feature_store=fs,
            model_registry=mr,
            cert_dir=local_certs,
        )
    except Exception as exc:  # noqa: BLE001
        if hopsworks_mod is not None:
            _safe_logout(hopsworks_mod)
        safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}", (key,))
        raise HopsworksConnectionError(f"Failed to connect to Hopsworks project '{proj}': {safe_msg}") from None

    try:
        yield session
    finally:
        if hopsworks_mod is not None:
            _safe_logout(hopsworks_mod)
        if prev_cert_env is None:
            os.environ.pop("HOPSWORKS_CERT_DIR", None)
        else:
            os.environ["HOPSWORKS_CERT_DIR"] = prev_cert_env
