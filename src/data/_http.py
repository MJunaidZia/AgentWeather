"""Shared HTTP utilities with exponential backoff retries and secret redaction."""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Mapping
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

REDACTED = "***REDACTED***"
DEFAULT_TIMEOUT_SEC = 15.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ApiClientError(RuntimeError):
    """Raised when an external weather or air-quality API call fails."""


def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Mask raw and URL-encoded secret values inside text or exception messages."""
    sanitized = text
    candidates: list[str] = []
    for secret in secrets:
        if not secret:
            continue
        cleaned = secret.strip()
        if not cleaned:
            continue
        candidates.append(cleaned)
        encoded = quote(cleaned, safe="")
        if encoded != cleaned:
            candidates.append(encoded)

    # Replace longest first so substrings cannot leave partial secret fragments.
    for token in sorted(set(candidates), key=len, reverse=True):
        sanitized = sanitized.replace(token, REDACTED)
    return sanitized


def get_json_with_retry(
    url: str,
    params: Mapping[str, Any] | None = None,
    *,
    secrets: Iterable[str | None] = (),
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    retry_statuses: frozenset[int] = RETRYABLE_STATUS_CODES,
    session: requests.Session | None = None,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Execute an HTTP GET returning JSON with bounded exponential backoff retries.

    Never retries non-transient client errors (e.g., 400, 401, 403, 404) and always
    redacts secret values from logs and raised exceptions.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    http = session if session is not None else requests
    last_error: str = "unknown error"

    for attempt in range(max_retries + 1):
        try:
            response = http.get(url, params=dict(params) if params else None, timeout=timeout)
            status = getattr(response, "status_code", 200)
            if status in retry_statuses:
                last_error = f"HTTP {status} from {url}"
                if attempt < max_retries:
                    delay = backoff_factor * (2**attempt)
                    logger.warning(
                        "Transient %s (attempt %d/%d); retrying in %.2fs",
                        redact_secrets(last_error, secrets),
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    sleep_fn(delay)
                    continue
                response.raise_for_status()

            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ApiClientError(f"Expected JSON object from {url}, got {type(payload).__name__}.")
            return payload
        except ApiClientError:
            raise
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            if attempt < max_retries:
                delay = backoff_factor * (2**attempt)
                logger.warning(
                    "Network error on %s (attempt %d/%d): %s; retrying in %.2fs",
                    url,
                    attempt + 1,
                    max_retries + 1,
                    last_error,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise ApiClientError(f"GET {url} failed after {max_retries + 1} attempts: {last_error}") from None
        except requests.HTTPError as exc:
            safe = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            raise ApiClientError(f"GET {url} failed: {safe}") from None
        except ValueError as exc:
            safe = redact_secrets(f"Invalid JSON ({exc})", secrets)
            raise ApiClientError(f"GET {url} returned invalid JSON: {safe}") from None
        except Exception as exc:  # noqa: BLE001 - sanitize unexpected transport errors
            safe = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            raise ApiClientError(f"GET {url} failed: {safe}") from None

    raise ApiClientError(f"GET {url} failed after {max_retries + 1} attempts: {redact_secrets(last_error, secrets)}")
