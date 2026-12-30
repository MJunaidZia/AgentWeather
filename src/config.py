"""Strict, typed YAML configuration loader for AgentWeather cities and runtime settings.

Fails loudly on any missing or unknown key so typos never silently fall back to wrong
coordinates, station IDs, or quality thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"

_SETTINGS_KEYS = frozenset({"active_city", "live_write_hours"})
_CITY_TOP_KEYS = frozenset({"city", "aqicn", "data_history", "quality"})
_CITY_META_KEYS = frozenset({"name", "slug", "country", "lat", "lon", "display_timezone"})
_AQICN_KEYS = frozenset(
    {
        "primary_station_id",
        "backup_station_ids",
        "max_age_hours",
        "min_required_pollutants",
        "outlier_mad_multiplier",
        "outlier_min_abs_diff",
    }
)
_HISTORY_KEYS = frozenset({"openmeteo_aq_start_date", "openmeteo_hist_fc_start_date"})
_QUALITY_KEYS = frozenset({"range_bounds", "max_hourly_delta", "min_stale_hours"})


class ConfigError(ValueError):
    """Raised when configuration YAML is missing, malformed, or violates the strict schema."""


@dataclass(frozen=True)
class CityIdentity:
    name: str
    slug: str
    country: str
    lat: float
    lon: float
    display_timezone: str

    @property
    def tzinfo(self) -> ZoneInfo:
        return ZoneInfo(self.display_timezone)


@dataclass(frozen=True)
class AqicnConfig:
    primary_station_id: int
    backup_station_ids: tuple[int, ...]
    max_age_hours: float
    min_required_pollutants: tuple[str, ...]
    outlier_mad_multiplier: float
    outlier_min_abs_diff: float

    @property
    def all_station_ids(self) -> tuple[int, ...]:
        """Primary station followed by unique backup station IDs."""
        seen: list[int] = [self.primary_station_id]
        for sid in self.backup_station_ids:
            if sid not in seen:
                seen.append(sid)
        return tuple(seen)


@dataclass(frozen=True)
class DataHistoryConfig:
    openmeteo_aq_start_date: str
    openmeteo_hist_fc_start_date: str


@dataclass(frozen=True)
class QualityConfig:
    range_bounds: dict[str, tuple[float, float]]
    max_hourly_delta: dict[str, float]
    min_stale_hours: int


@dataclass(frozen=True)
class CityConfig:
    city: CityIdentity
    aqicn: AqicnConfig
    data_history: DataHistoryConfig
    quality: QualityConfig

    # Convenience aliases for concise caller code.
    @property
    def name(self) -> str:
        return self.city.name

    @property
    def slug(self) -> str:
        return self.city.slug

    @property
    def lat(self) -> float:
        return self.city.lat

    @property
    def lon(self) -> float:
        return self.city.lon

    @property
    def display_timezone(self) -> str:
        return self.city.display_timezone


def _load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ConfigError(f"Expected YAML mapping at top level of {path}, got {type(data).__name__}.")
    return data


def _require_exact_keys(mapping: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    actual = set(mapping.keys())
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        parts: list[str] = []
        if missing:
            parts.append(f"missing={missing}")
        if unknown:
            parts.append(f"unknown={unknown}")
        raise ConfigError(f"Invalid keys in {context}: {', '.join(parts)}.")


def _as_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context} must be an integer, got {value!r}.")
    return value


def _as_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context} must be numeric, got {value!r}.")
    return float(value)


def _as_str(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty string, got {value!r}.")
    return value.strip()


def load_settings(config_dir: Path = DEFAULT_CONFIG_DIR) -> dict[str, Any]:
    """Load and validate `config/settings.yaml`."""
    settings_path = config_dir / "settings.yaml"
    data = _load_yaml_mapping(settings_path)
    _require_exact_keys(data, _SETTINGS_KEYS, str(settings_path))
    active = _as_str(data["active_city"], "settings.active_city").lower()
    live_write_hours = _as_int(data["live_write_hours"], "settings.live_write_hours")
    if live_write_hours < 1 or live_write_hours > 168:
        raise ConfigError(f"settings.live_write_hours must be in [1, 168], got {live_write_hours}.")
    return {"active_city": active, "live_write_hours": live_write_hours}


def load_active_city_slug(config_dir: Path = DEFAULT_CONFIG_DIR) -> str:
    """Read `active_city` from `config/settings.yaml`."""
    return str(load_settings(config_dir)["active_city"])


def load_live_write_hours(config_dir: Path = DEFAULT_CONFIG_DIR) -> int:
    """Read `live_write_hours` from `config/settings.yaml`."""
    return int(load_settings(config_dir)["live_write_hours"])


def load_city_config(city_slug: str | None = None, *, config_dir: Path = DEFAULT_CONFIG_DIR) -> CityConfig:
    """Load and strictly validate a city YAML file (defaults to `settings.yaml:active_city`)."""
    slug = (city_slug or load_active_city_slug(config_dir)).strip().lower()
    city_path = config_dir / "cities" / f"{slug}.yaml"
    raw = _load_yaml_mapping(city_path)
    _require_exact_keys(raw, _CITY_TOP_KEYS, str(city_path))

    # city identity
    c_raw = raw["city"]
    if not isinstance(c_raw, Mapping):
        raise ConfigError(f"{city_path}: 'city' must be a mapping.")
    _require_exact_keys(c_raw, _CITY_META_KEYS, f"{city_path}:city")
    tz_name = _as_str(c_raw["display_timezone"], "city.display_timezone")
    try:
        ZoneInfo(tz_name)
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"Invalid IANA timezone '{tz_name}': {exc}") from None

    identity = CityIdentity(
        name=_as_str(c_raw["name"], "city.name"),
        slug=_as_str(c_raw["slug"], "city.slug").lower(),
        country=_as_str(c_raw["country"], "city.country"),
        lat=_as_float(c_raw["lat"], "city.lat"),
        lon=_as_float(c_raw["lon"], "city.lon"),
        display_timezone=tz_name,
    )
    if identity.slug != slug:
        raise ConfigError(f"{city_path}: city.slug '{identity.slug}' does not match filename '{slug}.yaml'.")
    if not (-90.0 <= identity.lat <= 90.0) or not (-180.0 <= identity.lon <= 180.0):
        raise ConfigError(f"{city_path}: invalid lat/lon ({identity.lat}, {identity.lon}).")

    # aqicn
    a_raw = raw["aqicn"]
    if not isinstance(a_raw, Mapping):
        raise ConfigError(f"{city_path}: 'aqicn' must be a mapping.")
    _require_exact_keys(a_raw, _AQICN_KEYS, f"{city_path}:aqicn")
    primary_id = _as_int(a_raw["primary_station_id"], "aqicn.primary_station_id")
    if primary_id <= 0:
        raise ConfigError("aqicn.primary_station_id must be positive.")
    backups_raw = a_raw["backup_station_ids"]
    if not isinstance(backups_raw, list):
        raise ConfigError("aqicn.backup_station_ids must be a list of integers.")
    backup_ids = tuple(_as_int(x, "aqicn.backup_station_ids[]") for x in backups_raw)
    if any(b <= 0 for b in backup_ids):
        raise ConfigError("All aqicn.backup_station_ids must be positive integers.")
    min_pol_raw = a_raw["min_required_pollutants"]
    if not isinstance(min_pol_raw, list) or not min_pol_raw:
        raise ConfigError("aqicn.min_required_pollutants must be a non-empty list of strings.")
    min_pol = tuple(_as_str(x, "aqicn.min_required_pollutants[]").lower() for x in min_pol_raw)
    max_age = _as_float(a_raw["max_age_hours"], "aqicn.max_age_hours")
    if max_age <= 0:
        raise ConfigError("aqicn.max_age_hours must be > 0.")

    aqicn_cfg = AqicnConfig(
        primary_station_id=primary_id,
        backup_station_ids=backup_ids,
        max_age_hours=max_age,
        min_required_pollutants=min_pol,
        outlier_mad_multiplier=_as_float(a_raw["outlier_mad_multiplier"], "aqicn.outlier_mad_multiplier"),
        outlier_min_abs_diff=_as_float(a_raw["outlier_min_abs_diff"], "aqicn.outlier_min_abs_diff"),
    )

    # data_history
    h_raw = raw["data_history"]
    if not isinstance(h_raw, Mapping):
        raise ConfigError(f"{city_path}: 'data_history' must be a mapping.")
    _require_exact_keys(h_raw, _HISTORY_KEYS, f"{city_path}:data_history")
    history_cfg = DataHistoryConfig(
        openmeteo_aq_start_date=_as_str(h_raw["openmeteo_aq_start_date"], "data_history.openmeteo_aq_start_date"),
        openmeteo_hist_fc_start_date=_as_str(
            h_raw["openmeteo_hist_fc_start_date"], "data_history.openmeteo_hist_fc_start_date"
        ),
    )

    # quality
    q_raw = raw["quality"]
    if not isinstance(q_raw, Mapping):
        raise ConfigError(f"{city_path}: 'quality' must be a mapping.")
    _require_exact_keys(q_raw, _QUALITY_KEYS, f"{city_path}:quality")

    rb_raw = q_raw["range_bounds"]
    if not isinstance(rb_raw, Mapping) or not rb_raw:
        raise ConfigError("quality.range_bounds must be a non-empty mapping.")
    range_bounds: dict[str, tuple[float, float]] = {}
    for k, v in rb_raw.items():
        if not isinstance(v, list) or len(v) != 2:
            raise ConfigError(f"quality.range_bounds.{k} must be a 2-element [min, max] list.")
        lo = _as_float(v[0], f"quality.range_bounds.{k}[0]")
        hi = _as_float(v[1], f"quality.range_bounds.{k}[1]")
        if lo >= hi:
            raise ConfigError(f"quality.range_bounds.{k}: min ({lo}) must be < max ({hi}).")
        range_bounds[str(k)] = (lo, hi)

    md_raw = q_raw["max_hourly_delta"]
    if not isinstance(md_raw, Mapping) or not md_raw:
        raise ConfigError("quality.max_hourly_delta must be a non-empty mapping.")
    max_delta: dict[str, float] = {}
    for k, v in md_raw.items():
        d = _as_float(v, f"quality.max_hourly_delta.{k}")
        if d <= 0:
            raise ConfigError(f"quality.max_hourly_delta.{k} must be > 0.")
        max_delta[str(k)] = d

    min_stale = _as_int(q_raw["min_stale_hours"], "quality.min_stale_hours")
    if min_stale < 2:
        raise ConfigError("quality.min_stale_hours must be >= 2.")

    quality_cfg = QualityConfig(
        range_bounds=range_bounds,
        max_hourly_delta=max_delta,
        min_stale_hours=min_stale,
    )

    return CityConfig(city=identity, aqicn=aqicn_cfg, data_history=history_cfg, quality=quality_cfg)
