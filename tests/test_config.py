"""Tests for strict multi-city YAML configuration loader (`src/config.py`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import ConfigError, load_active_city_slug, load_city_config
from src.data.solar import convert_utc_to_local


def test_active_city_is_delhi() -> None:
    assert load_active_city_slug() == "delhi"
    cfg = load_city_config()
    assert cfg.name == "Delhi"
    assert cfg.display_timezone == "Asia/Kolkata"
    assert cfg.aqicn.primary_station_id == 10111
    assert cfg.aqicn.all_station_ids == (10111, 2554, 10705, 10124)
    assert cfg.aqicn.max_age_hours == 6.0


@pytest.mark.parametrize(
    ("slug", "expected_tz", "expected_offset_min", "expected_primary"),
    [
        ("delhi", "Asia/Kolkata", 330, 10111),
        ("karachi", "Asia/Karachi", 300, 11790),
    ],
)
def test_city_configs_and_local_timezone_offsets(
    slug: str,
    expected_tz: str,
    expected_offset_min: int,
    expected_primary: int,
) -> None:
    cfg = load_city_config(slug)
    assert cfg.display_timezone == expected_tz
    assert cfg.aqicn.primary_station_id == expected_primary

    utc_ts = pd.Series([pd.Timestamp("2026-12-30T00:00:00Z")])
    local_ts = convert_utc_to_local(utc_ts, cfg.display_timezone)
    offset_min = int(local_ts.iloc[0].utcoffset().total_seconds() // 60)
    assert offset_min == expected_offset_min


def test_unknown_and_missing_keys_fail_loudly(tmp_path: Path) -> None:
    (tmp_path / "cities").mkdir()
    (tmp_path / "settings.yaml").write_text("active_city: delhi\nextra_key: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown"):
        load_active_city_slug(tmp_path)

    (tmp_path / "settings.yaml").write_text("active_city: fake\n", encoding="utf-8")
    (tmp_path / "cities" / "fake.yaml").write_text("city:\n  name: Fake\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        load_city_config("fake", config_dir=tmp_path)
