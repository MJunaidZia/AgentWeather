"""Multi-horizon target construction (t+1..t+24) and purged time-based splits.

Design decision — targets computed AT READ TIME (not stored in a separate FG):
- Storing 24 horizons × 9 targets = 216 shifted columns would bloat Feature Store width,
  duplicate data already present in `features_hourly`, and risk schema churn if horizons
  or the rain threshold (`> 0.1 mm`) change.
- Computing `y_<metric>_t+<h>` deterministically at read time from `features_hourly`
  keeps zero future values inside the Feature Store while guaranteeing exact alignment.

Why the 24-hour purge gap between splits?
1. A training row at `t` holds future targets up to `t+24`.
2. Without a 24h gap, training targets near the split boundary overlap validation inputs.
3. Dropping the last 24h before each split boundary eliminates all target-horizon leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils.hopsworks_conn import normalize_hopsworks_utc_timestamps

HORIZONS_24H: tuple[int, ...] = tuple(range(1, 25))
DEFAULT_TARGET_METRICS: tuple[str, ...] = (
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_occurrence",
    "relative_humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_dir_sin",
    "wind_dir_cos",
)
RAIN_THRESHOLD_MM = 0.1
FV_NAME = "features_hourly_v1_fv"
FV_VERSION = 1


@dataclass(frozen=True)
class TimeSplitResult:
    """Chronological train / validation / test split with 24h purge gaps."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    forecast_only: pd.DataFrame
    train_end_utc: pd.Timestamp
    val_start_utc: pd.Timestamp
    val_end_utc: pd.Timestamp
    test_start_utc: pd.Timestamp


def build_horizon_targets(
    df: pd.DataFrame,
    *,
    metrics: Sequence[str] = DEFAULT_TARGET_METRICS,
    horizons: Sequence[int] = HORIZONS_24H,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Attach shifted `y_<metric>_t+<h>` target columns and `forecast_only` flag.

    Does not mutate `df`. Verifies rows are sorted ascending by UTC `timestamp`.
    """
    if df.empty:
        return df.copy()
    if "timestamp" not in df.columns:
        raise ValueError("df must contain a 'timestamp' column.")

    out = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

    if "rain_occurrence" not in out.columns and "precipitation_mm" in out.columns:
        p = pd.to_numeric(out["precipitation_mm"], errors="coerce")
        out["rain_occurrence"] = np.where(p.isna(), np.nan, (p > rain_threshold_mm).astype(float))

    target_cols: dict[str, pd.Series] = {}
    for metric in metrics:
        if metric not in out.columns:
            raise ValueError(f"Missing target source column '{metric}'.")
        base = pd.to_numeric(out[metric], errors="coerce").astype(float)
        for h in horizons:
            if h < 1:
                raise ValueError(f"Horizon must be >= 1, got {h}.")
            # Shift(-h) places value observed at t+h onto row t (strictly future target).
            target_cols[f"y_{metric}_t+{h}"] = base.shift(-h)

    targets_df = pd.DataFrame(target_cols, index=out.index)
    # Mark newest rows lacking ANY complete horizon target as `forecast_only`.
    out["forecast_only"] = targets_df.isna().any(axis=1)
    return pd.concat([out, targets_df], axis=1)


def time_based_split_with_purge(
    df_with_targets: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_hours: int = 24,
) -> TimeSplitResult:
    """Split chronologically into train / val / test with a `purge_hours` gap at each boundary.

    Rows with `forecast_only=True` are isolated into `forecast_only` (never in train/val/test).
    """
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("Invalid split fractions.")
    if purge_hours < 0:
        raise ValueError("purge_hours must be >= 0.")

    work = df_with_targets.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    if "forecast_only" in work.columns:
        forecast_only = work[work["forecast_only"]].reset_index(drop=True)
        usable = work[~work["forecast_only"]].reset_index(drop=True)
    else:
        forecast_only = work.iloc[0:0].copy()
        usable = work

    n = len(usable)
    if n < 2 * purge_hours + 3:
        raise ValueError(f"Not enough usable rows ({n}) for purge_hours={purge_hours}.")

    raw_train_end = int(n * train_frac)
    raw_val_end = int(n * (train_frac + val_frac))

    train_end_ts = pd.Timestamp(usable.loc[raw_train_end - 1, "timestamp"])
    val_start_ts = train_end_ts + pd.Timedelta(hours=purge_hours + 1)

    train_df = usable[usable["timestamp"] <= train_end_ts].reset_index(drop=True)
    val_candidates = usable[usable["timestamp"] >= val_start_ts]

    val_end_ts = pd.Timestamp(usable.loc[raw_val_end - 1, "timestamp"])
    if val_end_ts < val_start_ts:
        raise ValueError("Validation window collapsed after purge gap.")
    test_start_ts = val_end_ts + pd.Timedelta(hours=purge_hours + 1)

    val_df = val_candidates[val_candidates["timestamp"] <= val_end_ts].reset_index(drop=True)
    test_df = usable[usable["timestamp"] >= test_start_ts].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of train/val/test splits is empty after purge gap.")

    return TimeSplitResult(
        train=train_df,
        val=val_df,
        test=test_df,
        forecast_only=forecast_only,
        train_end_utc=train_end_ts,
        val_start_utc=val_start_ts,
        val_end_utc=val_end_ts,
        test_start_utc=test_start_ts,
    )


def get_or_create_features_view(fs: Any, *, name: str = FV_NAME, version: int = FV_VERSION) -> Any:
    """Create or fetch a Hopsworks Feature View over `features_hourly` v1."""
    fg = fs.get_feature_group("features_hourly", version=1)
    query = fg.select_all()
    return fs.get_or_create_feature_view(
        name=name,
        version=version,
        query=query,
        description="Feature view over features_hourly v1 (targets shifted at read time).",
    )


def load_train_val_test_from_fv(
    fs: Any,
    *,
    city_slug: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_hours: int = 24,
) -> TimeSplitResult:
    """Read `features_hourly` via Feature View, build t+1..t+24 targets, and return purged splits."""
    fv = get_or_create_features_view(fs)
    df = fv.get_batch_data()
    df = normalize_hopsworks_utc_timestamps(df, ("timestamp", "ingested_at"))
    df = df[df["city"] == city_slug].sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    with_targets = build_horizon_targets(df)
    return time_based_split_with_purge(
        with_targets, train_frac=train_frac, val_frac=val_frac, purge_hours=purge_hours
    )
