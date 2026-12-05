"""Synoptic UTC alignment and zero-leakage storm-grouped cross-validation."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Iterator, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.ibtracs_loader import (
    IBTRACS_SCHEMA_COLUMNS,
    WIND_SOURCE_IMD,
    WIND_SOURCE_JTWC,
    load_storm_configs,
    standardize_ibtracs_dataframe,
)
from src.data.satweave_gcs import create_synthetic_satweave_dataset, extract_storm_crop

logger = logging.getLogger(__name__)

SYNOPTIC_HOURS_UTC: Final[tuple[int, ...]] = (0, 6, 12, 18)
INTENSITY_BINS_KT: Final[list[float]] = [0.0, 34.0, 64.0, 83.0, 96.0, 113.0, 137.0, float("inf")]


def _to_utc_timestamp(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    """Parse timestamp and normalize to UTC."""
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


def is_synoptic_utc(ts: pd.Timestamp | datetime | str) -> bool:
    """Return True iff timestamp falls exactly on 00, 06, 12, or 18 UTC."""
    utc = _to_utc_timestamp(ts)
    return (
        utc.hour in SYNOPTIC_HOURS_UTC
        and utc.minute == 0
        and utc.second == 0
        and utc.microsecond == 0
        and utc.nanosecond == 0
    )


def snap_to_synoptic_utc(
    ts: pd.Timestamp | datetime | str,
    max_offset_minutes: int | None = None,
) -> pd.Timestamp:
    """Snap a timestamp to the nearest 6-hourly synoptic cycle (00/06/12/18 UTC).

    If `max_offset_minutes` is specified and the timestamp is farther than that
    tolerance from a synoptic cycle, raises ValueError.
    """
    utc = _to_utc_timestamp(ts)
    snapped = utc.round("6h")
    if max_offset_minutes is not None:
        offset = abs(utc - snapped)
        if offset > timedelta(minutes=max_offset_minutes):
            raise ValueError(
                f"Timestamp {utc.isoformat()} is {offset} away from nearest synoptic cycle "
                f"{snapped.isoformat()}, exceeding tolerance of {max_offset_minutes} min"
            )
    return snapped


def snap_dataframe_to_synoptic(
    df: pd.DataFrame,
    time_col: str = "utc_time",
    mode: Literal["snap", "reject"] = "snap",
    max_offset_minutes: int | None = None,
) -> pd.DataFrame:
    """Align a track DataFrame to 6-hourly synoptic UTC cycles.

    - mode="snap": snaps timestamps (within `max_offset_minutes` if set; rows outside
      tolerance are dropped if `max_offset_minutes` is set, or all snapped if None) and
      deduplicates `(storm_id, utc_time)` keeping the observation closest to synoptic time.
    - mode="reject": retains only observations that already lie exactly on 00/06/12/18 UTC.
    """
    if time_col not in df.columns:
        raise KeyError(f"Column '{time_col}' not found in DataFrame")
    if df.empty:
        return df.copy()

    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True)

    if mode == "reject":
        mask = out[time_col].map(is_synoptic_utc)
        dropped = int((~mask).sum())
        if dropped > 0:
            logger.info("Rejected %d non-synoptic rows outside 00/06/12/18 UTC", dropped)
        return out.loc[mask].reset_index(drop=True)

    if mode != "snap":
        raise ValueError(f"Unsupported mode '{mode}'; expected 'snap' or 'reject'")

    snapped = out[time_col].dt.round("6h")
    offset = (out[time_col] - snapped).abs()

    if max_offset_minutes is not None:
        within_tol = offset <= pd.Timedelta(minutes=max_offset_minutes)
        out = out.loc[within_tol].copy()
        snapped = snapped.loc[within_tol]
        offset = offset.loc[within_tol]

    out["_synoptic_offset"] = offset
    out[time_col] = snapped

    if "storm_id" in out.columns:
        out = (
            out.sort_values(["storm_id", time_col, "_synoptic_offset"])
            .drop_duplicates(subset=["storm_id", time_col], keep="first")
            .drop(columns=["_synoptic_offset"])
            .reset_index(drop=True)
        )
    else:
        out = out.drop(columns=["_synoptic_offset"]).reset_index(drop=True)

    logger.info("Aligned DataFrame to %d synoptic 6-hourly records", len(out))
    return out


def _categorize_peak_wind(peak_winds: pd.Series) -> np.ndarray:
    """Bin storm peak vmax_1min_kt into Saffir-Simpson / cyclone intensity categories."""
    categories = np.full(len(peak_winds), -1, dtype=np.int64)
    valid_mask = peak_winds.notna().to_numpy()
    if valid_mask.any():
        binned = pd.cut(
            peak_winds.loc[valid_mask],
            bins=INTENSITY_BINS_KT,
            labels=False,
            right=False,
            include_lowest=True,
        )
        categories[valid_mask] = binned.fillna(-1).to_numpy(dtype=np.int64)
    return categories


def create_storm_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    storm_id_col: str = "storm_id",
    wind_col: str = "vmax_1min_kt",
) -> pd.DataFrame:
    """Assign zero-leakage cross-validation folds grouped by storm_id.

    Uses StratifiedGroupKFold grouped strictly by `storm_id` and stratified by
    each storm's peak `vmax_1min_kt` intensity category.
    """
    if storm_id_col not in df.columns:
        raise KeyError(f"Missing required group column '{storm_id_col}'")
    if wind_col not in df.columns:
        raise KeyError(f"Missing required stratification column '{wind_col}'")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    n_unique_storms = int(df[storm_id_col].nunique())
    if n_unique_storms < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} storm folds with only {n_unique_storms} unique storms"
        )

    out = df.copy().reset_index(drop=True)
    peak_wind_per_row = out.groupby(storm_id_col)[wind_col].transform("max")
    y_strat = _categorize_peak_wind(peak_wind_per_row)
    groups = out[storm_id_col].astype(str).to_numpy()

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    folds = np.full(len(out), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(splitter.split(out, y_strat, groups=groups)):
        folds[val_idx] = fold_idx

    if (folds < 0).any():
        raise RuntimeError("Failed to assign all rows to a cross-validation fold")

    out["fold"] = folds

    # Enforce zero-leakage invariant explicitly
    for fold_idx in range(n_splits):
        train_storms = set(out.loc[out["fold"] != fold_idx, storm_id_col])
        val_storms = set(out.loc[out["fold"] == fold_idx, storm_id_col])
        overlap = train_storms & val_storms
        if overlap:
            raise AssertionError(f"Data leakage detected in fold {fold_idx}: {overlap}")

    logger.info(
        "Created %d zero-leakage storm folds across %d rows (%d unique storms)",
        n_splits,
        len(out),
        n_unique_storms,
    )
    return out


def iter_storm_folds(
    folded_df: pd.DataFrame,
    fold_col: str = "fold",
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield (fold_idx, train_df, val_df) from a fold-annotated DataFrame."""
    if fold_col not in folded_df.columns:
        raise KeyError(f"Missing fold column '{fold_col}'")
    for fold_idx in sorted(folded_df[fold_col].unique()):
        train_df = folded_df.loc[folded_df[fold_col] != fold_idx].reset_index(drop=True)
        val_df = folded_df.loc[folded_df[fold_col] == fold_idx].reset_index(drop=True)
        yield int(fold_idx), train_df, val_df


def run_smoke_pipeline(config_path: Path) -> None:
    """Execute Phase 1 NIO smoke check on Mocha & Biparjoy using synthetic fixtures."""
    storms = load_storm_configs(config_path)
    smoke_rows: list[dict[str, object]] = []
    for idx, storm in enumerate(storms):
        base_lat = 13.0 + idx * 4.0
        base_lon = 88.0 - idx * 20.0
        for step in range(3):
            ts = storm.start_utc + pd.Timedelta(hours=6 * step)
            smoke_rows.append(
                {
                    "SID": storm.ibtracs_sid,
                    "NAME": storm.name,
                    "BASIN": storm.basin,
                    "ISO_TIME": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "LAT": base_lat + step * 0.5,
                    "LON": base_lon + step * 0.2,
                    "USA_WIND": 65.0 + step * 15.0 if idx == 0 else np.nan,
                    "NEWDELHI_WIND": 55.0 + step * 12.0,
                    "USA_PRES": 970.0 - step * 10.0,
                }
            )

    raw_df = pd.DataFrame(smoke_rows)
    std_df = standardize_ibtracs_dataframe(raw_df, basin="NI")
    aligned_df = snap_dataframe_to_synoptic(std_df, mode="snap")

    assert list(aligned_df.columns) == IBTRACS_SCHEMA_COLUMNS
    assert WIND_SOURCE_JTWC in set(aligned_df["wind_source"])
    assert WIND_SOURCE_IMD in set(aligned_df["wind_source"])

    sample_times = [
        ts.tz_convert("UTC").tz_localize(None).strftime("%Y-%m-%dT%H:%M:%S")
        for ts in aligned_df["utc_time"]
    ]
    ds = create_synthetic_satweave_dataset(times=sorted(set(sample_times)))
    first = aligned_df.iloc[0]
    crop = extract_storm_crop(
        ds,
        center_lat=float(first["lat"]),
        center_lon=float(first["lon"]),
        timestamp_utc=first["utc_time"],
    )
    folded = create_storm_folds(aligned_df, n_splits=2)
    logger.info(
        "Smoke check passed: storms=%d, crop_shape=%s, folds=%s",
        folded["storm_id"].nunique(),
        crop.shape,
        sorted(folded["fold"].unique().tolist()),
    )


def main() -> None:
    """CLI entrypoint for synoptic alignment and Phase 1 smoke test."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="NIO synoptic cyclone aligner")
    parser.add_argument("--config", type=Path, default=Path("configs/nio_storms.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Run Phase 1 offline smoke test")
    args = parser.parse_args()

    if args.smoke:
        run_smoke_pipeline(args.config)


if __name__ == "__main__":
    main()
