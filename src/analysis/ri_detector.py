"""Rapid Intensification (RI) detection and forecast window tagging."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RIConfig:
    """Configuration for Rapid Intensification detection."""

    threshold_kt: float = 30.0
    window_hours: int = 24


def compute_storm_ri_flags(
    ibtracs_df: pd.DataFrame,
    config: RIConfig = RIConfig(),
) -> pd.DataFrame:
    """Flag Rapid Intensification (RI) events in IBTrACS ground truth.

    An observation at time t is flagged as RI if V_max(t + window_hours) - V_max(t)
    >= threshold_kt (default: >= 30 kt in 24 hours).

    Args:
        ibtracs_df: Standardised IBTrACS DataFrame containing at least
            ['storm_id', 'utc_time', 'vmax_1min_kt'].
        config: RIConfig specifying intensity delta threshold and window.

    Returns:
        DataFrame with added columns ['delta_v_24h_kt', 'is_ri_step'].
    """
    required = {"storm_id", "utc_time", "vmax_1min_kt"}
    missing = required - set(ibtracs_df.columns)
    if missing:
        raise ValueError(f"Missing required IBTrACS columns: {missing}")

    df = ibtracs_df.copy()
    df["utc_time"] = pd.to_datetime(df["utc_time"], utc=True)
    df = df.sort_values(["storm_id", "utc_time"]).reset_index(drop=True)

    # Exact timestamp self-join for t + window_hours (avoids blind .shift() bugs)
    future = df[["storm_id", "utc_time", "vmax_1min_kt"]].copy()
    future["utc_time"] = future["utc_time"] - pd.Timedelta(hours=config.window_hours)
    future = future.rename(columns={"vmax_1min_kt": "vmax_future_kt"})

    merged = df.merge(future, on=["storm_id", "utc_time"], how="left")
    merged["delta_v_24h_kt"] = merged["vmax_future_kt"] - merged["vmax_1min_kt"]
    merged["is_ri_step"] = merged["delta_v_24h_kt"] >= config.threshold_kt
    merged["is_ri_step"] = merged["is_ri_step"].fillna(False)

    ri_storms = merged.loc[merged["is_ri_step"], "storm_id"].nunique()
    logger.info(
        "Flagged %d RI synoptic steps across %d unique storms (threshold=%.1f kt / %dh).",
        int(merged["is_ri_step"].sum()),
        ri_storms,
        config.threshold_kt,
        config.window_hours,
    )
    return merged.drop(columns=["vmax_future_kt"])


def tag_forecast_ri_regimes(
    ensembles_df: pd.DataFrame,
    ri_truth_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach ground-truth intensity and RI regime flags to forecast rows.

    Flags two RI indicators per (storm_id, init_time_utc, lead_hr):
      - `is_ri_at_valid`: Ground truth is undergoing RI at valid_time_utc.
      - `is_ri_in_window`: Ground truth undergoes RI at any point in
        [init_time_utc, valid_time_utc].

    Args:
        ensembles_df: Aggregated or per-member forecast DataFrame containing
            ['storm_id', 'init_time_utc', 'lead_hr'].
        ri_truth_df: Output of `compute_storm_ri_flags`.

    Returns:
        DataFrame joined with ['valid_time_utc', 'y_true_vmax_kt',
        'delta_v_24h_kt', 'is_ri_at_valid', 'is_ri_in_window'].
    """
    df = ensembles_df.copy()
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    df["valid_time_utc"] = df["init_time_utc"] + pd.to_timedelta(df["lead_hr"], unit="h")

    truth = ri_truth_df[
        ["storm_id", "utc_time", "vmax_1min_kt", "delta_v_24h_kt", "is_ri_step"]
    ].rename(
        columns={
            "utc_time": "valid_time_utc",
            "vmax_1min_kt": "y_true_vmax_kt",
            "is_ri_step": "is_ri_at_valid",
        }
    )

    joined = df.merge(truth, on=["storm_id", "valid_time_utc"], how="inner")

    # Pre-index RI timestamps per storm as naive UTC datetime64[ns] for fast window lookup
    ri_times_by_storm: dict[str, np.ndarray] = {
        sid: grp["valid_time_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(
            dtype="datetime64[ns]"
        )
        for sid, grp in truth[truth["is_ri_at_valid"]].groupby("storm_id")
    }

    in_window = np.zeros(len(joined), dtype=bool)
    for idx, row in enumerate(
        joined[["storm_id", "init_time_utc", "valid_time_utc"]].itertuples(index=False)
    ):
        ri_times = ri_times_by_storm.get(row.storm_id)
        if ri_times is not None:
            t_start = np.datetime64(
                row.init_time_utc.tz_convert("UTC").tz_localize(None).to_datetime64(), "ns"
            )
            t_end = np.datetime64(
                row.valid_time_utc.tz_convert("UTC").tz_localize(None).to_datetime64(), "ns"
            )
            in_window[idx] = bool(np.any((ri_times >= t_start) & (ri_times <= t_end)))

    joined["is_ri_in_window"] = in_window
    return joined
