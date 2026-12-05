"""Zero-leakage Conformalized Quantile Regression (CQR) for WN-C ensembles."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConformalConfig:
    """Configuration for CQR ensemble recalibration."""

    alpha: float = 0.10  # Target miscoverage rate (0.10 -> 90% coverage)
    n_splits: int = 5
    random_state: int = 42
    min_calib_samples: int = 10


def _peak_intensity_bin(peak_vmax_kt: float) -> int:
    """Map storm peak 1-min sustained wind (kt) to stratification bins.

    Bins align with NIO/Saffir-Simpson intensity regimes:
      0: Depression / Tropical Storm (< 64 kt)
      1: Category 1-2 equivalent (64 - 95 kt)
      2: Major / Very Severe+ (>= 96 kt)
    """
    if peak_vmax_kt < 64.0:
        return 0
    if peak_vmax_kt < 96.0:
        return 1
    return 2


def aggregate_ensemble_quantiles(
    ensembles_df: pd.DataFrame,
    alpha: float = 0.10,
) -> pd.DataFrame:
    """Collapse M-member WN-C ensembles into empirical prediction intervals.

    Args:
        ensembles_df: Per-member Parquet DataFrame with
            ['storm_id', 'init_time_utc', 'lead_hr', 'member_id', 'vmax_1min_kt'].
        alpha: Miscoverage level; extracts [alpha/2, 1 - alpha/2] quantiles.

    Returns:
        Aggregated DataFrame with ['q_lo_raw', 'q_hi_raw', 'ens_mean',
        'ens_std', 'n_members'].
    """
    q_lo_level = alpha / 2.0
    q_hi_level = 1.0 - (alpha / 2.0)

    grouped = ensembles_df.groupby(
        ["storm_id", "init_time_utc", "lead_hr"], as_index=False
    )["vmax_1min_kt"].agg(
        q_lo_raw=lambda s: float(np.quantile(s, q_lo_level)),
        q_hi_raw=lambda s: float(np.quantile(s, q_hi_level)),
        ens_mean="mean",
        ens_std="std",
        n_members="count",
    )
    return grouped


def fit_cqr_adjustment(
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    alpha: float,
) -> float:
    """Compute finite-sample CQR quantile Q_{1-alpha} on calibration residuals.

    Conformity score: E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i)).
    Positive E_i means y_i fell outside the raw ensemble interval; negative E_i
    means y_i fell inside (allowing CQR to tighten over-dispersed intervals).
    """
    n = len(y_true)
    if n == 0:
        raise ValueError("Calibration fold is empty.")

    scores = np.maximum(q_lo - y_true, y_true - q_hi)
    q_level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def run_stratified_group_cqr(
    eval_df: pd.DataFrame,
    config: ConformalConfig = ConformalConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run storm-grouped StratifiedGroupKFold CQR recalibration per lead time.

    Args:
        eval_df: Joined DataFrame from `aggregate_ensemble_quantiles` +
            `tag_forecast_ri_regimes`, containing ['storm_id', 'init_time_utc',
            'lead_hr', 'q_lo_raw', 'q_hi_raw', 'y_true_vmax_kt', 'is_ri_in_window'].
        config: ConformalConfig instance.

    Returns:
        Tuple of:
          - oof_df: Out-of-fold predictions with recalibrated bounds
            ['q_lo_cal', 'q_hi_cal', 'cqr_delta_kt', 'covered_raw', 'covered_cal'].
          - summary_df: Aggregated coverage & width metrics split by lead_hr
            and RI regime (All, RI, Non-RI).
    """
    df = eval_df.dropna(subset=["y_true_vmax_kt", "q_lo_raw", "q_hi_raw"]).copy()
    df = df.reset_index(drop=True)

    # Stratify at storm level by peak observed intensity
    storm_peaks = df.groupby("storm_id")["y_true_vmax_kt"].transform("max")
    strat_labels = storm_peaks.map(_peak_intensity_bin).to_numpy()
    groups = df["storm_id"].to_numpy()

    unique_storms = df["storm_id"].nunique()
    if unique_storms < config.n_splits:
        raise ValueError(
            f"Need at least {config.n_splits} unique storms for CV, got {unique_storms}."
        )

    sgkf = StratifiedGroupKFold(
        n_splits=config.n_splits,
        shuffle=True,
        random_state=config.random_state,
    )

    oof_frames: list[pd.DataFrame] = []

    for fold_idx, (cal_idx, test_idx) in enumerate(sgkf.split(df, strat_labels, groups)):
        cal_df = df.iloc[cal_idx]
        test_df = df.iloc[test_idx].copy()

        # Hard zero-leakage assertion
        overlap = set(cal_df["storm_id"]).intersection(set(test_df["storm_id"]))
        if overlap:
            raise RuntimeError(f"Data leakage detected in fold {fold_idx}: {overlap}")

        # Fit CQR adjustment separately per lead_hr (error variance grows with lead time)
        lead_deltas: dict[int, float] = {}
        global_delta = fit_cqr_adjustment(
            cal_df["y_true_vmax_kt"].to_numpy(),
            cal_df["q_lo_raw"].to_numpy(),
            cal_df["q_hi_raw"].to_numpy(),
            config.alpha,
        )

        for lead_hr, lead_cal in cal_df.groupby("lead_hr"):
            if len(lead_cal) >= config.min_calib_samples:
                lead_deltas[int(lead_hr)] = fit_cqr_adjustment(
                    lead_cal["y_true_vmax_kt"].to_numpy(),
                    lead_cal["q_lo_raw"].to_numpy(),
                    lead_cal["q_hi_raw"].to_numpy(),
                    config.alpha,
                )
            else:
                lead_deltas[int(lead_hr)] = global_delta

        test_df["fold"] = fold_idx
        test_df["cqr_delta_kt"] = test_df["lead_hr"].map(lead_deltas).fillna(global_delta)
        test_df["q_lo_cal"] = np.maximum(0.0, test_df["q_lo_raw"] - test_df["cqr_delta_kt"])
        test_df["q_hi_cal"] = test_df["q_hi_raw"] + test_df["cqr_delta_kt"]

        test_df["covered_raw"] = (
            (test_df["y_true_vmax_kt"] >= test_df["q_lo_raw"])
            & (test_df["y_true_vmax_kt"] <= test_df["q_hi_raw"])
        )
        test_df["covered_cal"] = (
            (test_df["y_true_vmax_kt"] >= test_df["q_lo_cal"])
            & (test_df["y_true_vmax_kt"] <= test_df["q_hi_cal"])
        )
        test_df["width_raw_kt"] = test_df["q_hi_raw"] - test_df["q_lo_raw"]
        test_df["width_cal_kt"] = test_df["q_hi_cal"] - test_df["q_lo_cal"]

        oof_frames.append(test_df)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    summary_df = summarize_calibration_metrics(oof_df, target_coverage=1.0 - config.alpha)
    return oof_df, summary_df


def summarize_calibration_metrics(
    oof_df: pd.DataFrame,
    target_coverage: float = 0.90,
) -> pd.DataFrame:
    """Compute raw vs. recalibrated coverage, calibration error, and sharpness."""
    records: list[dict] = []

    regimes = {
        "All": oof_df,
        "RI": oof_df[oof_df["is_ri_in_window"]],
        "Non-RI": oof_df[~oof_df["is_ri_in_window"]],
    }

    for regime_name, sub_df in regimes.items():
        if sub_df.empty:
            continue
        for lead_hr, grp in sub_df.groupby("lead_hr"):
            cov_raw = float(grp["covered_raw"].mean())
            cov_cal = float(grp["covered_cal"].mean())
            records.append(
                {
                    "regime": regime_name,
                    "lead_hr": int(lead_hr),
                    "n_samples": len(grp),
                    "n_storms": int(grp["storm_id"].nunique()),
                    "target_coverage": target_coverage,
                    "coverage_raw": cov_raw,
                    "coverage_cal": cov_cal,
                    "calib_err_raw": cov_raw - target_coverage,
                    "calib_err_cal": cov_cal - target_coverage,
                    "width_raw_kt": float(grp["width_raw_kt"].mean()),
                    "width_cal_kt": float(grp["width_cal_kt"].mean()),
                }
            )

    return pd.DataFrame(records).sort_values(["regime", "lead_hr"]).reset_index(drop=True)
