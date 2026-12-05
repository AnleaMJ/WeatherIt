"""Unit tests for ri_detector.py and conformal_recal.py."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.analysis.conformal_recal import (
    ConformalConfig,
    aggregate_ensemble_quantiles,
    fit_cqr_adjustment,
    run_stratified_group_cqr,
)
from src.analysis.ri_detector import (
    RIConfig,
    compute_storm_ri_flags,
    tag_forecast_ri_regimes,
)


def _make_synthetic_dataset(
    n_storms: int = 25,
    n_steps_per_storm: int = 8,
    n_members: int = 30,
    lead_hours: tuple[int, ...] = (24, 48, 72),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic IBTrACS ground truth and under-dispersed WN-C ensembles."""
    rng = np.random.default_rng(seed)
    truth_rows: list[dict] = []
    ens_rows: list[dict] = []

    base_time = pd.Timestamp("2023-05-01T00:00:00Z")

    for s_idx in range(n_storms):
        storm_id = f"2023{100 + s_idx:03d}N10085"
        # Spread storms across 3 intensity regimes for StratifiedGroupKFold
        regime = s_idx % 3
        base_v = {0: 35.0, 1: 60.0, 2: 80.0}[regime]
        is_ri_storm = regime == 2

        times = [base_time + pd.Timedelta(hours=6 * k) for k in range(n_steps_per_storm)]
        v_profile: list[float] = []
        for k in range(n_steps_per_storm):
            if is_ri_storm and 1 <= k <= 5:
                # +9 kt per 6h -> +36 kt over 24h (triggers >= 30 kt RI)
                v_val = base_v + 9.0 * (k - 1)
            else:
                v_val = base_v + 2.0 * k
            v_profile.append(v_val)
            truth_rows.append(
                {
                    "storm_id": storm_id,
                    "utc_time": times[k],
                    "vmax_1min_kt": v_val,
                }
            )

        # Build under-dispersed ensembles (true error std > ensemble spread)
        for init_idx in range(n_steps_per_storm):
            init_t = times[init_idx]
            for lead_hr in lead_hours:
                valid_idx = init_idx + (lead_hr // 6)
                if valid_idx >= n_steps_per_storm:
                    continue
                y_true = v_profile[valid_idx]
                true_err_std = 6.0 + 0.12 * lead_hr
                forecast_mean = max(15.0, y_true + rng.normal(0.0, true_err_std))
                # Deliberately narrow ensemble spread (~30% of true error std)
                ens_spread = 0.30 * true_err_std
                members = np.maximum(
                    5.0, rng.normal(forecast_mean, ens_spread, size=n_members)
                )
                for m_idx, m_val in enumerate(members):
                    ens_rows.append(
                        {
                            "storm_id": storm_id,
                            "init_time_utc": init_t,
                            "lead_hr": lead_hr,
                            "member_id": m_idx,
                            "vmax_1min_kt": float(m_val),
                        }
                    )

    return pd.DataFrame(truth_rows), pd.DataFrame(ens_rows)


def test_framework_isolation() -> None:
    """Analysis modules must never import JAX or PyTorch."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.analysis.ri_detector, src.analysis.conformal_recal; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_ri_detector_handles_missing_synoptic_steps() -> None:
    """Exact timestamp join must not miscompute delta_v_24h across missing 6h gaps."""
    df = pd.DataFrame(
        {
            "storm_id": ["S1"] * 4,
            "utc_time": [
                "2023-05-10T00:00:00Z",
                "2023-05-10T06:00:00Z",
                # 12:00 and 18:00 UTC intentionally missing
                "2023-05-11T00:00:00Z",  # Exactly +24h from 00:00 (+35 kt -> RI)
                "2023-05-11T12:00:00Z",  # +30h from 06:00 (not +24h -> NaN)
            ],
            "vmax_1min_kt": [45.0, 50.0, 80.0, 95.0],
        }
    )

    out = compute_storm_ri_flags(df, RIConfig(threshold_kt=30.0, window_hours=24))

    assert out.loc[0, "delta_v_24h_kt"] == pytest.approx(35.0)
    assert bool(out.loc[0, "is_ri_step"]) is True

    # Row 1 (06:00 UTC) has no matching +24h record (next day 06:00 UTC is missing)
    assert pd.isna(out.loc[1, "delta_v_24h_kt"])
    assert bool(out.loc[1, "is_ri_step"]) is False


def test_tag_forecast_ri_regimes_window_logic() -> None:
    """is_ri_in_window should trigger even if RI occurred before valid_time_utc."""
    truth_df = pd.DataFrame(
        {
            "storm_id": ["S1"] * 5,
            "utc_time": pd.date_range("2023-05-10T00:00:00Z", periods=5, freq="6h"),
            "vmax_1min_kt": [40.0, 50.0, 60.0, 65.0, 75.0],  # +35 kt from t0 to t4
        }
    )
    ri_truth = compute_storm_ri_flags(truth_df)
    assert bool(ri_truth.loc[0, "is_ri_step"]) is True
    assert bool(ri_truth.loc[4, "is_ri_step"]) is False

    forecasts = pd.DataFrame(
        {
            "storm_id": ["S1"],
            "init_time_utc": [pd.Timestamp("2023-05-10T00:00:00Z")],
            "lead_hr": [24],  # valid at t4 (not RI at valid, but RI started at t0)
        }
    )
    tagged = tag_forecast_ri_regimes(forecasts, ri_truth)
    assert len(tagged) == 1
    assert bool(tagged.loc[0, "is_ri_at_valid"]) is False
    assert bool(tagged.loc[0, "is_ri_in_window"]) is True


def test_fit_cqr_adjustment_finite_sample_bound() -> None:
    """CQR quantile should equal the finite-sample corrected order statistic."""
    y_true = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0])
    # Raw intervals miss every point by exactly 5 kt
    q_lo = y_true + 5.0
    q_hi = y_true + 10.0
    delta = fit_cqr_adjustment(y_true, q_lo, q_hi, alpha=0.10)
    assert delta == pytest.approx(5.0)


def test_stratified_group_cqr_coverage_and_zero_leakage() -> None:
    """Verify zero storm_id overlap across folds and >= (1-alpha) recalibrated coverage."""
    truth_df, ens_df = _make_synthetic_dataset(n_storms=30, n_members=30, seed=42)
    ri_truth = compute_storm_ri_flags(truth_df)
    quantiles_df = aggregate_ensemble_quantiles(ens_df, alpha=0.10)
    eval_df = tag_forecast_ri_regimes(quantiles_df, ri_truth)

    config = ConformalConfig(alpha=0.10, n_splits=5, random_state=42)
    oof_df, summary_df = run_stratified_group_cqr(eval_df, config=config)

    # 1. Zero storm_id leakage: each storm must appear in exactly one OOF test fold
    folds_per_storm = oof_df.groupby("storm_id")["fold"].nunique()
    assert (folds_per_storm == 1).all(), "Storm leaked across multiple CV folds!"

    # 2. Raw ensemble is deliberately under-dispersed (< 0.70 coverage)
    raw_cov = float(oof_df["covered_raw"].mean())
    cal_cov = float(oof_df["covered_cal"].mean())
    assert raw_cov < 0.75, f"Expected under-dispersed raw ensemble, got {raw_cov:.3f}"

    # 3. CQR restores marginal coverage to target (0.90) within finite-sample tolerance
    assert cal_cov >= 0.86, f"CQR failed to restore 90% coverage: got {cal_cov:.3f}"
    assert cal_cov > raw_cov + 0.15

    # 4. Physical non-negativity of recalibrated lower bound
    assert (oof_df["q_lo_cal"] >= 0.0).all()

    # 5. Summary table contains All, RI, and Non-RI regimes
    assert {"All", "RI", "Non-RI"}.issubset(set(summary_df["regime"]))


def test_insufficient_storms_raises_value_error() -> None:
    """CV must fail loudly if fewer unique storms exist than n_splits."""
    truth_df, ens_df = _make_synthetic_dataset(n_storms=3, n_members=10, seed=7)
    ri_truth = compute_storm_ri_flags(truth_df)
    quantiles_df = aggregate_ensemble_quantiles(ens_df, alpha=0.10)
    eval_df = tag_forecast_ri_regimes(quantiles_df, ri_truth)

    with pytest.raises(ValueError, match="unique storms"):
        run_stratified_group_cqr(eval_df, ConformalConfig(alpha=0.10, n_splits=5))
