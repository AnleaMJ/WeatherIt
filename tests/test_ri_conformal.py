"""Unit tests for RI detection, forecast RI regime tagging, and CQR recalibration."""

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


def test_compute_storm_ri_flags_exact_timestamp_lookup_with_gap() -> None:
    """Verify 24h RI detection uses exact timestamp join rather than row shift."""
    # Gap at 2023-05-11 12:00 UTC: naive .shift(-4) would mismatch 24h window!
    df = pd.DataFrame(
        {
            "storm_id": ["2023131N11088"] * 5,
            "utc_time": [
                "2023-05-11T00:00:00Z",
                "2023-05-11T06:00:00Z",
                # Missing 12:00 UTC
                "2023-05-11T18:00:00Z",
                "2023-05-12T00:00:00Z",
                "2023-05-12T06:00:00Z",
            ],
            "vmax_1min_kt": [45.0, 55.0, 75.0, 95.0, 100.0],
        }
    )

    flagged = compute_storm_ri_flags(df, RIConfig(threshold_kt=30.0, window_hours=24))
    # 00Z -> next day 00Z: 95 - 45 = 50 kt (RI)
    assert flagged.loc[0, "delta_v_24h_kt"] == pytest.approx(50.0)
    assert bool(flagged.loc[0, "is_ri_step"]) is True
    # 06Z -> next day 06Z: 100 - 55 = 45 kt (RI)
    assert flagged.loc[1, "delta_v_24h_kt"] == pytest.approx(45.0)
    assert bool(flagged.loc[1, "is_ri_step"]) is True
    # Last 3 timestamps lack t+24h -> NaN delta, False flag
    assert np.isnan(flagged.loc[2, "delta_v_24h_kt"])
    assert bool(flagged.loc[2, "is_ri_step"]) is False


def test_tag_forecast_ri_regimes_valid_and_window() -> None:
    """Verify is_ri_at_valid and is_ri_in_window across [init_time_utc, valid_time_utc]."""
    truth_raw = pd.DataFrame(
        {
            "storm_id": ["S_RI"] * 5,
            "utc_time": [
                "2023-05-11T00:00:00Z",
                "2023-05-11T06:00:00Z",
                "2023-05-11T12:00:00Z",
                "2023-05-12T00:00:00Z",
                "2023-05-12T12:00:00Z",
            ],
            "vmax_1min_kt": [40.0, 50.0, 60.0, 80.0, 85.0],  # 00Z->00Z is +40 kt (RI at 00Z only)
        }
    )
    ri_truth = compute_storm_ri_flags(truth_raw)

    forecasts = pd.DataFrame(
        {
            "storm_id": ["S_RI", "S_RI"],
            "init_time_utc": ["2023-05-11T00:00:00Z", "2023-05-11T12:00:00Z"],
            "lead_hr": [24, 24],
        }
    )
    tagged = tag_forecast_ri_regimes(forecasts, ri_truth)
    assert len(tagged) == 2

    # First forecast: init=05-11 00Z (RI step), valid=05-12 00Z (not RI step)
    row0 = tagged.iloc[0]
    assert bool(row0["is_ri_at_valid"]) is False
    assert bool(row0["is_ri_in_window"]) is True

    # Second forecast: init=05-11 12Z, valid=05-12 12Z (no RI in [12Z, +24h])
    row1 = tagged.iloc[1]
    assert bool(row1["is_ri_at_valid"]) is False
    assert bool(row1["is_ri_in_window"]) is False


def test_cqr_pipeline_zero_leakage_and_coverage_recovery() -> None:
    """Verify ensemble aggregation, CQR calibration, zero storm overlap, and isolation."""
    rng = np.random.default_rng(123)

    # Fit sanity check: under-dispersed -> positive delta; over-dispersed -> negative delta
    y_outside = np.array([110.0, 120.0, 100.0, 130.0, 90.0])
    q_lo = np.array([98.0, 108.0, 88.0, 118.0, 78.0])
    q_hi = np.array([102.0, 112.0, 92.0, 122.0, 82.0])
    assert fit_cqr_adjustment(y_outside, q_lo, q_hi, alpha=0.10) > 0.0

    y_inside = np.array([100.0, 110.0, 90.0, 120.0, 80.0])
    q_lo_wide = np.array([50.0, 60.0, 40.0, 70.0, 30.0])
    q_hi_wide = np.array([150.0, 160.0, 140.0, 170.0, 130.0])
    assert fit_cqr_adjustment(y_inside, q_lo_wide, q_hi_wide, alpha=0.10) < 0.0

    with pytest.raises(ValueError, match="empty"):
        fit_cqr_adjustment(np.array([]), np.array([]), np.array([]), alpha=0.10)

    # Synthetic 15-storm benchmark across intensity regimes & RI/Non-RI
    truth_rows: list[dict[str, object]] = []
    ens_rows: list[dict[str, object]] = []
    peak_winds = [45, 55, 60, 70, 80, 90, 100, 115, 130, 50, 75, 85, 105, 125, 140]

    for s_idx, peak in enumerate(peak_winds):
        sid = f"2023{100 + s_idx}N10080"
        t0 = pd.Timestamp("2023-05-01T00:00:00Z")
        is_ri_storm = peak >= 100
        v0 = float(peak - 35.0) if is_ri_storm else float(peak - 10.0)
        v24 = float(peak)
        v48 = float(peak - 5.0)

        for hr, v in ((0, v0), (24, v24), (48, v48)):
            truth_rows.append(
                {"storm_id": sid, "utc_time": t0 + pd.Timedelta(hours=hr), "vmax_1min_kt": v}
            )

        for lead_hr, v_true in ((24, v24), (48, v48)):
            # Deliberately under-dispersed raw ensemble (+/- 3 kt around biased mean)
            for m_id in range(16):
                pred = v_true + rng.normal(loc=0.0, scale=2.0) + rng.normal(loc=0.0, scale=1.0)
                # Shift true value away from raw spread by adding systematic residual noise
                ens_rows.append(
                    {
                        "storm_id": sid,
                        "init_time_utc": t0,
                        "lead_hr": lead_hr,
                        "member_id": m_id,
                        "vmax_1min_kt": pred,
                    }
                )
            # Perturb truth slightly outside narrow raw ensemble to test CQR widening
            truth_rows[-2 if lead_hr == 24 else -1]["vmax_1min_kt"] = (
                v_true + rng.normal(loc=0.0, scale=8.0)
            )

    ri_truth = compute_storm_ri_flags(pd.DataFrame(truth_rows))
    agg_df = aggregate_ensemble_quantiles(pd.DataFrame(ens_rows), alpha=0.10)
    eval_df = tag_forecast_ri_regimes(agg_df, ri_truth)

    cfg = ConformalConfig(alpha=0.10, n_splits=5, random_state=42, min_calib_samples=5)
    oof_df, summary_df = run_stratified_group_cqr(eval_df, cfg)

    assert len(oof_df) == len(eval_df)
    for fold_idx in range(cfg.n_splits):
        cal_storms = set(oof_df.loc[oof_df["fold"] != fold_idx, "storm_id"])
        test_storms = set(oof_df.loc[oof_df["fold"] == fold_idx, "storm_id"])
        assert cal_storms.isdisjoint(test_storms)

    all_rows = summary_df[summary_df["regime"] == "All"]
    assert not all_rows.empty
    assert (all_rows["coverage_cal"] >= all_rows["coverage_raw"]).all()
    assert "RI" in set(summary_df["regime"])
    assert "Non-RI" in set(summary_df["regime"])

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.analysis.ri_detector, src.analysis.conformal_recal; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )
