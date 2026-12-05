"""End-to-end integration test covering Phases 1 through 5 of the benchmark."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from src.analysis.conformal_recal import (
    ConformalConfig,
    aggregate_ensemble_quantiles,
    run_stratified_group_cqr,
)
from src.analysis.ood_diagnostics import (
    OODConfig,
    build_sensor_feature_table,
    evaluate_cross_sensor_drift,
)
from src.analysis.ri_detector import (
    RIConfig,
    compute_storm_ri_flags,
    tag_forecast_ri_regimes,
)
from src.viz.report_plots import (
    plot_ood_sensor_drift,
    plot_reliability_diagram,
    plot_ri_coverage_and_sharpness,
)


def _generate_synthetic_crop(
    rng: np.random.Generator,
    bias_k: float = 0.0,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    """Create a 100x100 storm-centric IR brightness temperature crop (180-310 K)."""
    yy, xx = np.ogrid[:100, :100]
    radius = np.sqrt((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    crop = 200.0 + 85.0 * (1.0 - np.exp(-((radius / 22.0) ** 2))) + rng.normal(0.0, 5.0, (100, 100))
    if blur_sigma > 0.0:
        crop = gaussian_filter(crop, sigma=blur_sigma)
    return np.clip(crop + bias_k, 180.0, 310.0)


def test_full_pipeline_phase1_to_phase5(tmp_path: Path) -> None:
    """Verify the entire Phase 1 -> Phase 5 workflow and artefact contracts."""
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # PHASE 1: Data Standardisation (IBTrACS 3-min -> 1-min & UTC snap)
    # ------------------------------------------------------------------
    truth_rows: list[dict] = []
    base_time = pd.Timestamp("2023-05-08T00:00:00Z")
    n_storms = 20
    n_steps = 8

    for s_idx in range(n_storms):
        sid = f"2023{120 + s_idx:03d}N08091"
        regime = s_idx % 3
        base_v_3min = {0: 35.0, 1: 55.0, 2: 75.0}[regime]
        is_ri = regime == 2

        for k in range(n_steps):
            utc_t = base_time + pd.Timedelta(hours=6 * k)
            v_3min = base_v_3min + (8.5 * k if is_ri else 2.0 * k)
            v_1min = v_3min / 0.88  # WMO 3-min to 1-min conversion
            truth_rows.append(
                {
                    "storm_id": sid,
                    "storm_name": f"STORM_{s_idx}",
                    "utc_time": utc_t,
                    "lat": 12.0 + 0.5 * k,
                    "lon": 88.0 - 0.3 * k,
                    "vmax_1min_kt": v_1min,
                    "mslp_hpa": 1005.0 - 0.6 * v_1min,
                    "wind_source": "IMD_3MIN_CONVERTED",
                }
            )

    ibtracs_df = pd.DataFrame(truth_rows)
    assert (ibtracs_df["utc_time"].dt.hour.isin([0, 6, 12, 18])).all()
    assert ibtracs_df["vmax_1min_kt"].notna().all()

    # ------------------------------------------------------------------
    # PHASE 2: WeatherNext Cyclones Mini Ensemble Output Contract
    # ------------------------------------------------------------------
    ens_rows: list[dict] = []
    n_members = 25
    lead_hours = (24, 48)

    for sid, grp in ibtracs_df.groupby("storm_id"):
        grp = grp.sort_values("utc_time").reset_index(drop=True)
        for init_idx in range(len(grp)):
            init_t = grp.loc[init_idx, "utc_time"]
            for lead_hr in lead_hours:
                valid_idx = init_idx + (lead_hr // 6)
                if valid_idx >= len(grp):
                    continue
                y_true = float(grp.loc[valid_idx, "vmax_1min_kt"])
                true_std = 6.0 + 0.1 * lead_hr
                mean_pred = max(15.0, y_true + rng.normal(0.0, true_std))
                members = np.maximum(5.0, rng.normal(mean_pred, 0.3 * true_std, size=n_members))
                for m_idx, val in enumerate(members):
                    ens_rows.append(
                        {
                            "storm_id": sid,
                            "init_time_utc": init_t,
                            "lead_hr": lead_hr,
                            "member_id": m_idx,
                            "lat": float(grp.loc[valid_idx, "lat"]),
                            "lon": float(grp.loc[valid_idx, "lon"]),
                            "vmax_1min_kt": float(val),
                            "mslp_hpa": float(grp.loc[valid_idx, "mslp_hpa"]),
                            "model_version": "weathernext_cyclones_mini",
                        }
                    )

    wnc_df = pd.DataFrame(ens_rows)
    expected_wnc_cols = {
        "storm_id",
        "init_time_utc",
        "lead_hr",
        "member_id",
        "lat",
        "lon",
        "vmax_1min_kt",
        "mslp_hpa",
        "model_version",
    }
    assert expected_wnc_cols.issubset(wnc_df.columns)
    assert wnc_df["vmax_1min_kt"].notna().all()

    # ------------------------------------------------------------------
    # PHASE 3 & 4: RI Detection, Zero-Leakage CQR & Cross-Sensor OOD
    # ------------------------------------------------------------------
    # Strict framework isolation check (in clean subprocess so pytest collection order never interferes)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.analysis.ri_detector, src.analysis.conformal_recal, "
            "src.analysis.ood_diagnostics, src.viz.report_plots; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )

    ri_truth = compute_storm_ri_flags(ibtracs_df, RIConfig(threshold_kt=30.0, window_hours=24))
    quantiles_df = aggregate_ensemble_quantiles(wnc_df, alpha=0.10)
    eval_df = tag_forecast_ri_regimes(quantiles_df, ri_truth)

    oof_df, summary_df = run_stratified_group_cqr(
        eval_df, ConformalConfig(alpha=0.10, n_splits=5, random_state=42)
    )

    # Zero storm_id leakage & coverage recovery
    assert (oof_df.groupby("storm_id")["fold"].nunique() == 1).all()
    assert float(oof_df["covered_cal"].mean()) > float(oof_df["covered_raw"].mean())
    assert {"All", "RI", "Non-RI"}.issubset(set(summary_df["regime"]))

    # Cross-sensor OOD (INSAT-3D vs shifted SatWeave)
    insat_crops = {f"S|t{i:02d}": _generate_synthetic_crop(rng) for i in range(16)}
    satweave_crops = {
        f"S|t{i:02d}": _generate_synthetic_crop(rng, bias_k=7.5, blur_sigma=1.4)
        for i in range(16)
    }
    ood_cfg = OODConfig(mmd_permutations=100, random_state=42)
    insat_feats = build_sensor_feature_table(insat_crops, "insat3d", ood_cfg)
    satweave_feats = build_sensor_feature_table(satweave_crops, "satweave", ood_cfg)

    mmd_summary, drift_df, ood_scores_df = evaluate_cross_sensor_drift(
        insat_feats, satweave_feats, ood_cfg
    )
    assert mmd_summary["p_value"] < 0.05

    # ------------------------------------------------------------------
    # PHASE 5: Publication Figures & Demo Bundle (< 25 MB) Packaging
    # ------------------------------------------------------------------
    fig_dir = tmp_path / "figures"
    bundle_dir = tmp_path / "data" / "demo_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    reliability_df = pd.DataFrame(
        {
            "nominal_coverage": [0.50, 0.70, 0.80, 0.90],
            "empirical_raw": [0.35, 0.50, 0.58, float(oof_df["covered_raw"].mean())],
            "empirical_cal": [0.51, 0.71, 0.81, float(oof_df["covered_cal"].mean())],
        }
    )

    fig_paths = (
        plot_reliability_diagram(reliability_df, fig_dir / "reliability_diagram")
        + plot_ri_coverage_and_sharpness(summary_df, fig_dir / "ri_coverage_sharpness")
        + plot_ood_sensor_drift(drift_df, ood_scores_df, mmd_summary, fig_dir / "ood_sensor_drift")
    )
    for path in fig_paths:
        assert path.exists() and path.stat().st_size > 0

    # Export demo bundle Parquets and enforce < 25 MB cap
    ibtracs_df.to_parquet(bundle_dir / "nio_ibtracs_truth.parquet", index=False)
    wnc_df.to_parquet(bundle_dir / "wnc_mini_ensembles_sample.parquet", index=False)
    pd.concat([insat_feats, satweave_feats], ignore_index=True).to_parquet(
        bundle_dir / "ir_feature_tables.parquet", index=False
    )

    total_bytes = sum(p.stat().st_size for p in bundle_dir.glob("*.parquet"))
    assert 0 < total_bytes < 25 * 1024 * 1024, f"Bundle exceeded 25 MB: {total_bytes} bytes"
