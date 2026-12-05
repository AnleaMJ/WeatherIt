"""Phase 3 & 4 Verification Gate tests for Cloudie (PyTorch), CQR, OOD, and run_eval."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
import xarray as xr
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
from src.analysis.ri_detector import compute_storm_ri_flags, tag_forecast_ri_regimes
from src.models.cloudie_runner import (
    CLOUDIE_SCHEMA_COLUMNS,
    export_cloudie_parquet,
    load_cloudie_model,
    run_cloudie_inference,
)
from src.pipeline.run_eval import run_evaluation_pipeline


def _write_crop_netcdf(
    path: Path,
    arr: np.ndarray,
    storm_ids: list[str],
    time_vals: np.ndarray,
) -> None:
    ds = xr.Dataset(
        data_vars={"IR_108": (("sample", "y", "x"), arr)},
        coords={
            "sample": np.arange(len(storm_ids)),
            "storm_id": ("sample", np.array(storm_ids, dtype="S32")),
            "utc_time": ("sample", time_vals),
        },
    )
    ds.to_netcdf(path)


def test_framework_isolation_phase34() -> None:
    """Verify cloudie_runner never imports jax and run_eval imports neither jax nor torch."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.models.cloudie_runner; "
            "assert 'torch' in sys.modules and 'jax' not in sys.modules",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.pipeline.run_eval; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_cqr_coverage_and_zero_leakage_15_storms() -> None:
    """Verify CQR achieves coverage >= (1 - alpha) - 0.05 with zero storm_id overlap."""
    rng = np.random.default_rng(2025)
    truth_rows: list[dict[str, object]] = []
    ens_rows: list[dict[str, object]] = []

    peak_winds = [42, 50, 58, 66, 76, 86, 94, 102, 114, 128, 138, 48, 72, 98, 122]
    for s_idx, peak in enumerate(peak_winds):
        sid = f"2023{100 + s_idx}N10080"
        t0 = pd.Timestamp("2023-05-01T00:00:00Z")
        v0 = float(peak - 35.0) if peak >= 98 else float(peak - 12.0)
        v24 = float(peak)
        v48 = float(peak - 6.0)

        for hr, v in ((0, v0), (24, v24), (48, v48)):
            truth_rows.append(
                {
                    "storm_id": sid,
                    "utc_time": t0 + pd.Timedelta(hours=hr),
                    "vmax_1min_kt": v,
                }
            )

        for lead_hr, v_true in ((24, v24), (48, v48)):
            # Perturb truth with realistic error around forecast mean
            noisy_true = max(20.0, v_true + float(rng.normal(0.0, 9.0)))
            truth_rows[-1]["vmax_1min_kt"] = noisy_true
            for m_id in range(15):
                ens_rows.append(
                    {
                        "storm_id": sid,
                        "init_time_utc": t0,
                        "lead_hr": lead_hr,
                        "member_id": m_id,
                        "vmax_1min_kt": max(15.0, v_true + float(rng.normal(0.0, 3.0))),
                    }
                )

    ri_truth = compute_storm_ri_flags(pd.DataFrame(truth_rows))
    alpha = 0.10
    agg_df = aggregate_ensemble_quantiles(pd.DataFrame(ens_rows), alpha=alpha)
    eval_df = tag_forecast_ri_regimes(agg_df, ri_truth)

    cfg = ConformalConfig(alpha=alpha, n_splits=5, random_state=42, min_calib_samples=5)
    oof_df, summary_df = run_stratified_group_cqr(eval_df, cfg)

    for fold_idx in range(cfg.n_splits):
        cal_storms = set(oof_df.loc[oof_df["fold"] != fold_idx, "storm_id"])
        test_storms = set(oof_df.loc[oof_df["fold"] == fold_idx, "storm_id"])
        assert cal_storms.isdisjoint(test_storms)

    overall_cov = float(oof_df["covered_cal"].mean())
    assert overall_cov >= (1.0 - alpha) - 0.05
    assert not summary_df.empty


def test_ood_sensitivity_bias_and_blur_vs_same_distribution() -> None:
    """Verify OOD p < 0.05 under +8K bias + Gaussian blur, and p > 0.05 under null."""
    rng = np.random.default_rng(99)
    n_crops = 14
    insat_crops: dict[str, np.ndarray] = {}
    sat_same_crops: dict[str, np.ndarray] = {}
    sat_shifted_crops: dict[str, np.ndarray] = {}

    for idx in range(n_crops):
        key = f"2023129N08091|2023-05-12T{idx % 4 * 6:02d}:00:00Z|{idx}"
        base_a = np.clip(rng.normal(245.0, 18.0, size=(100, 100)), 185.0, 300.0)
        base_b = np.clip(rng.normal(245.0, 18.0, size=(100, 100)), 185.0, 300.0)
        insat_crops[key] = base_a
        sat_same_crops[key] = base_b
        sat_shifted_crops[key] = np.clip(gaussian_filter(base_a, sigma=1.2) + 8.0, 185.0, 308.0)

    cfg = OODConfig(mmd_permutations=100, random_state=42)
    insat_df = build_sensor_feature_table(insat_crops, "insat3d", cfg)
    same_df = build_sensor_feature_table(sat_same_crops, "satweave", cfg)
    shifted_df = build_sensor_feature_table(sat_shifted_crops, "satweave", cfg)

    mmd_null, _, _ = evaluate_cross_sensor_drift(insat_df, same_df, cfg)
    mmd_shift, _, _ = evaluate_cross_sensor_drift(insat_df, shifted_df, cfg)

    assert mmd_null["p_value"] > 0.05
    assert mmd_shift["p_value"] < 0.05


def test_end_to_end_cloudie_and_run_eval_smoke(tmp_path: Path) -> None:
    """Run Cloudie inference + Phase 4 run_eval orchestrator end-to-end on synthetic data."""
    rng = np.random.default_rng(77)

    # 1. Build 15-storm synthetic IBTrACS + WN-C ensembles + paired INSAT/SatWeave crops
    storm_ids = [f"2023{100 + i}N10080" for i in range(15)]
    t0 = pd.Timestamp("2023-05-01T00:00:00Z")
    truth_rows: list[dict[str, object]] = []
    ens_rows: list[dict[str, object]] = []
    crop_sids: list[str] = []
    crop_times: list[np.datetime64] = []
    insat_arr = np.zeros((len(storm_ids), 100, 100), dtype=np.float32)
    sat_arr = np.zeros((len(storm_ids), 100, 100), dtype=np.float32)

    for idx, sid in enumerate(storm_ids):
        peak = float(45 + idx * 7)
        v0 = peak - 35.0 if idx % 3 == 0 else peak - 10.0
        for hr, v in ((0, v0), (24, peak), (48, max(25.0, peak - 6.0))):
            truth_rows.append(
                {
                    "storm_id": sid,
                    "storm_name": f"STORM_{idx}",
                    "utc_time": t0 + pd.Timedelta(hours=hr),
                    "lat": 14.0,
                    "lon": 85.0,
                    "vmax_1min_kt": v,
                    "mslp_hpa": 980.0,
                    "wind_source": "JTWC_1MIN",
                }
            )
        for lead_hr, v_true in ((24, peak), (48, max(25.0, peak - 6.0))):
            for m_id in range(12):
                ens_rows.append(
                    {
                        "storm_id": sid,
                        "init_time_utc": t0,
                        "lead_hr": lead_hr,
                        "member_id": m_id,
                        "lat": 14.5,
                        "lon": 84.5,
                        "vmax_1min_kt": max(15.0, v_true + float(rng.normal(0.0, 6.0))),
                        "mslp_hpa": 982.0,
                        "model_version": "weathernext_cyclones_mini",
                    }
                )

        crop_sids.append(sid)
        crop_times.append(t0.tz_convert("UTC").tz_localize(None).to_datetime64())
        base = np.clip(rng.normal(245.0, 18.0, size=(100, 100)), 185.0, 300.0)
        insat_arr[idx] = base.astype(np.float32)
        sat_arr[idx] = np.clip(gaussian_filter(base, sigma=1.2) + 8.0, 185.0, 308.0).astype(
            np.float32
        )

    ibtracs_pq = tmp_path / "ibtracs_nio.parquet"
    wnc_pq = tmp_path / "wnc_mini_ensembles.parquet"
    pd.DataFrame(truth_rows).to_parquet(ibtracs_pq, index=False, engine="pyarrow")
    pd.DataFrame(ens_rows).to_parquet(wnc_pq, index=False, engine="pyarrow")

    crops_dir = tmp_path / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    insat_nc = crops_dir / "insat3d_crops.nc"
    sat_nc = crops_dir / "satweave_crops.nc"
    time_arr = np.array(crop_times, dtype="datetime64[ns]")
    _write_crop_netcdf(insat_nc, insat_arr, crop_sids, time_arr)
    _write_crop_netcdf(sat_nc, sat_arr, crop_sids, time_arr)

    # 2. Run PyTorch Cloudie inference for both sensors
    model = load_cloudie_model(
        hf_repo_id="Anlea/cloudie-weights",
        arch="resnet18",
        device="cpu",
        dry_run_synthetic=True,
    )
    insat_records = run_cloudie_inference(model, crops_dir, sensor="insat3d", mc_passes=4)
    sat_records = run_cloudie_inference(model, crops_dir, sensor="satweave", mc_passes=4)

    cloudie_insat_pq = export_cloudie_parquet(insat_records, tmp_path / "cloudie_insat3d.parquet")
    cloudie_sat_pq = export_cloudie_parquet(sat_records, tmp_path / "cloudie_satweave.parquet")

    df_ci = pd.read_parquet(cloudie_insat_pq)
    assert list(df_ci.columns) == CLOUDIE_SCHEMA_COLUMNS
    assert df_ci["storm_id"].iloc[0] == "2023100N10080"
    assert not df_ci.isna().any().any()
    assert (df_ci["vmax_pred_1min_kt"] >= 0.0).all()
    assert (df_ci["mc_std_kt"] > 0.0).all()

    # 3. Run Phase 4 orchestrator via run_evaluation_pipeline
    out_dir = tmp_path / "outputs"
    fig_dir = tmp_path / "figures"
    result = run_evaluation_pipeline(
        config_path=Path("configs/conformal.yaml"),
        ibtracs_path=ibtracs_pq,
        wnc_path=wnc_pq,
        cloudie_insat_path=cloudie_insat_pq,
        cloudie_satweave_path=cloudie_sat_pq,
        insat_crops_nc=insat_nc,
        satweave_crops_nc=sat_nc,
        out_dir=out_dir,
        fig_dir=fig_dir,
        ood_config=OODConfig(mmd_permutations=50, random_state=42),
    )

    for key in ("cqr_oof_path", "cqr_summary_path", "ood_feature_drift_path", "ood_scores_path"):
        assert Path(result[key]).exists()

    ood_df = pd.read_parquet(result["ood_scores_path"])
    assert not ood_df["pred_residual_kt"].isna().any()

    expected_figs = [
        fig_dir / "reliability_diagram.png",
        fig_dir / "reliability_diagram.pdf",
        fig_dir / "ri_coverage_sharpness.png",
        fig_dir / "ri_coverage_sharpness.pdf",
        fig_dir / "ood_sensor_drift.png",
        fig_dir / "ood_sensor_drift.pdf",
    ]
    for fig_path in expected_figs:
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 1000
