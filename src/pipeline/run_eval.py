"""End-to-end Phase 4 orchestrator: RI tagging, CQR calibration, OOD audit, and figures."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from pydantic import BaseModel, Field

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
from src.viz.report_plots import (
    plot_ood_sensor_drift,
    plot_reliability_diagram,
    plot_ri_coverage_and_sharpness,
)

logger = logging.getLogger(__name__)


class EvalConformalYamlConfig(BaseModel):
    """Validated conformal & CV settings from configs/conformal.yaml."""

    alphas: list[float] = Field(default_factory=lambda: [0.05, 0.10, 0.20, 0.30, 0.50])
    primary_alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    n_splits: int = Field(default=5, ge=2)
    random_state: int = 42
    min_calib_samples: int = Field(default=10, ge=1)


def load_conformal_yaml(config_path: str | Path) -> EvalConformalYamlConfig:
    """Load and validate configs/conformal.yaml."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    section = raw.get("conformal", raw)
    return EvalConformalYamlConfig.model_validate(section)


def _decode_str(val: Any) -> str:
    """Decode bytes/np.bytes_ cleanly into a stripped str."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _load_crops_mapping_from_netcdf(nc_path: Path) -> dict[str, np.ndarray]:
    """Load paired IR crops from NetCDF keyed by 'storm_id|iso_utc_time'."""
    if not nc_path.exists():
        raise FileNotFoundError(f"Crop NetCDF file not found: {nc_path}")
    with xr.open_dataset(nc_path) as ds:
        var_name = "IR_108" if "IR_108" in ds.data_vars else next(iter(ds.data_vars))
        data = np.asarray(ds[var_name].values, dtype=np.float64)
        storm_ids = ds["storm_id"].values
        utc_times = pd.to_datetime(ds["utc_time"].values, utc=True)

        crops: dict[str, np.ndarray] = {}
        for idx in range(data.shape[0]):
            key = f"{_decode_str(storm_ids[idx])}|{utc_times[idx].isoformat()}"
            crops[key] = data[idx]
    return crops


def _compute_cross_sensor_residuals(
    cloudie_insat_df: pd.DataFrame,
    cloudie_satweave_df: pd.DataFrame,
    ood_scores_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Join Cloudie INSAT-3D and SatWeave predictions and correlate residuals with OOD scores."""
    insat = cloudie_insat_df[["storm_id", "utc_time", "vmax_pred_1min_kt"]].copy()
    sat = cloudie_satweave_df[["storm_id", "utc_time", "vmax_pred_1min_kt"]].copy()

    insat["utc_time"] = pd.to_datetime(insat["utc_time"], utc=True)
    sat["utc_time"] = pd.to_datetime(sat["utc_time"], utc=True)

    joined = sat.merge(
        insat,
        on=["storm_id", "utc_time"],
        suffixes=("_satweave", "_insat3d"),
        how="inner",
    )
    joined["sample_id"] = [
        f"{sid}|{ts.isoformat()}"
        for sid, ts in zip(joined["storm_id"], joined["utc_time"])
    ]
    joined["pred_residual_kt"] = (
        joined["vmax_pred_1min_kt_satweave"] - joined["vmax_pred_1min_kt_insat3d"]
    )
    joined["abs_residual_kt"] = joined["pred_residual_kt"].abs()

    merged_ood = ood_scores_df.merge(
        joined[
            [
                "sample_id",
                "vmax_pred_1min_kt_insat3d",
                "vmax_pred_1min_kt_satweave",
                "pred_residual_kt",
                "abs_residual_kt",
            ]
        ],
        on="sample_id",
        how="left",
    )

    valid = merged_ood.dropna(subset=["abs_residual_kt", "mahalanobis_ood_score"])
    if len(valid) >= 2 and valid["abs_residual_kt"].std() > 0 and valid["mahalanobis_ood_score"].std() > 0:
        corr = float(valid["abs_residual_kt"].corr(valid["mahalanobis_ood_score"]))
    else:
        corr = float("nan")

    logger.info(
        "Cross-sensor Cloudie residual vs Mahalanobis OOD correlation r=%.4f (n=%d)",
        corr,
        len(valid),
    )
    return merged_ood, corr


def run_evaluation_pipeline(
    config_path: Path,
    ibtracs_path: Path,
    wnc_path: Path,
    cloudie_insat_path: Path,
    cloudie_satweave_path: Path,
    insat_crops_nc: Path,
    satweave_crops_nc: Path,
    out_dir: Path,
    fig_dir: Path,
    ood_config: OODConfig = OODConfig(),
) -> dict[str, Any]:
    """Execute end-to-end Phase 4 benchmark evaluation and produce Parquet + figure artefacts."""
    eval_cfg = load_conformal_yaml(config_path)
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load artefacts
    ibtracs_df = pd.read_parquet(ibtracs_path)
    wnc_df = pd.read_parquet(wnc_path)
    cloudie_insat_df = pd.read_parquet(cloudie_insat_path)
    cloudie_satweave_df = pd.read_parquet(cloudie_satweave_path)
    insat_crops = _load_crops_mapping_from_netcdf(insat_crops_nc)
    satweave_crops = _load_crops_mapping_from_netcdf(satweave_crops_nc)

    # 2. RI tagging & primary-alpha CQR
    ri_truth_df = compute_storm_ri_flags(ibtracs_df)
    agg_primary = aggregate_ensemble_quantiles(wnc_df, alpha=eval_cfg.primary_alpha)
    eval_primary = tag_forecast_ri_regimes(agg_primary, ri_truth_df)

    cqr_cfg = ConformalConfig(
        alpha=eval_cfg.primary_alpha,
        n_splits=eval_cfg.n_splits,
        random_state=eval_cfg.random_state,
        min_calib_samples=eval_cfg.min_calib_samples,
    )
    oof_df, summary_df = run_stratified_group_cqr(eval_primary, cqr_cfg)

    oof_path = out_dir / "cqr_oof.parquet"
    summary_path = out_dir / "cqr_summary.parquet"
    oof_df.to_parquet(oof_path, index=False, engine="pyarrow")
    summary_df.to_parquet(summary_path, index=False, engine="pyarrow")

    # Multi-alpha reliability sweep
    reliability_rows: list[dict[str, float]] = []
    for alpha in eval_cfg.alphas:
        agg_a = aggregate_ensemble_quantiles(wnc_df, alpha=alpha)
        eval_a = tag_forecast_ri_regimes(agg_a, ri_truth_df)
        cfg_a = ConformalConfig(
            alpha=alpha,
            n_splits=eval_cfg.n_splits,
            random_state=eval_cfg.random_state,
            min_calib_samples=eval_cfg.min_calib_samples,
        )
        oof_a, _ = run_stratified_group_cqr(eval_a, cfg_a)
        reliability_rows.append(
            {
                "alpha": float(alpha),
                "nominal_coverage": 1.0 - float(alpha),
                "empirical_raw": float(oof_a["covered_raw"].mean()),
                "empirical_cal": float(oof_a["covered_cal"].mean()),
            }
        )
    reliability_df = pd.DataFrame(reliability_rows)

    # 3. Cross-sensor OOD & Cloudie residual audit
    insat_feat_df = build_sensor_feature_table(insat_crops, "insat3d", ood_config)
    satweave_feat_df = build_sensor_feature_table(satweave_crops, "satweave", ood_config)
    mmd_summary, feature_drift_df, ood_scores_df = evaluate_cross_sensor_drift(
        insat_feat_df, satweave_feat_df, ood_config
    )

    ood_with_residuals_df, residual_ood_corr = _compute_cross_sensor_residuals(
        cloudie_insat_df, cloudie_satweave_df, ood_scores_df
    )

    drift_path = out_dir / "ood_feature_drift.parquet"
    scores_path = out_dir / "ood_scores.parquet"
    feature_drift_df.to_parquet(drift_path, index=False, engine="pyarrow")
    ood_with_residuals_df.to_parquet(scores_path, index=False, engine="pyarrow")

    # 4. Generate publication figures
    fig_paths: list[Path] = []
    fig_paths.extend(plot_reliability_diagram(reliability_df, fig_dir / "reliability_diagram"))
    fig_paths.extend(plot_ri_coverage_and_sharpness(summary_df, fig_dir / "ri_coverage_sharpness"))
    fig_paths.extend(
        plot_ood_sensor_drift(
            feature_drift_df,
            ood_with_residuals_df,
            mmd_summary,
            fig_dir / "ood_sensor_drift",
        )
    )

    return {
        "cqr_oof_path": oof_path,
        "cqr_summary_path": summary_path,
        "ood_feature_drift_path": drift_path,
        "ood_scores_path": scores_path,
        "figure_paths": fig_paths,
        "mmd_summary": mmd_summary,
        "residual_ood_corr": residual_ood_corr,
        "reliability_df": reliability_df,
    }


def main() -> None:
    """CLI entrypoint for Phase 4 evaluation and figure generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="weathernext-nio-bench Phase 4 evaluation orchestrator")
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--ibtracs", type=Path, default=Path("data/processed/ibtracs_nio.parquet"))
    parser.add_argument("--wnc", type=Path, default=Path("data/outputs/wnc_mini_ensembles.parquet"))
    parser.add_argument("--cloudie-insat", type=Path, default=Path("data/outputs/cloudie_insat3d.parquet"))
    parser.add_argument("--cloudie-satweave", type=Path, default=Path("data/outputs/cloudie_satweave.parquet"))
    parser.add_argument("--insat-crops", type=Path, default=Path("data/crops/insat3d_crops.nc"))
    parser.add_argument("--satweave-crops", type=Path, default=Path("data/crops/satweave_crops.nc"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    result = run_evaluation_pipeline(
        config_path=args.config,
        ibtracs_path=args.ibtracs,
        wnc_path=args.wnc,
        cloudie_insat_path=args.cloudie_insat,
        cloudie_satweave_path=args.cloudie_satweave,
        insat_crops_nc=args.insat_crops,
        satweave_crops_nc=args.satweave_crops,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
    logger.info(
        "Phase 4 evaluation complete: MMD^2=%.5f (p=%.4f), residual-OOD corr=%.4f, figures=%d",
        result["mmd_summary"]["mmd2_unbiased"],
        result["mmd_summary"]["p_value"],
        result["residual_ood_corr"],
        len(result["figure_paths"]),
    )


if __name__ == "__main__":
    main()
