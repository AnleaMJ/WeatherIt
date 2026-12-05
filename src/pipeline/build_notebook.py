"""Programmatically build the Phase 5 self-contained Colab demo notebook."""

from __future__ import annotations

import logging
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

logger = logging.getLogger(__name__)


def build_colab_notebook(
    out_path: Path = Path("notebooks/01_wnc_nio_recalibration_demo.ipynb"),
) -> Path:
    """Create notebooks/01_wnc_nio_recalibration_demo.ipynb via nbformat v4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cell1_md = """# WeatherNext Cyclones Mini: NIO Rapid Intensification & Cross-Sensor OOD Demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Anlea/weathernext-nio-bench/blob/main/notebooks/01_wnc_nio_recalibration_demo.ipynb)
[![GitHub](https://img.shields.io/badge/GitHub-weathernext--nio--bench-181717?logo=github)](https://github.com/Anlea/weathernext-nio-bench)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Anlea%2Fcloudie--weights-FFD21E?logo=huggingface)](https://huggingface.co/Anlea/cloudie-weights)

`weathernext-nio-bench` evaluates Google DeepMind's **WeatherNext Cyclones Mini** (1.0° FGN) on North Indian Ocean (NIO) tropical cyclones undergoing Rapid Intensification (RI; ≥ 30 kt / 24h) under a strict zero-leakage `StratifiedGroupKFold` protocol. It applies finite-sample **Conformalized Quantile Regression (CQR)** to recover calibrated 90% prediction intervals across RI and Non-RI regimes while preserving 1-minute sustained wind standardization ($V_{1\\text{min}} = V_{3\\text{min}} / 0.88$). In parallel, it audits cross-sensor domain shift between **INSAT-3D** and **SatWeave** infrared imagery using GLCM texture descriptors, 2D Haar wavelets, an unbiased RBF $\\mathrm{MMD}^2$ permutation test, and Cloudie cross-sensor intensity residuals.
"""

    cell2_code = """import importlib.util
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not Path("weathernext-nio-bench").exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/Anlea/weathernext-nio-bench.git"],
        check=True,
    )

# Locate repository root regardless of notebook working directory
REPO_ROOT = None
for candidate in [Path.cwd(), Path.cwd().parent, Path("weathernext-nio-bench")]:
    if (candidate / "src").exists() and (candidate / "data" / "demo_bundle").exists():
        REPO_ROOT = candidate.resolve()
        break

if REPO_ROOT is None:
    raise FileNotFoundError("Could not locate repository root containing src/ and data/demo_bundle/.")

os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Install lightweight core packages only if missing (never install both JAX and PyTorch here)
required_pkgs = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "pywt": "PyWavelets",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "yaml": "pyyaml",
    "pydantic": "pydantic",
}
missing = [pip_name for mod_name, pip_name in required_pkgs.items() if importlib.util.find_spec(mod_name) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

print(f"Environment ready (IN_COLAB={IN_COLAB}, REPO_ROOT={REPO_ROOT})")
"""

    cell3_code = """import pandas as pd
from src.analysis.ri_detector import compute_storm_ri_flags, tag_forecast_ri_regimes
from src.analysis.conformal_recal import aggregate_ensemble_quantiles

bundle_dir = REPO_ROOT / "data" / "demo_bundle"
ibtracs_df = pd.read_parquet(bundle_dir / "nio_ibtracs_truth.parquet")
wnc_df = pd.read_parquet(bundle_dir / "wnc_mini_ensembles_sample.parquet")

ri_truth_df = compute_storm_ri_flags(ibtracs_df)
agg_90 = aggregate_ensemble_quantiles(wnc_df, alpha=0.10)
eval_90 = tag_forecast_ri_regimes(agg_90, ri_truth_df)

storm_summary = (
    ri_truth_df.groupby("storm_id", as_index=False)
    .agg(
        storm_name=("storm_name", "first"),
        synoptic_steps=("utc_time", "count"),
        peak_vmax_1min_kt=("vmax_1min_kt", "max"),
        ri_steps=("is_ri_step", "sum"),
    )
    .sort_values("peak_vmax_1min_kt", ascending=False)
)
print(f"Total storms: {ibtracs_df['storm_id'].nunique()} | Total synoptic steps: {len(ri_truth_df)}")
print(
    f"Forecast rows tagged -> RI-in-window: {int(eval_90['is_ri_in_window'].sum())} | "
    f"Non-RI: {int((~eval_90['is_ri_in_window']).sum())}"
)
display(storm_summary.head(15)) if "display" in globals() else print(storm_summary.to_string(index=False))
"""

    cell4_code = """import yaml
from src.analysis.conformal_recal import ConformalConfig, run_stratified_group_cqr

with (REPO_ROOT / "configs" / "conformal.yaml").open("r", encoding="utf-8") as f:
    conf_cfg = yaml.safe_load(f)["conformal"]

primary_cfg = ConformalConfig(
    alpha=float(conf_cfg["primary_alpha"]),
    n_splits=int(conf_cfg["n_splits"]),
    random_state=int(conf_cfg["random_state"]),
    min_calib_samples=int(conf_cfg.get("min_calib_samples", 10)),
)
oof_df, summary_df = run_stratified_group_cqr(eval_90, primary_cfg)

leads_view = summary_df[summary_df["lead_hr"].isin([24, 48, 72, 96])][
    ["regime", "lead_hr", "n_samples", "n_storms", "coverage_raw", "coverage_cal", "width_raw_kt", "width_cal_kt"]
]
print("=== Live 5-Fold StratifiedGroupKFold CQR Calibration (alpha=0.10) ===")
print(leads_view.to_string(index=False))

# Multi-alpha reliability sweep
rel_rows = []
for alpha in conf_cfg["alphas"]:
    agg_a = aggregate_ensemble_quantiles(wnc_df, alpha=float(alpha))
    eval_a = tag_forecast_ri_regimes(agg_a, ri_truth_df)
    cfg_a = ConformalConfig(
        alpha=float(alpha),
        n_splits=int(conf_cfg["n_splits"]),
        random_state=int(conf_cfg["random_state"]),
        min_calib_samples=int(conf_cfg.get("min_calib_samples", 10)),
    )
    oof_a, _ = run_stratified_group_cqr(eval_a, cfg_a)
    rel_rows.append(
        {
            "nominal_coverage": 1.0 - float(alpha),
            "empirical_raw": float(oof_a["covered_raw"].mean()),
            "empirical_cal": float(oof_a["covered_cal"].mean()),
        }
    )
reliability_df = pd.DataFrame(rel_rows)
"""

    cell5_code = """from src.analysis.ood_diagnostics import OODConfig, evaluate_cross_sensor_drift

ir_feat_df = pd.read_parquet(bundle_dir / "ir_feature_tables.parquet")
cloudie_cross_df = pd.read_parquet(bundle_dir / "cloudie_cross_sensor.parquet")

insat_feat = ir_feat_df[ir_feat_df["sensor"] == "insat3d"].reset_index(drop=True)
satweave_feat = ir_feat_df[ir_feat_df["sensor"] == "satweave"].reset_index(drop=True)

mmd_summary, feature_drift_df, ood_scores_df = evaluate_cross_sensor_drift(
    insat_feat, satweave_feat, OODConfig(mmd_permutations=200, random_state=42)
)
merged_ood = ood_scores_df.merge(cloudie_cross_df, on="sample_id", how="inner")
merged_ood["abs_residual_kt"] = merged_ood["pred_residual_kt"].abs()
corr = float(merged_ood["abs_residual_kt"].corr(merged_ood["mahalanobis_ood_score"]))

print(
    f"Unbiased MMD^2 = {mmd_summary['mmd2_unbiased']:.5f} | "
    f"Permutation p-value = {mmd_summary['p_value']:.4f}"
)
print(
    f"Mahalanobis OOD mean = {merged_ood['mahalanobis_ood_score'].mean():.2f} | "
    f"Corr(|Cloudie residual|, OOD score) r = {corr:.4f}"
)
print(feature_drift_df.head(6)[["feature", "ks_stat", "ks_pvalue", "wasserstein_dist"]].to_string(index=False))
"""

    cell6_code = """import tempfile
from IPython.display import Image, display
from src.viz.report_plots import (
    plot_ood_sensor_drift,
    plot_reliability_diagram,
    plot_ri_coverage_and_sharpness,
)

with tempfile.TemporaryDirectory() as tmp_fig_dir:
    fig_dir = Path(tmp_fig_dir)
    p1 = plot_reliability_diagram(reliability_df, fig_dir / "reliability_diagram")[0]
    p2 = plot_ri_coverage_and_sharpness(summary_df, fig_dir / "ri_coverage_sharpness")[0]
    p3 = plot_ood_sensor_drift(feature_drift_df, ood_scores_df, mmd_summary, fig_dir / "ood_sensor_drift")[0]
    for img_path in (p1, p2, p3):
        display(Image(filename=str(img_path)))
"""

    nb = new_notebook(
        cells=[
            new_markdown_cell(cell1_md),
            new_code_cell(cell2_code),
            new_code_cell(cell3_code),
            new_code_cell(cell4_code),
            new_code_cell(cell5_code),
            new_code_cell(cell6_code),
        ],
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )

    with out_path.open("w", encoding="utf-8") as handle:
        nbformat.write(nb, handle)
    logger.info("Wrote Colab demo notebook to %s", out_path)
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_colab_notebook()


if __name__ == "__main__":
    main()
