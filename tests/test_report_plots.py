"""Unit tests for publication-ready visualization outputs in src/viz/report_plots.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd

from src.analysis.conformal_recal import summarize_calibration_metrics
from src.analysis.ood_diagnostics import (
    OODConfig,
    build_sensor_feature_table,
    evaluate_cross_sensor_drift,
)
from src.viz.report_plots import (
    plot_ood_sensor_drift,
    plot_reliability_diagram,
    plot_ri_coverage_and_sharpness,
)


def test_plot_reliability_diagram_creates_png_and_pdf(tmp_path: Path) -> None:
    """Verify reliability diagram exports both 300 DPI PNG and vector PDF."""
    reliability_df = pd.DataFrame(
        {
            "nominal_coverage": [0.50, 0.70, 0.80, 0.90, 0.95],
            "empirical_raw": [0.42, 0.60, 0.68, 0.76, 0.84],
            "empirical_cal": [0.51, 0.71, 0.81, 0.90, 0.95],
        }
    )
    saved = plot_reliability_diagram(reliability_df, tmp_path / "reliability")
    assert len(saved) == 2
    for path in saved:
        assert path.exists()
        assert path.stat().st_size > 1000


def test_plot_ri_coverage_and_sharpness_from_conformal_summary(tmp_path: Path) -> None:
    """Verify RI coverage/sharpness figure consumes summarize_calibration_metrics output."""
    oof_df = pd.DataFrame(
        {
            "storm_id": ["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4"],
            "lead_hr": [24, 48, 24, 48, 24, 48, 24, 48],
            "is_ri_in_window": [True, True, True, True, False, False, False, False],
            "covered_raw": [False, False, True, False, True, True, True, False],
            "covered_cal": [True, True, True, True, True, True, True, True],
            "width_raw_kt": [12.0, 18.0, 14.0, 20.0, 10.0, 15.0, 11.0, 16.0],
            "width_cal_kt": [24.0, 32.0, 26.0, 34.0, 18.0, 25.0, 19.0, 26.0],
        }
    )
    summary_df = summarize_calibration_metrics(oof_df, target_coverage=0.90)
    saved = plot_ri_coverage_and_sharpness(summary_df, tmp_path / "ri_cov_sharp")
    assert [p.suffix for p in saved] == [".png", ".pdf"]
    assert all(p.exists() and p.stat().st_size > 1000 for p in saved)


def test_plot_ood_sensor_drift_from_ood_diagnostics_and_isolation(tmp_path: Path) -> None:
    """Verify OOD drift plot consumes evaluate_cross_sensor_drift output and avoids jax/torch."""
    rng = np.random.default_rng(7)
    insat_crops = {
        f"S{i}|00Z": np.clip(rng.normal(260.0, 12.0, size=(100, 100)), 185.0, 305.0)
        for i in range(6)
    }
    sat_crops = {
        f"S{i}|00Z": np.clip(rng.normal(230.0, 20.0, size=(100, 100)), 185.0, 305.0)
        for i in range(6)
    }
    cfg = OODConfig(mmd_permutations=50, random_state=42)
    insat_df = build_sensor_feature_table(insat_crops, "insat3d", cfg)
    sat_df = build_sensor_feature_table(sat_crops, "satweave_meteosat_io", cfg)
    mmd_summary, drift_df, ood_scores_df = evaluate_cross_sensor_drift(insat_df, sat_df, cfg)

    saved = plot_ood_sensor_drift(drift_df, ood_scores_df, mmd_summary, tmp_path / "ood_drift")
    assert [p.suffix for p in saved] == [".png", ".pdf"]
    assert all(p.exists() and p.stat().st_size > 1000 for p in saved)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.viz.report_plots; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )
