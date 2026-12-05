"""Unit tests for cross-sensor OOD & domain-shift diagnostics."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from src.analysis.ood_diagnostics import (
    OODConfig,
    build_sensor_feature_table,
    compute_mahalanobis_ood_scores,
    compute_rbf_mmd,
    evaluate_cross_sensor_drift,
    extract_ir_feature_vector,
)


def _make_synthetic_crops(
    n_samples: int,
    mean_tb_k: float,
    std_tb_k: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    crops: dict[str, np.ndarray] = {}
    for idx in range(n_samples):
        arr = rng.normal(loc=mean_tb_k, scale=std_tb_k, size=(100, 100))
        crops[f"2023131N11088|2023-05-12T{idx % 4 * 6:02d}:00:00Z|{idx}"] = np.clip(
            arr, 185.0, 305.0
        )
    return crops


def test_extract_ir_feature_vector_validation_and_nan_handling() -> None:
    """Verify crop validation, sparse NaN imputation, and GLCM/Haar feature extraction."""
    rng = np.random.default_rng(7)
    crop = rng.uniform(195.0, 295.0, size=(100, 100))
    crop[0:5, 0:5] = np.nan

    feats = extract_ir_feature_vector(crop)
    assert feats["nan_frac"] == pytest.approx(25 / 10000)
    assert 180.0 <= feats["tb_mean_k"] <= 310.0
    assert "glcm_contrast_mean" in feats
    assert "glcm_entropy_mean" in feats
    assert "haar_L3_cA_energy" in feats
    assert "haar_L1_cD_log_energy" in feats

    with pytest.raises(ValueError, match="2D IR crop"):
        extract_ir_feature_vector(np.zeros((10, 10, 3)))

    with pytest.raises(ValueError, match="100% NaN"):
        extract_ir_feature_vector(np.full((100, 100), np.nan))


def test_cross_sensor_drift_detects_shift_and_no_shift() -> None:
    """Verify MMD^2 permutation p-value, KS/Wasserstein table, and Mahalanobis OOD scores."""
    cfg = OODConfig(mmd_permutations=100, random_state=42)

    insat_crops = _make_synthetic_crops(12, mean_tb_k=260.0, std_tb_k=12.0, seed=1)
    sat_same_crops = _make_synthetic_crops(12, mean_tb_k=260.0, std_tb_k=12.0, seed=2)
    sat_shifted_crops = _make_synthetic_crops(12, mean_tb_k=220.0, std_tb_k=22.0, seed=3)

    insat_df = build_sensor_feature_table(insat_crops, "insat3d", cfg)
    sat_same_df = build_sensor_feature_table(sat_same_crops, "satweave_meteosat_io", cfg)
    sat_shifted_df = build_sensor_feature_table(sat_shifted_crops, "satweave_meteosat_io", cfg)

    mmd_same, _, _ = evaluate_cross_sensor_drift(insat_df, sat_same_df, cfg)
    mmd_shift, drift_df, ood_df = evaluate_cross_sensor_drift(insat_df, sat_shifted_df, cfg)

    assert mmd_shift["mmd2_unbiased"] > mmd_same["mmd2_unbiased"]
    assert mmd_shift["p_value"] <= 0.05
    assert {"feature", "ks_stat", "ks_pvalue", "wasserstein_dist"}.issubset(drift_df.columns)
    assert len(ood_df) == len(sat_shifted_df)
    assert (ood_df["mahalanobis_ood_score"] >= 0.0).all()


def test_mmd_and_mahalanobis_edge_cases_and_isolation() -> None:
    """Verify MMD sample-count guard, Mahalanobis non-negativity, and zero jax/torch imports."""
    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_rbf_mmd(np.ones((1, 4)), np.ones((3, 4)), n_permutations=10)

    rng = np.random.default_rng(11)
    ref = rng.normal(size=(20, 5))
    qry = rng.normal(loc=3.0, size=(5, 5))
    scores = compute_mahalanobis_ood_scores(ref, qry)
    assert scores.shape == (5,)
    assert np.all(scores > 0.0)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.analysis.ood_diagnostics; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )
