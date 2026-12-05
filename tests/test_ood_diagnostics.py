"""Unit tests for ood_diagnostics.py (GLCM, Haar Wavelets, MMD, Mahalanobis)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.analysis.ood_diagnostics import (
    OODConfig,
    build_sensor_feature_table,
    compute_mahalanobis_ood_scores,
    compute_rbf_mmd,
    evaluate_cross_sensor_drift,
    extract_ir_feature_vector,
)


def _make_synthetic_cyclone_crop(
    rng: np.random.Generator,
    shape: tuple[int, int] = (100, 100),
    bias_k: float = 0.0,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    """Generate a synthetic storm-centric IR brightness temperature crop (K).

    Simulates a cold central dense overcast (~200 K) surrounded by warmer
    outer bands (~285 K) with random convective texture.
    """
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    cy = h / 2.0 + rng.uniform(-3.0, 3.0)
    cx = w / 2.0 + rng.uniform(-3.0, 3.0)
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Radial temperature gradient: cold core -> warm periphery
    core_radius = rng.uniform(18.0, 28.0)
    base_tb = 200.0 + 85.0 * (1.0 - np.exp(-((radius / core_radius) ** 2)))
    noise = rng.normal(0.0, 6.0, size=shape)
    crop = base_tb + noise

    if blur_sigma > 0.0:
        crop = gaussian_filter(crop, sigma=blur_sigma)

    crop = crop + bias_k
    return np.clip(crop, 180.0, 310.0)


def test_framework_isolation() -> None:
    """OOD diagnostics must never import JAX or PyTorch."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.analysis.ood_diagnostics; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_input_validation_and_nan_imputation() -> None:
    """Reject non-2D or all-NaN crops; cleanly impute sparse NaNs."""
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError, match="Expected 2D IR crop"):
        extract_ir_feature_vector(np.ones((10, 10, 3)))

    with pytest.raises(ValueError, match="100% NaN"):
        extract_ir_feature_vector(np.full((64, 64), np.nan))

    crop = _make_synthetic_cyclone_crop(rng, shape=(64, 64))
    crop[:4, :4] = np.nan  # 16 / 4096 pixels

    feats = extract_ir_feature_vector(crop)
    assert feats["nan_frac"] == pytest.approx(16.0 / (64.0 * 64.0))
    assert all(np.isfinite(val) for val in feats.values())
    assert "glcm_contrast_mean" in feats
    assert "haar_L1_cD_energy" in feats


def test_identical_distribution_shows_no_significant_drift() -> None:
    """Samples from the same IR distribution should yield MMD p-value > 0.05."""
    rng = np.random.default_rng(101)
    n_samples = 24
    config = OODConfig(mmd_permutations=200, random_state=42)

    insat_crops = {
        f"S1|t{i:02d}": _make_synthetic_cyclone_crop(rng) for i in range(n_samples)
    }
    satweave_crops = {
        f"S1|t{i:02d}": _make_synthetic_cyclone_crop(rng) for i in range(n_samples)
    }

    insat_df = build_sensor_feature_table(insat_crops, "insat3d", config)
    satweave_df = build_sensor_feature_table(satweave_crops, "satweave", config)

    mmd_summary, drift_df, ood_df = evaluate_cross_sensor_drift(
        insat_df, satweave_df, config
    )

    assert mmd_summary["p_value"] > 0.05
    assert len(ood_df) == n_samples
    assert (ood_df["mahalanobis_ood_score"] >= 0.0).all()
    # Feature drift table must be sorted descending by KS statistic
    assert drift_df["ks_stat"].is_monotonic_decreasing


def test_shifted_distribution_detects_drift_and_elevated_ood() -> None:
    """Warm bias (+8 K) + smoothing must trigger MMD p < 0.05 and higher OOD scores."""
    rng = np.random.default_rng(202)
    n_samples = 24
    config = OODConfig(mmd_permutations=200, random_state=42)

    insat_crops = {
        f"S2|t{i:02d}": _make_synthetic_cyclone_crop(rng) for i in range(n_samples)
    }
    id_query_crops = {
        f"S2_id|t{i:02d}": _make_synthetic_cyclone_crop(rng) for i in range(n_samples)
    }
    shifted_satweave_crops = {
        f"S2_ood|t{i:02d}": _make_synthetic_cyclone_crop(
            rng, bias_k=8.0, blur_sigma=1.5
        )
        for i in range(n_samples)
    }

    insat_df = build_sensor_feature_table(insat_crops, "insat3d", config)
    id_query_df = build_sensor_feature_table(id_query_crops, "insat3d_val", config)
    shifted_df = build_sensor_feature_table(
        shifted_satweave_crops, "satweave_shifted", config
    )

    mmd_summary, drift_df, ood_shifted_df = evaluate_cross_sensor_drift(
        insat_df, shifted_df, config
    )

    # 1. Statistically significant distribution shift
    assert mmd_summary["p_value"] < 0.05
    assert mmd_summary["mmd2_unbiased"] > 0.0

    # 2. Mean brightness temperature shift is captured in drift table
    tb_row = drift_df.loc[drift_df["feature"] == "tb_mean_k"].iloc[0]
    assert tb_row["satweave_mean"] - tb_row["insat_mean"] > 5.0
    assert tb_row["ks_pvalue"] < 0.05

    # 3. Mahalanobis OOD scores on shifted crops exceed in-distribution query scores
    meta_cols = {"sample_id", "sensor", "nan_frac"}
    feat_cols = [c for c in insat_df.columns if c not in meta_cols]
    id_scores = compute_mahalanobis_ood_scores(
        insat_df[feat_cols].to_numpy(), id_query_df[feat_cols].to_numpy()
    )
    shifted_scores = ood_shifted_df["mahalanobis_ood_score"].to_numpy()
    assert float(np.median(shifted_scores)) > float(np.median(id_scores)) * 1.5


def test_mmd_requires_minimum_samples() -> None:
    """Unbiased MMD^2 must raise ValueError with fewer than 2 samples per sensor."""
    x_single = np.ones((1, 5))
    x_pair = np.ones((2, 5))

    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_rbf_mmd(x_single, x_pair)
