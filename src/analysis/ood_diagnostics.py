"""Cross-sensor OOD & domain-shift diagnostics (SatWeave vs. INSAT-3D IR)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
import pywt
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance
from skimage.feature import graycomatrix, graycoprops
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OODConfig:
    """Configuration for IR texture, wavelet, and distribution-shift diagnostics."""

    tb_min_k: float = 180.0
    tb_max_k: float = 310.0
    cold_cloud_threshold_k: float = 210.0
    glcm_levels: int = 32
    glcm_distances: tuple[int, ...] = (1, 2, 4)
    glcm_angles: tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    haar_levels: int = 3
    mmd_permutations: int = 500
    random_state: int = 42


def _clean_and_validate_crop(
    crop_k: np.ndarray,
    config: OODConfig,
) -> tuple[np.ndarray, float]:
    """Validate 2D IR brightness temperature crop and impute sparse NaNs."""
    arr = np.asarray(crop_k, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D IR crop, got shape {arr.shape}.")

    nan_mask = np.isnan(arr)
    nan_frac = float(nan_mask.mean())
    if nan_frac == 1.0:
        raise ValueError("IR crop contains 100% NaN values.")

    valid = arr[~nan_mask]
    if valid.min() < config.tb_min_k - 10.0 or valid.max() > config.tb_max_k + 10.0:
        logger.warning(
            "Crop Tb out of nominal range [%.1f, %.1f] K (observed [%.1f, %.1f] K); clipping.",
            config.tb_min_k,
            config.tb_max_k,
            float(valid.min()),
            float(valid.max()),
        )

    filled = arr.copy()
    if nan_frac > 0.0:
        filled[nan_mask] = float(np.median(valid))

    clipped = np.clip(filled, config.tb_min_k, config.tb_max_k)
    return clipped, nan_frac


def extract_glcm_features(
    crop_k: np.ndarray,
    config: OODConfig = OODConfig(),
) -> dict[str, float]:
    """Compute rotation-averaged GLCM texture descriptors on quantized IR Tb."""
    scaled = (crop_k - config.tb_min_k) / (config.tb_max_k - config.tb_min_k)
    quantized = np.clip(
        np.floor(scaled * (config.glcm_levels - 1)).astype(np.uint8),
        0,
        config.glcm_levels - 1,
    )

    glcm = graycomatrix(
        quantized,
        distances=list(config.glcm_distances),
        angles=list(config.glcm_angles),
        levels=config.glcm_levels,
        symmetric=True,
        normed=True,
    )

    features: dict[str, float] = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop)  # shape: (n_distances, n_angles)
        features[f"glcm_{prop}_mean"] = float(np.mean(vals))
        features[f"glcm_{prop}_std"] = float(np.std(vals))

    # Shannon entropy averaged across distance/angle slices
    eps = 1e-12
    entropies = -np.sum(glcm * np.log2(glcm + eps), axis=(0, 1))
    features["glcm_entropy_mean"] = float(np.mean(entropies))
    return features


def extract_haar_wavelet_features(
    crop_k: np.ndarray,
    config: OODConfig = OODConfig(),
) -> dict[str, float]:
    """Compute multi-level 2D Haar wavelet sub-band energies (cA, cH, cV, cD)."""
    norm_crop = (crop_k - config.tb_min_k) / (config.tb_max_k - config.tb_min_k)
    max_level = pywt.dwt_max_level(min(norm_crop.shape), pywt.Wavelet("haar").dec_len)
    level = min(config.haar_levels, max_level)

    coeffs = pywt.wavedec2(norm_crop, wavelet="haar", level=level, mode="symmetric")
    c_approx = coeffs[0]
    details = coeffs[1:]  # ordered from coarsest (level) to finest (1)

    features: dict[str, float] = {
        f"haar_L{level}_cA_energy": float(np.mean(c_approx**2)),
        f"haar_L{level}_cA_std": float(np.std(c_approx)),
    }

    for idx, (c_h, c_v, c_d) in enumerate(details):
        cur_level = level - idx
        for band_name, band in (("cH", c_h), ("cV", c_v), ("cD", c_d)):
            energy = float(np.mean(band**2))
            features[f"haar_L{cur_level}_{band_name}_energy"] = energy
            features[f"haar_L{cur_level}_{band_name}_log_energy"] = float(
                np.log1p(energy * 1e4)
            )

    return features


def extract_ir_feature_vector(
    crop_k: np.ndarray,
    config: OODConfig = OODConfig(),
) -> dict[str, float]:
    """Extract combined Tb distribution, GLCM, and Haar Wavelet features."""
    clean_crop, nan_frac = _clean_and_validate_crop(crop_k, config)

    tb_stats = {
        "tb_mean_k": float(np.mean(clean_crop)),
        "tb_std_k": float(np.std(clean_crop)),
        "tb_p05_k": float(np.percentile(clean_crop, 5)),
        "tb_p10_k": float(np.percentile(clean_crop, 10)),
        "tb_p50_k": float(np.percentile(clean_crop, 50)),
        "tb_p90_k": float(np.percentile(clean_crop, 90)),
        "cold_cloud_frac": float(np.mean(clean_crop < config.cold_cloud_threshold_k)),
        "nan_frac": nan_frac,
    }

    glcm_feats = extract_glcm_features(clean_crop, config)
    haar_feats = extract_haar_wavelet_features(clean_crop, config)

    return {**tb_stats, **glcm_feats, **haar_feats}


def build_sensor_feature_table(
    crops: Mapping[str, np.ndarray],
    sensor_name: str,
    config: OODConfig = OODConfig(),
) -> pd.DataFrame:
    """Build a feature DataFrame for a batch of storm-centric IR crops.

    Args:
        crops: Mapping from unique sample key (e.g. 'storm_id|utc_time') to
            2D brightness temperature ndarray in Kelvin.
        sensor_name: Identifier such as 'satweave_meteosat_io' or 'insat3d'.
        config: OODConfig instance.
    """
    rows: list[dict] = []
    for sample_id, crop_k in crops.items():
        feats = extract_ir_feature_vector(crop_k, config)
        feats["sample_id"] = sample_id
        feats["sensor"] = sensor_name
        rows.append(feats)

    df = pd.DataFrame(rows)
    meta_cols = ["sample_id", "sensor"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    return df[meta_cols + feat_cols]


def _rbf_kernel_matrix(
    x: np.ndarray,
    y: np.ndarray,
    gammas: tuple[float, ...],
) -> np.ndarray:
    """Compute multi-bandwidth RBF kernel Gram matrix."""
    sq_dists = cdist(x, y, metric="sqeuclidean")
    k_mat = np.zeros_like(sq_dists, dtype=np.float64)
    for gamma in gammas:
        k_mat += np.exp(-gamma * sq_dists)
    return k_mat / len(gammas)


def compute_rbf_mmd(
    x_source: np.ndarray,
    x_target: np.ndarray,
    n_permutations: int = 500,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute unbiased multi-kernel RBF MMD^2 and permutation p-value.

    Standardises features jointly before computing the median-heuristic RBF
    bandwidths so GLCM, Haar, and Tb features contribute on equal footing.
    """
    n_s, n_t = len(x_source), len(x_target)
    if n_s < 2 or n_t < 2:
        raise ValueError("Need at least 2 samples per sensor to compute unbiased MMD^2.")

    pooled = np.vstack([x_source, x_target])
    scaler = StandardScaler()
    pooled_std = scaler.fit_transform(pooled)

    # Median heuristic for multi-scale RBF bandwidths
    sq_dists = cdist(pooled_std, pooled_std, metric="sqeuclidean")
    med_sq = float(np.median(sq_dists[sq_dists > 0]))
    base_gamma = 1.0 / (2.0 * med_sq) if med_sq > 0 else 1.0
    gammas = tuple(base_gamma * mult for mult in (0.25, 0.5, 1.0, 2.0, 4.0))

    k_all = _rbf_kernel_matrix(pooled_std, pooled_std, gammas)

    def _unbiased_mmd2(k_mat: np.ndarray, idx_s: np.ndarray, idx_t: np.ndarray) -> float:
        k_ss = k_mat[np.ix_(idx_s, idx_s)]
        k_tt = k_mat[np.ix_(idx_t, idx_t)]
        k_st = k_mat[np.ix_(idx_s, idx_t)]

        term_ss = (k_ss.sum() - np.trace(k_ss)) / (len(idx_s) * (len(idx_s) - 1))
        term_tt = (k_tt.sum() - np.trace(k_tt)) / (len(idx_t) * (len(idx_t) - 1))
        term_st = k_st.mean()
        return float(term_ss + term_tt - 2.0 * term_st)

    idx_s_obs = np.arange(n_s)
    idx_t_obs = np.arange(n_s, n_s + n_t)
    mmd2_obs = _unbiased_mmd2(k_all, idx_s_obs, idx_t_obs)

    rng = np.random.default_rng(random_state)
    exceed_count = 0
    total_n = n_s + n_t
    for _ in range(n_permutations):
        perm = rng.permutation(total_n)
        mmd2_perm = _unbiased_mmd2(k_all, perm[:n_s], perm[n_s:])
        if mmd2_perm >= mmd2_obs:
            exceed_count += 1

    p_value = float((exceed_count + 1) / (n_permutations + 1))
    return {
        "mmd2_unbiased": mmd2_obs,
        "mmd_unbiased": float(np.sqrt(max(0.0, mmd2_obs))),
        "p_value": p_value,
        "n_source": float(n_s),
        "n_target": float(n_t),
    }


def compute_mahalanobis_ood_scores(
    x_reference: np.ndarray,
    x_query: np.ndarray,
) -> np.ndarray:
    """Score query crops (e.g. SatWeave) against reference (INSAT-3D) via Ledoit-Wolf."""
    scaler = StandardScaler()
    ref_std = scaler.fit_transform(x_reference)
    qry_std = scaler.transform(x_query)

    cov_est = LedoitWolf().fit(ref_std)
    return np.sqrt(np.maximum(0.0, cov_est.mahalanobis(qry_std)))


def evaluate_cross_sensor_drift(
    insat_df: pd.DataFrame,
    satweave_df: pd.DataFrame,
    config: OODConfig = OODConfig(),
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run full cross-sensor domain-shift audit between INSAT-3D and SatWeave.

    Args:
        insat_df: Feature table from `build_sensor_feature_table` (reference).
        satweave_df: Feature table from `build_sensor_feature_table` (query).
        config: OODConfig instance.

    Returns:
        Tuple of:
          - mmd_summary: Dict with unbiased MMD^2, MMD, and permutation p-value.
          - feature_drift_df: Per-feature KS statistic, p-value, and Wasserstein distance.
          - ood_scores_df: Per-sample Mahalanobis OOD score for each SatWeave crop.
    """
    meta_cols = {"sample_id", "sensor", "nan_frac"}
    feat_cols = [
        c for c in insat_df.columns if c not in meta_cols and c in satweave_df.columns
    ]

    x_insat = insat_df[feat_cols].to_numpy(dtype=np.float64)
    x_satweave = satweave_df[feat_cols].to_numpy(dtype=np.float64)

    mmd_summary = compute_rbf_mmd(
        x_insat,
        x_satweave,
        n_permutations=config.mmd_permutations,
        random_state=config.random_state,
    )
    logger.info(
        "Cross-sensor MMD^2=%.5f (p=%.4f) across %d features.",
        mmd_summary["mmd2_unbiased"],
        mmd_summary["p_value"],
        len(feat_cols),
    )

    drift_rows: list[dict] = []
    for col in feat_cols:
        ks_res = ks_2samp(insat_df[col], satweave_df[col])
        w_dist = wasserstein_distance(insat_df[col], satweave_df[col])
        drift_rows.append(
            {
                "feature": col,
                "insat_mean": float(insat_df[col].mean()),
                "satweave_mean": float(satweave_df[col].mean()),
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "wasserstein_dist": float(w_dist),
            }
        )
    feature_drift_df = (
        pd.DataFrame(drift_rows)
        .sort_values("ks_stat", ascending=False)
        .reset_index(drop=True)
    )

    ood_scores = compute_mahalanobis_ood_scores(x_insat, x_satweave)
    ood_scores_df = pd.DataFrame(
        {
            "sample_id": satweave_df["sample_id"].to_numpy(),
            "sensor": satweave_df["sensor"].to_numpy(),
            "mahalanobis_ood_score": ood_scores,
        }
    )

    return mmd_summary, feature_drift_df, ood_scores_df
