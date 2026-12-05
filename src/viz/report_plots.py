"""Publication-ready figures for WN-C calibration, RI regimes, and OOD drift."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Colourblind-safe Okabe-Ito palette (excluding pale yellow for white-bg legibility)
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#666666",
}


def apply_publication_style() -> None:
    """Configure Matplotlib rcParams for clean, journal-ready figures."""
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,  # TrueType fonts embedded for Illustrator/LaTeX
        }
    )


def save_figure(
    fig: plt.Figure,
    out_stem: Path,
    formats: Sequence[str] = ("png", "pdf"),
) -> list[Path]:
    """Save figure to disk in both raster (300 DPI PNG) and vector (PDF) formats."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        path = out_stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        saved.append(path)
        logger.info("Saved figure: %s", path)
    plt.close(fig)
    return saved


def plot_reliability_diagram(
    reliability_df: pd.DataFrame,
    out_stem: Path,
    title: str = "WeatherNext Cyclones Mini: Intensity Reliability (NIO)",
) -> list[Path]:
    """Plot nominal vs. empirical coverage for Raw vs. CQR-Recalibrated intervals.

    Args:
        reliability_df: DataFrame with columns
            ['nominal_coverage', 'empirical_raw', 'empirical_cal']
            (optionally 'regime' if plotting All vs. RI).
        out_stem: Output path without extension (e.g. Path('figures/reliability')).
        title: Figure title.
    """
    apply_publication_style()
    df = reliability_df.sort_values("nominal_coverage")

    fig, ax = plt.subplots(figsize=(4.4, 4.2), constrained_layout=True)

    # Perfect calibration diagonal + under-coverage shading
    diag = np.linspace(0.0, 1.0, 100)
    ax.plot(diag, diag, linestyle=":", color=PALETTE["grey"], linewidth=1.2, label="Perfect calibration")
    ax.fill_between(diag, 0.0, diag, color=PALETTE["vermillion"], alpha=0.05)

    ax.plot(
        df["nominal_coverage"],
        df["empirical_raw"],
        marker="o",
        markersize=5,
        linestyle="--",
        color=PALETTE["vermillion"],
        label="WN-C Mini (Raw Ensemble)",
    )
    ax.plot(
        df["nominal_coverage"],
        df["empirical_cal"],
        marker="s",
        markersize=5,
        linestyle="-",
        color=PALETTE["blue"],
        label="WN-C Mini + CQR (Recalibrated)",
    )

    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.20, 1.02)
    ax.set_xlabel("Nominal Coverage ($1 - \\alpha$)")
    ax.set_ylabel("Empirical Coverage (Held-Out NIO Storms)")
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc="upper left")

    return save_figure(fig, out_stem)


def plot_ri_coverage_and_sharpness(
    summary_df: pd.DataFrame,
    out_stem: Path,
) -> list[Path]:
    """Plot 2-panel RI vs. Non-RI coverage and interval width across lead times.

    Args:
        summary_df: Output of `summarize_calibration_metrics` from `conformal_recal.py`.
        out_stem: Output path without extension.
    """
    apply_publication_style()
    target_cov = float(summary_df["target_coverage"].iloc[0])

    fig, (ax_cov, ax_wid) = plt.subplots(
        1, 2, figsize=(8.2, 3.6), sharex=True, constrained_layout=True
    )

    regime_styles = {
        "Non-RI": {"color": PALETTE["blue"], "marker": "o"},
        "RI": {"color": PALETTE["vermillion"], "marker": "^"},
    }

    for regime, style in regime_styles.items():
        sub = summary_df[summary_df["regime"] == regime].sort_values("lead_hr")
        if sub.empty:
            continue

        # Panel A: Empirical Coverage
        ax_cov.plot(
            sub["lead_hr"],
            sub["coverage_raw"],
            linestyle="--",
            marker=style["marker"],
            markersize=4.5,
            color=style["color"],
            alpha=0.75,
            label=f"{regime} (Raw)",
        )
        ax_cov.plot(
            sub["lead_hr"],
            sub["coverage_cal"],
            linestyle="-",
            marker=style["marker"],
            markersize=5,
            color=style["color"],
            label=f"{regime} (CQR)",
        )

        # Panel B: Sharpness (Mean Interval Width)
        ax_wid.plot(
            sub["lead_hr"],
            sub["width_raw_kt"],
            linestyle="--",
            marker=style["marker"],
            markersize=4.5,
            color=style["color"],
            alpha=0.75,
            label=f"{regime} (Raw)",
        )
        ax_wid.plot(
            sub["lead_hr"],
            sub["width_cal_kt"],
            linestyle="-",
            marker=style["marker"],
            markersize=5,
            color=style["color"],
            label=f"{regime} (CQR)",
        )

    ax_cov.axhline(
        target_cov,
        linestyle=":",
        color=PALETTE["grey"],
        linewidth=1.2,
        label=f"Target ({target_cov:.0%})",
    )
    ax_cov.set_ylim(0.35, 1.05)
    ax_cov.set_xlabel("Forecast Lead Time (hours)")
    ax_cov.set_ylabel("Empirical Coverage")
    ax_cov.set_title("A. Coverage: RI vs. Non-RI Regimes")
    ax_cov.grid(True)
    ax_cov.legend(loc="lower left", ncol=2, fontsize=7.5)

    ax_wid.set_xlabel("Forecast Lead Time (hours)")
    ax_wid.set_ylabel("Mean 90% Interval Width (kt)")
    ax_wid.set_title("B. Sharpness Cost of Recalibration")
    ax_wid.grid(True)
    ax_wid.legend(loc="upper left", fontsize=7.5)

    return save_figure(fig, out_stem)


def plot_ood_sensor_drift(
    feature_drift_df: pd.DataFrame,
    ood_scores_df: pd.DataFrame,
    mmd_summary: Mapping[str, float],
    out_stem: Path,
    top_k: int = 10,
) -> list[Path]:
    """Plot 2-panel SatWeave vs. INSAT-3D cross-sensor domain-shift audit.

    Args:
        feature_drift_df: Per-feature KS/Wasserstein DataFrame from `evaluate_cross_sensor_drift`.
        ood_scores_df: Per-sample Mahalanobis OOD scores for SatWeave crops.
        mmd_summary: Dict with 'mmd2_unbiased' and 'p_value'.
        out_stem: Output path without extension.
        top_k: Number of highest-drift features to display.
    """
    apply_publication_style()
    top_df = feature_drift_df.head(top_k).iloc[::-1]  # reverse for top-down barh

    fig, (ax_ks, ax_ood) = plt.subplots(
        1, 2, figsize=(8.6, 3.8), constrained_layout=True
    )

    # Panel A: Top-K Drifted IR Features by KS Statistic
    bars = ax_ks.barh(
        top_df["feature"],
        top_df["ks_stat"],
        color=PALETTE["blue"],
        alpha=0.85,
        edgecolor="none",
    )
    ax_ks.set_xlim(0.0, min(1.05, max(0.1, float(top_df["ks_stat"].max()) * 1.22)))
    ax_ks.set_xlabel("Two-Sample KS Statistic (INSAT-3D vs. SatWeave)")
    ax_ks.set_title(f"A. Top {len(top_df)} Drifted IR Features")
    ax_ks.grid(True, axis="x")

    for bar, w_dist in zip(bars, top_df["wasserstein_dist"]):
        ax_ks.text(
            bar.get_width() + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"W={w_dist:.2f}",
            va="center",
            fontsize=7.5,
            color=PALETTE["grey"],
        )

    # Panel B: Mahalanobis OOD Score Distribution + MMD^2 Annotation
    scores = ood_scores_df["mahalanobis_ood_score"].dropna().to_numpy()
    p95 = float(np.percentile(scores, 95))

    ax_ood.hist(
        scores,
        bins=25,
        density=True,
        color=PALETTE["green"],
        alpha=0.70,
        edgecolor="white",
        linewidth=0.6,
        label="SatWeave crops",
    )
    ax_ood.axvline(
        p95,
        linestyle="--",
        color=PALETTE["vermillion"],
        linewidth=1.4,
        label=f"95th pct ({p95:.2f})",
    )

    mmd2 = mmd_summary.get("mmd2_unbiased", float("nan"))
    pval = mmd_summary.get("p_value", float("nan"))
    ax_ood.text(
        0.96,
        0.92,
        f"Unbiased $\\mathrm{{MMD}}^2 = {mmd2:.4f}$\nPermutation $p = {pval:.4f}$",
        transform=ax_ood.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )

    ax_ood.set_xlabel("Mahalanobis OOD Score (Ref: INSAT-3D)")
    ax_ood.set_ylabel("Density")
    ax_ood.set_title("B. Cross-Sensor OOD Score Distribution")
    ax_ood.grid(True)
    ax_ood.legend(loc="center right", fontsize=8.0)

    return save_figure(fig, out_stem)
