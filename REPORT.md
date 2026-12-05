# North Indian Ocean Tropical Cyclone Calibration & Cross-Sensor OOD Benchmark (`weathernext-nio-bench`)

## Abstract & Motivation

Tropical cyclones in the North Indian Ocean (NIO; Bay of Bengal and Arabian Sea) undergo frequent Rapid Intensification (RI; $\ge 30$ kt over 24 hours) prior to landfall across densely populated coastlines. Probabilistic global ensemble systems such as Google DeepMind's **WeatherNext Cyclones Mini** ($1.0^\circ$ Functional Generative Network) provide computationally accessible track and intensity guidance, yet raw ensemble spread systematically under-covers tail intensity error during RI episodes. Simultaneously, infrared-based nowcasting models such as **Cloudie** (PyTorch) face an operational sensor boundary when trained or evaluated across **INSAT-3D** and **SatWeave** (Meteosat-IO / gridded composites). `weathernext-nio-bench` establishes a strictly framework-isolated (`JAX` vs. `PyTorch`), zero-leakage evaluation benchmark quantifying finite-sample Conformalized Quantile Regression (CQR) recalibration and cross-sensor out-of-distribution (OOD) texture shift.

## Methodology

### 1. Meteorological & Data Standardization
- **1-Minute Wind Convention:** All intensity records are standardized to 1-minute sustained winds in knots (`vmax_1min_kt`). JTWC/USA 1-minute winds are prioritized, with IMD 3-minute sustained winds converted via the WMO factor $V_{1\text{min}} = V_{3\text{min}} / 0.88$.
- **Synoptic Alignment & RI Tagging:** All timestamps are snapped to 6-hourly UTC synoptic cycles (`00, 06, 12, 18 UTC`). Exact 24-hour intensity deltas ($\Delta V_{24\text{h}}$) are computed by timestamp self-join rather than row shifting, preventing alignment drift across missing synoptic records. Forecast evaluation tags both point-in-time RI (`is_ri_at_valid`) and window RI (`is_ri_in_window` over $[t_0, t_0 + \tau]$).
- **Brightness Temperature Contract:** All $100 \times 100$ storm-centered IR crops ($0.1^\circ$ grid, $10^\circ \times 10^\circ$ box) are validated strictly within $[180.0, 310.0]$ K.

### 2. Zero-Leakage Conformalized Quantile Regression (CQR)
For an $M$-member ensemble at initialization $t_0$ and lead $\tau$, empirical quantiles $[q_{\text{lo}}, q_{\text{hi}}]$ at levels $[\alpha/2, 1 - \alpha/2]$ (target coverage $1 - \alpha = 0.90$) are extracted and evaluated inside 5-fold `StratifiedGroupKFold` splits grouped strictly by `storm_id` and stratified by storm peak `vmax_1min_kt`. On each calibration fold, conformity scores $E_i = \max(q_{\text{lo}}(x_i) - y_i,\; y_i - q_{\text{hi}}(x_i))$ yield a per-lead finite-sample correction $\Delta_{\tau} = Q_{1-\alpha}(\{E_i\})$, producing recalibrated bounds $[\max(0, q_{\text{lo}} - \Delta_{\tau}),\; q_{\text{hi}} + \Delta_{\tau}]$.

### 3. Cross-Sensor OOD & Texture Diagnostics
To audit domain shift between INSAT-3D and SatWeave IR imagery, each $100 \times 100$ Kelvin crop is mapped to 38 descriptors combining $T_b$ distribution quantiles, rotation-averaged Gray-Level Co-occurrence Matrix (GLCM) texture metrics (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `entropy`), and 3-level 2D Haar wavelet sub-band energies (`cA`, `cH`, `cV`, `cD`). Distribution shift is quantified via an unbiased multi-kernel RBF Maximum Mean Discrepancy ($\mathrm{MMD}^2$) permutation test ($500$ permutations) and regularized Ledoit-Wolf Mahalanobis OOD distances.

## Results

> **Execution Provenance:** Metrics and figures below are computed directly from `data/outputs/cqr_summary.parquet`, `data/outputs/ood_feature_drift.parquet`, and `data/outputs/ood_scores.parquet` produced by the offline synthetic benchmark suite (`--dry-run-synthetic`, `15` NIO storms, `300` 6-hourly synoptic steps: 9 curated IBTrACS v04r01 RI storms from `configs/nio_storms.yaml` plus 6 non-RI NIO storms) with zero live GCS/ERA5 credentials required.

### 1. Conformal Recalibration Across RI vs. Non-RI Regimes ($lpha = 0.10$)
Across 24h–96h lead times, raw ensemble coverage averages **0.367** overall (**0.332** during RI), reflecting narrow raw spread. Lead-conditioned CQR restores out-of-fold coverage to **0.950** overall (**0.931** during RI), trading wider 90% prediction intervals for calibrated tail reliability.

| Regime | Lead (h) | $N$ Samples | $N$ Storms | Raw Cov. | CQR Cov. | Raw Width (kt) | CQR Width (kt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All | 24 | 60 | 15 | 0.383 | 0.950 | 7.26 | 31.69 |
| All | 48 | 60 | 15 | 0.317 | 0.933 | 10.59 | 44.23 |
| All | 72 | 60 | 15 | 0.367 | 0.950 | 13.46 | 51.08 |
| All | 96 | 30 | 15 | 0.400 | 0.967 | 15.83 | 77.91 |
| Non-RI | 24 | 28 | 10 | 0.464 | 1.000 | 7.70 | 32.37 |
| Non-RI | 48 | 28 | 10 | 0.286 | 0.929 | 10.47 | 43.95 |
| Non-RI | 72 | 28 | 10 | 0.464 | 0.964 | 13.40 | 49.53 |
| Non-RI | 96 | 12 | 6 | 0.417 | 1.000 | 14.13 | 71.59 |
| RI | 24 | 32 | 9 | 0.312 | 0.906 | 6.87 | 31.09 |
| RI | 48 | 32 | 9 | 0.344 | 0.938 | 10.70 | 44.48 |
| RI | 72 | 32 | 9 | 0.281 | 0.938 | 13.51 | 52.45 |
| RI | 96 | 18 | 9 | 0.389 | 0.944 | 16.97 | 82.13 |

![Reliability Diagram](figures/reliability_diagram.png)

![RI Coverage and Sharpness](figures/ri_coverage_sharpness.png)

### 2. Cross-Sensor INSAT-3D vs. SatWeave Domain-Shift Audit
Comparing paired INSAT-3D crops against SatWeave crops (which exhibit coarser PSF smoothing and warm bias), the unbiased multi-kernel RBF $\mathrm{MMD}^2$ detects significant sensor shift across the 38-feature representation. SatWeave crops score a mean Ledoit-Wolf Mahalanobis OOD distance of **220.08** (95th percentile **227.13**), and Cloudie (`resnet18`, MC=10) cross-sensor intensity residuals correlate at Pearson $r = -0.0095$ with the OOD score on the synthetic stub.

| Feature | INSAT-3D Mean | SatWeave Mean | KS Stat | KS $p$-value | Wasserstein Dist. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tb_p50_k` | 271.6796 | 277.2204 | 1.000 | 1.93e-26 | 5.5408 |
| `glcm_homogeneity_std` | 0.0133 | 0.0511 | 1.000 | 1.93e-26 | 0.0378 |
| `glcm_dissimilarity_std` | 0.0781 | 0.1612 | 1.000 | 1.93e-26 | 0.0830 |
| `glcm_homogeneity_mean` | 0.4427 | 0.6635 | 1.000 | 1.93e-26 | 0.2207 |
| `glcm_dissimilarity_mean` | 1.5602 | 0.7504 | 1.000 | 1.93e-26 | 0.8097 |
| `glcm_contrast_mean` | 4.0234 | 1.1484 | 1.000 | 1.93e-26 | 2.8750 |
| `haar_L1_cV_energy` | 0.0019 | 0.0003 | 1.000 | 1.93e-26 | 0.0015 |
| `haar_L1_cV_log_energy` | 2.9758 | 1.4535 | 1.000 | 1.93e-26 | 1.5223 |

![Cross-Sensor OOD Drift](figures/ood_sensor_drift.png)

## Limitations & Next Steps

1. **Resolution & Offline Dry-Run Scope:** WeatherNext Cyclones Mini operates at $1.0^\circ$ resolution rather than $0.25^\circ$ operational WeatherNext Cyclones, smoothing compact NIO inner-core eyewall structures; additionally, the packaged outputs reflect offline synthetic atmospheric/IR fixtures rather than live ERA5/HRES-fc0 and trained `Anlea/cloudie-weights` checkpoints.
2. **NIO Sample Size:** Only 9 curated historical RI storms and 6 non-RI controls are included in the baseline sample; expanding to the full 1990–2025 IBTrACS v04r01 NIO record via `dynamic_filter` will tighten per-lead conformal quantile variance.
3. **Next Steps:** Run live GCS streaming on `gs://dm_graphcast` and `gs://satweave-public/satweave_01deg.zarr`, evaluate trained `convlstm_4frame` temporal weights against `resnet18`, and incorporate WeatherNext 2/3 ensemble feeds.
