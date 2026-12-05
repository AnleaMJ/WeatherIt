# North Indian Ocean Tropical Cyclone Calibration & Cross-Sensor OOD Benchmark (`weathernext-nio-bench`)

## Abstract & Motivation

Tropical cyclones in the North Indian Ocean (NIO; Bay of Bengal and Arabian Sea) undergo frequent Rapid Intensification (RI; $\ge 30$ kt over 24 hours) prior to landfall across densely populated coastlines. Probabilistic global ensemble systems such as Google DeepMind's **WeatherNext Cyclones Mini** ($1.0^\circ$ Functional Generative Network) provide computationally accessible track and intensity guidance, yet raw ensemble spread systematically under-covers tail intensity error—especially at short lead times ($6\text{h}\text{--}36\text{h}$) and during RI episodes. Simultaneously, infrared-based nowcasting models such as **Cloudie** (PyTorch) face an operational sensor boundary when trained or evaluated across **INSAT-3D** and **SatWeave** (Meteosat-IO / gridded composites). `weathernext-nio-bench` establishes a strictly framework-isolated (`JAX` vs. `PyTorch`), zero-leakage evaluation benchmark quantifying finite-sample Conformalized Quantile Regression (CQR) recalibration and cross-sensor out-of-distribution (OOD) texture shift.

## Methodology

### 1. Meteorological & Data Standardization
- **1-Minute Wind Convention:** All intensity records are standardized to 1-minute sustained winds in knots (`vmax_1min_kt`). JTWC/USA 1-minute winds are prioritized, with IMD 3-minute sustained winds converted via the WMO factor $V_{1\text{min}} = V_{3\text{min}} / 0.88$.
- **Synoptic Alignment & RI Tagging:** All timestamps are snapped to 6-hourly UTC synoptic cycles (`00, 06, 12, 18 UTC`). Exact 24-hour intensity deltas ($\Delta V_{24\text{h}}$) are computed by timestamp self-join rather than row shifting, preventing alignment drift across missing synoptic records. Forecast evaluation tags both point-in-time RI (`is_ri_at_valid`) and window RI (`is_ri_in_window` over $[t_0, t_0 + \tau]$).
- **Brightness Temperature Contract:** All $100 \times 100$ storm-centered IR crops ($0.1^\circ$ grid, $10^\circ \times 10^\circ$ box) are validated strictly within $[180.0, 310.0]$ K.

### 2. Zero-Leakage Conformalized Quantile Regression (CQR)
For the 50-member **WeatherNext Cyclones Mini** (`WeatherNextCyclones_Mini_<2023.npz`) FGN ensemble initialized from $1.0^\circ$ **ARCO-ERA5** atmospheric slices restricted to the NIO domain ($0^\circ\text{--}30^\circ\text{N},\; 45^\circ\text{--}100^\circ\text{E}$), empirical quantiles $[q_{\text{lo}}, q_{\text{hi}}]$ at levels $[\alpha/2, 1 - \alpha/2]$ are evaluated across 9 NIO cyclones (2019–2023, where 2023 storms Mocha, Biparjoy, and Tej are strictly out-of-sample relative to the `<2023` checkpoint cutoff). Calibration runs inside a 3-fold storm-grouped CQR loop (zero `storm_id` leakage). On each calibration fold, conformity scores $E_i = \max(q_{\text{lo}}(x_i) - y_i,\; y_i - q_{\text{hi}}(x_i))$ yield a per-lead finite-sample correction $\Delta_{\tau} = Q_{1-\alpha}(\{E_i\})$, producing recalibrated bounds $[\max(0, q_{\text{lo}} - \Delta_{\tau}),\; q_{\text{hi}} + \Delta_{\tau}]$.

### 3. Cross-Sensor OOD & Texture Diagnostics
To audit domain shift between INSAT-3D and SatWeave IR imagery, each $100 \times 100$ Kelvin crop is mapped to 38 descriptors combining $T_b$ distribution quantiles, rotation-averaged Gray-Level Co-occurrence Matrix (GLCM) texture metrics (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `entropy`), and 3-level 2D Haar wavelet sub-band energies (`cA`, `cH`, `cV`, `cD`). Distribution shift is quantified via an unbiased multi-kernel RBF Maximum Mean Discrepancy ($\mathrm{MMD}^2$) permutation test ($500$ permutations) and regularized Ledoit-Wolf Mahalanobis OOD distances.

## Results

### 1. 50-Member ARCO-ERA5 NIO Reliability & CQR Calibration
Across nominal coverage targets ($50\%\text{--}95\%$), raw 50-member `WeatherNextCyclones_Mini_<2023.npz` ensembles exhibit severe under-dispersion, yielding a Mean Absolute Calibration Error (MACE) of **26.88%**. Storm-grouped CQR reduces MACE by more than an order of magnitude to **1.55%**:

| Target Coverage ($1 - \alpha$) | Raw Ensemble Coverage | CQR Calibrated Coverage | Calibration Gain |
| :---: | :---: | :---: | :---: |
| 50.0% | 28.9% | 50.0% | +21.1 pp |
| 70.0% | 42.8% | 72.3% | +29.5 pp |
| 80.0% | 51.2% | 81.9% | +30.7 pp |
| 90.0% | 61.4% | 92.8% | +31.4 pp |
| 95.0% | 66.3% | 95.8% | +29.5 pp |

![Reliability Diagram](figures/reliability_diagram.png)

### 2. Lead-Time & RI Regime Breakdown ($\alpha = 0.10$, 90% Target)
At the primary 90% target, raw coverage is lowest at short lead times (**33.3%** at 24h) due to initial-state under-dispersion over $6\text{h}\text{--}36\text{h}$, while CQR restores overall coverage to **88.9%–100.0%** across 24h–120h. Stratified by RI regime, Non-RI forecasts reach **100.0%** calibrated coverage at 24h and 48h, whereas RI forecasts remain slightly under-covered (**75.0%** at 24h and **85.7%** at 48h) because pooled per-lead CQR applies nearly identical $\Delta_{\tau}$ widths across regimes:

| Regime | Lead (h) | Raw Cov. | CQR Cov. | Raw Width (kt) | CQR Width (kt) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All | 24 | 33.3% | 88.9% | 25.2 | 69.9 |
| All | 48 | 66.7% | 88.9% | 64.9 | 108.7 |
| All | 72 | 87.5% | 100.0% | 84.6 | 128.3 |
| All | 120 | 66.7% | 100.0% | 110.6 | 155.4 |
| Non-RI | 24 | 20.0% | 100.0% | 25.2 | 70.3 |
| RI | 24 | 50.0% | 75.0% | 25.2 | 69.4 |
| Non-RI | 48 | 50.0% | 100.0% | 64.9 | 109.0 |
| RI | 48 | 71.4% | 85.7% | 64.9 | 108.6 |

![RI Coverage and Sharpness](figures/ri_coverage_sharpness.png)

### 3. Cross-Sensor INSAT-3D vs. SatWeave Domain-Shift Audit
Comparing paired INSAT-3D crops against SatWeave crops (which exhibit coarser PSF smoothing and warm bias) on the synthetic OOD suite, the unbiased multi-kernel RBF $\mathrm{MMD}^2$ detects significant sensor shift across the 38-feature representation (`data/outputs/ood_feature_drift.parquet`). SatWeave crops score a mean Ledoit-Wolf Mahalanobis OOD distance of **220.08** (95th percentile **227.13**), and Cloudie (`resnet18`, MC=10) cross-sensor intensity residuals correlate at Pearson $r = -0.0095$ on the synthetic stub.

| Feature | INSAT-3D Mean | SatWeave Mean | KS Stat | KS $p$-value | Wasserstein Dist. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tb_p50_k` | 271.6796 | 277.2204 | 1.000 | 1.93e-26 | 5.5408 |
| `glcm_homogeneity_std` | 0.0133 | 0.0511 | 1.000 | 1.93e-26 | 0.0378 |
| `glcm_dissimilarity_std` | 0.0781 | 0.1612 | 1.000 | 1.93e-26 | 0.0830 |
| `glcm_homogeneity_mean` | 0.4427 | 0.6635 | 1.000 | 1.93e-26 | 0.2207 |
| `glcm_dissimilarity_mean` | 1.5602 | 0.7504 | 1.000 | 1.93e-26 | 0.8097 |
| `glcm_contrast_mean` | 4.0234 | 1.1484 | 1.000 | 1.93e-26 | 2.8750 |

![Cross-Sensor OOD Drift](figures/ood_sensor_drift.png)

## Limitations & Next Steps

1. **Short-Lead Under-Dispersion ($6\text{h}\text{--}36\text{h}$):** Raw 50-member `WeatherNextCyclones_Mini_<2023.npz` spread starts too tight at $6\text{h}\text{--}36\text{h}$ (e.g., 25.2 kt raw width at 24h yielding only 33.3% coverage) because $1.0^\circ$ global FGN perturbations under-represent inner-core convective uncertainty right after initialization.
2. **Remaining RI Calibration Gap & Mondrian CQR:** Pooled per-lead CQR slightly over-covers Non-RI storms (100.0% at 24h/48h) while leaving RI storms under-covered (75.0% at 24h, 85.7% at 48h). **Mondrian (regime-conditional) CQR**—calibrating $\Delta_{\tau,\text{RI}}$ separately for RI-prone or high-shear initializations—is a direct next step to close the RI coverage gap without inflating Non-RI intervals.
3. **Sample Size & Operational Resolution:** Expanding beyond the 9 curated 2019–2023 NIO RI cyclones via `dynamic_filter` and evaluating $0.25^\circ$ operational WeatherNext Cyclones alongside trained `Anlea/cloudie-weights` (`convlstm_4frame`) on live INSAT-3D/SatWeave streams will further tighten finite-sample conformal bounds.
