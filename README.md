# weathernext-nio-bench

[![WeatherIt CI](https://github.com/AnleaMJ/WeatherIt/actions/workflows/ci.yml/badge.svg)](https://github.com/AnleaMJ/WeatherIt/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnleaMJ/WeatherIt/blob/main/notebooks/01_wnc_nio_recalibration_demo.ipynb)

A reproducible, dual-framework scientific benchmark evaluating **Google DeepMind's WeatherNext Cyclones Mini** (`JAX/Haiku`), **SatWeave/PARDIG**, and **Cloudie** (`PyTorch`, [`Anlea/cloudie-weights`](https://huggingface.co/Anlea/cloudie-weights)) against **North Indian Ocean (NIO)** tropical cyclones, **IBTrACS v04r01** ground truth, and **INSAT-3D** infrared imagery.

## 50-Member NIO Benchmark Highlights (`WeatherNextCyclones_Mini_<2023.npz` + ARCO-ERA5)

Evaluated across 9 NIO cyclones (2019–2023, with 2023 storms Mocha, Biparjoy, and Tej strictly out-of-sample) initialized from $1.0^\circ$ ARCO-ERA5 (`0°–30°N, 45°–100°E`) and calibrated via 3-fold storm-grouped CQR (zero `storm_id` leakage):

- **MACE reduced from 26.88% (raw) to 1.55% (calibrated)** across 50%–95% nominal coverage targets (e.g., 90% target improves from **61.4% raw → 92.8% calibrated**).
- **90%-Target Lead-Time Coverage (`All`):** 24h **33.3% → 88.9%** (25.2 → 69.9 kt), 48h **66.7% → 88.9%** (64.9 → 108.7 kt), 72h **87.5% → 100.0%** (84.6 → 128.3 kt), 120h **66.7% → 100.0%** (110.6 → 155.4 kt).
- **RI Regime Gap Identified:** Non-RI reaches **100.0%** calibrated coverage at 24h/48h, while Rapid Intensification (RI) remains at **75.0%** (24h) and **85.7%** (48h)—motivating Mondrian / regime-conditional CQR.

## Core Engineering Guarantees

1. **Strict Framework Isolation:** `jax` and `torch` never share a Python process. `src/models/wnc_mini_runner.py` (JAX) and `src/models/cloudie_runner.py` (PyTorch) execute as standalone CLI entry points communicating solely via Parquet and NetCDF/Zarr artefacts (`XLA_PYTHON_CLIENT_PREALLOCATE=false`).
2. **Meteorological Precision:** All wind speeds are standardized to **1-minute sustained winds (kt)** (`vmax_1min_kt = vmax_3min_kt / 0.88` for IMD 3-min records), all timestamps snap to 6-hourly UTC (`00/06/12/18 UTC`), and all IR brightness temperatures ($T_b$) are validated within `[180.0, 310.0]` K.
3. **Zero Data Leakage:** Cross-validation and Conformalized Quantile Regression (CQR) use `StratifiedGroupKFold` grouped strictly by `storm_id`.

## Repository Architecture

```text
weathernext-nio-bench/
├── configs/
│   ├── nio_storms.yaml              # Verified NIO RI storm catalog (IBTrACS v04r01)
│   ├── models.yaml                  # WN-C Mini (JAX), Cloudie (PyTorch), SatWeave settings
│   └── conformal.yaml               # Multi-alpha CQR & CV configuration
├── data/
│   └── demo_bundle/                 # Self-contained < 25 MB Parquet bundle for Colab
├── figures/                         # Publication 300 DPI PNG + vector PDF figures
├── notebooks/
│   └── 01_wnc_nio_recalibration_demo.ipynb
├── src/
│   ├── data/                        # IBTrACS loader, SatWeave GCS reader, synoptic aligner
│   ├── models/                      # Isolated wnc_mini_runner.py (JAX) & cloudie_runner.py (PyTorch)
│   ├── analysis/                    # RI detector, StratifiedGroupKFold CQR, GLCM/Haar/MMD OOD
│   ├── viz/                         # Okabe-Ito publication figure generator
│   └── pipeline/                    # Phase 4/5 orchestrator, demo bundle & report builders
├── tests/                           # Gate-driven pytest suite across Phases 1-5
├── REPORT.md                        # Technical benchmark report
└── CITATION.cff                     # Citation metadata
```

## Quickstart

```bash
# Phase 1: Data ingestion & synoptic alignment tests
make test-phase1

# Phase 2: WeatherNext Cyclones Mini (JAX) runner tests & dev rollout
make test-phase2
make infer-wnc-dev

# Phase 3 & 4: Cloudie (PyTorch) inference, CQR/OOD evaluation & figures
make infer-cloudie
make run-eval
make test-phase34

# Phase 5: Demo bundle (< 25 MB) & headless Colab notebook verification
make build-bundle
make test-phase5
```

## Key Benchmark Figures

![Reliability Diagram](figures/reliability_diagram.png)

![RI Coverage and Sharpness](figures/ri_coverage_sharpness.png)

See [REPORT.md](REPORT.md) for the full methodology, conformal calibration tables, and cross-sensor INSAT-3D vs. SatWeave OOD audit.
