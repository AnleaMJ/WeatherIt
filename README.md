# weathernext-nio-bench

[![WeatherIt CI](https://github.com/AnleaMJ/WeatherIt/actions/workflows/ci.yml/badge.svg)](https://github.com/AnleaMJ/WeatherIt/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnleaMJ/WeatherIt/blob/main/notebooks/01_wnc_nio_recalibration_demo.ipynb)

A reproducible, dual-framework scientific benchmark evaluating **Google DeepMind's WeatherNext Cyclones Mini** (`JAX/Haiku`), **SatWeave/PARDIG**, and **Cloudie** (`PyTorch`, [`Anlea/cloudie-weights`](https://huggingface.co/Anlea/cloudie-weights)) against **North Indian Ocean (NIO)** tropical cyclones, **IBTrACS v04r01** ground truth, and **INSAT-3D** infrared imagery.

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

![RI Coverage and Sharpness](figures/ri_coverage_sharpness.png)

See [REPORT.md](REPORT.md) for the full methodology, conformal calibration tables, and cross-sensor INSAT-3D vs. SatWeave OOD audit.
