"""Package lightweight self-contained demo bundle (< 25 MB) for Phase 5 Colab demo."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import xarray as xr

from src.analysis.ood_diagnostics import OODConfig, build_sensor_feature_table

logger = logging.getLogger(__name__)

MAX_BUNDLE_BYTES: Final[int] = 25 * 1024 * 1024


def _decode_str(val: object) -> str:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _load_crops_mapping(nc_path: Path) -> dict[str, np.ndarray]:
    with xr.open_dataset(nc_path) as ds:
        var_name = "IR_108" if "IR_108" in ds.data_vars else next(iter(ds.data_vars))
        data = np.asarray(ds[var_name].values, dtype=np.float64)
        storm_ids = ds["storm_id"].values
        utc_times = pd.to_datetime(ds["utc_time"].values, utc=True)
        return {
            f"{_decode_str(storm_ids[idx])}|{utc_times[idx].isoformat()}": data[idx]
            for idx in range(data.shape[0])
        }


def build_demo_bundle(
    ibtracs_path: Path = Path("data/processed/ibtracs_nio.parquet"),
    wnc_path: Path = Path("data/outputs/wnc_mini_ensembles.parquet"),
    cloudie_insat_path: Path = Path("data/outputs/cloudie_insat3d.parquet"),
    cloudie_satweave_path: Path = Path("data/outputs/cloudie_satweave.parquet"),
    insat_crops_nc: Path = Path("data/crops/insat3d_crops.nc"),
    satweave_crops_nc: Path = Path("data/crops/satweave_crops.nc"),
    bundle_dir: Path = Path("data/demo_bundle"),
) -> dict[str, object]:
    """Build compact < 25 MB Parquet bundle in `data/demo_bundle/` with zero NaNs."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ground truth
    ibtracs_df = pd.read_parquet(ibtracs_path)
    if ibtracs_df[["storm_id", "utc_time", "lat", "lon", "vmax_1min_kt"]].isna().any().any():
        raise ValueError("IBTrACS truth contains NaNs in required columns.")
    truth_out = bundle_dir / "nio_ibtracs_truth.parquet"
    ibtracs_df.to_parquet(truth_out, index=False, engine="pyarrow")

    # 2. WN-C Mini ensemble sample
    wnc_df = pd.read_parquet(wnc_path)
    if wnc_df[["storm_id", "init_time_utc", "lead_hr", "member_id", "vmax_1min_kt"]].isna().any().any():
        raise ValueError("WN-C ensemble sample contains NaNs in required columns.")
    wnc_out = bundle_dir / "wnc_mini_ensembles_sample.parquet"
    wnc_df.to_parquet(wnc_out, index=False, engine="pyarrow")

    # 3. Paired Cloudie cross-sensor predictions
    ci_df = pd.read_parquet(cloudie_insat_path)
    cs_df = pd.read_parquet(cloudie_satweave_path)
    ci_df["utc_time"] = pd.to_datetime(ci_df["utc_time"], utc=True)
    cs_df["utc_time"] = pd.to_datetime(cs_df["utc_time"], utc=True)

    paired = cs_df.merge(
        ci_df,
        on=["storm_id", "utc_time"],
        suffixes=("_satweave", "_insat3d"),
        how="inner",
    )
    cloudie_cross = pd.DataFrame(
        {
            "storm_id": paired["storm_id"].astype(str),
            "utc_time": paired["utc_time"],
            "sample_id": [
                f"{sid}|{ts.isoformat()}"
                for sid, ts in zip(paired["storm_id"], paired["utc_time"])
            ],
            "vmax_pred_insat3d_kt": paired["vmax_pred_1min_kt_insat3d"].astype("float64"),
            "vmax_pred_satweave_kt": paired["vmax_pred_1min_kt_satweave"].astype("float64"),
            "mc_std_insat3d_kt": paired["mc_std_kt_insat3d"].astype("float64"),
            "mc_std_satweave_kt": paired["mc_std_kt_satweave"].astype("float64"),
            "pred_residual_kt": (
                paired["vmax_pred_1min_kt_satweave"] - paired["vmax_pred_1min_kt_insat3d"]
            ).astype("float64"),
        }
    )
    if cloudie_cross.isna().any().any():
        raise ValueError("cloudie_cross_sensor.parquet contains NaN values.")
    cloudie_out = bundle_dir / "cloudie_cross_sensor.parquet"
    cloudie_cross.to_parquet(cloudie_out, index=False, engine="pyarrow")

    # 4. Pre-extracted GLCM + Haar + Tb IR feature tables
    ood_cfg = OODConfig()
    insat_feat = build_sensor_feature_table(_load_crops_mapping(insat_crops_nc), "insat3d", ood_cfg)
    sat_feat = build_sensor_feature_table(_load_crops_mapping(satweave_crops_nc), "satweave", ood_cfg)
    ir_features = pd.concat([insat_feat, sat_feat], ignore_index=True)
    if ir_features.isna().any().any():
        raise ValueError("ir_feature_tables.parquet contains NaN values.")
    feat_out = bundle_dir / "ir_feature_tables.parquet"
    ir_features.to_parquet(feat_out, index=False, engine="pyarrow")

    bundle_files = [truth_out, wnc_out, cloudie_out, feat_out]
    total_bytes = sum(p.stat().st_size for p in bundle_files)
    if total_bytes >= MAX_BUNDLE_BYTES:
        raise ValueError(
            f"Demo bundle size {total_bytes / (1024 * 1024):.2f} MB exceeds 25 MB limit"
        )

    logger.info(
        "Built demo bundle in %s (4 Parquet files, total=%.3f MB)",
        bundle_dir,
        total_bytes / (1024 * 1024),
    )
    return {
        "bundle_dir": bundle_dir,
        "files": bundle_files,
        "total_bytes": total_bytes,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build Phase 5 Colab demo bundle (< 25 MB)")
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/demo_bundle"))
    args = parser.parse_args()
    build_demo_bundle(bundle_dir=args.bundle_dir)


if __name__ == "__main__":
    main()
