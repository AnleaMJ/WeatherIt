"""Generate reproducible offline benchmark artefacts across Phase 1-4 (strictly isolated)."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

from src.data.ibtracs_loader import (
    IBTRACS_SCHEMA_COLUMNS,
    WIND_SOURCE_JTWC,
    load_storm_configs,
    write_ibtracs_parquet,
)
from src.pipeline.run_eval import run_evaluation_pipeline

logger = logging.getLogger(__name__)


def _build_nio_ibtracs_benchmark_df(storms_yaml: Path, seed: int = 42) -> pd.DataFrame:
    """Construct 15-storm NIO synoptic truth (9 curated RI + 6 non-RI NIO storms)."""
    rng = np.random.default_rng(seed)
    curated = load_storm_configs(storms_yaml)
    rows: list[dict[str, object]] = []

    for idx, storm in enumerate(curated):
        # 20 synoptic 6h steps (5 days) with clear >= 30 kt/24h intensification phase
        n_steps = 20
        peak = float(storm.peak_vmax_1min_kt or 110.0)
        base_lat = 10.0 + (idx % 4) * 1.5
        base_lon = 88.0 if storm.sub_basin == "BoB" else 67.0
        for step in range(n_steps):
            ts = storm.start_utc + pd.Timedelta(hours=6 * step)
            if step < 4:
                v = 35.0 + 4.0 * step
            elif step < 9:
                # Rapid intensification (+10 kt / 6h -> +40 kt / 24h)
                v = min(peak, 51.0 + 10.0 * (step - 3))
            elif step < 13:
                v = peak - 2.0 * (step - 9)
            else:
                v = max(30.0, peak - 8.0 - 12.0 * (step - 12))

            lat = base_lat + 0.45 * step
            lon = base_lon - 0.30 * step
            mslp = max(895.0, 1012.0 - 0.85 * max(v - 20.0, 0.0))
            rows.append(
                {
                    "storm_id": storm.ibtracs_sid,
                    "storm_name": storm.name,
                    "utc_time": ts,
                    "lat": lat,
                    "lon": lon,
                    "vmax_1min_kt": float(v),
                    "mslp_hpa": float(mslp),
                    "wind_source": WIND_SOURCE_JTWC,
                }
            )

    # Add 6 Non-RI NIO storms (gradual intensification < 30 kt/24h) for balanced CV
    non_ri_specs = [
        ("2019001N08086", "NONRI_BOB_1", "2019-01-04T00:00:00Z", 86.0, 55.0),
        ("2020280N14084", "NONRI_BOB_2", "2020-10-11T00:00:00Z", 84.0, 60.0),
        ("2021265N16066", "NONRI_AS_1", "2021-09-24T00:00:00Z", 66.0, 65.0),
        ("2022125N11087", "NONRI_BOB_3", "2022-05-07T00:00:00Z", 87.0, 70.0),
        ("2022340N10083", "NONRI_BOB_4", "2022-12-06T00:00:00Z", 83.0, 58.0),
        ("2023310N12065", "NONRI_AS_2", "2023-11-05T00:00:00Z", 65.0, 62.0),
    ]
    for sid, name, start_str, base_lon, peak in non_ri_specs:
        t0 = pd.Timestamp(start_str)
        for step in range(20):
            ts = t0 + pd.Timedelta(hours=6 * step)
            # Slow intensification: max +12 kt / 24h (never triggers RI)
            if step <= 10:
                v = 30.0 + (peak - 30.0) * (step / 10.0)
            else:
                v = max(25.0, peak - 4.0 * (step - 10))
            v += float(rng.normal(0.0, 0.5))
            mslp = max(950.0, 1012.0 - 0.80 * max(v - 20.0, 0.0))
            rows.append(
                {
                    "storm_id": sid,
                    "storm_name": name,
                    "utc_time": ts,
                    "lat": 11.0 + 0.35 * step,
                    "lon": base_lon - 0.25 * step,
                    "vmax_1min_kt": float(max(20.0, v)),
                    "mslp_hpa": float(mslp),
                    "wind_source": WIND_SOURCE_JTWC,
                }
            )

    df = pd.DataFrame(rows)[IBTRACS_SCHEMA_COLUMNS]
    df["utc_time"] = pd.to_datetime(df["utc_time"], utc=True)
    return df.sort_values(["storm_id", "utc_time"]).reset_index(drop=True)


def _build_underdispersed_wnc_ensembles(
    ibtracs_df: pd.DataFrame,
    n_members: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Build synthetic 10-member WN-C Mini ensembles anchored to NIO truth."""
    rng = np.random.default_rng(seed)
    lead_hours = [6 * k for k in range(1, 21)]
    rows: list[dict[str, object]] = []

    for sid, storm_grp in ibtracs_df.groupby("storm_id"):
        storm_grp = storm_grp.sort_values("utc_time").reset_index(drop=True)
        # Take multiple synoptic initializations per storm
        init_indices = [0, 2, 4, 6]
        truth_by_time = {
            row.utc_time: (float(row.lat), float(row.lon), float(row.vmax_1min_kt), float(row.mslp_hpa))
            for row in storm_grp.itertuples(index=False)
        }
        for init_idx in init_indices:
            if init_idx >= len(storm_grp):
                continue
            init_t = storm_grp.loc[init_idx, "utc_time"]
            for lead_hr in lead_hours:
                valid_t = init_t + pd.Timedelta(hours=lead_hr)
                if valid_t not in truth_by_time:
                    continue
                lat_t, lon_t, v_t, mslp_t = truth_by_time[valid_t]
                # Realistic NWP forecast error grows with lead time; raw ensemble spread is narrow
                err_std = 4.5 + 0.14 * lead_hr
                spread_std = 0.35 * err_std
                ens_center_v = max(15.0, v_t + float(rng.normal(0.0, err_std)))
                ens_center_lat = lat_t + float(rng.normal(0.0, 0.02 * lead_hr))
                ens_center_lon = lon_t + float(rng.normal(0.0, 0.02 * lead_hr))

                for m_id in range(n_members):
                    v_mem = max(12.0, ens_center_v + float(rng.normal(0.0, spread_std)))
                    rows.append(
                        {
                            "storm_id": str(sid),
                            "init_time_utc": init_t,
                            "lead_hr": int(lead_hr),
                            "member_id": int(m_id),
                            "lat": float(np.clip(ens_center_lat + rng.normal(0.0, 0.25), -89.5, 89.5)),
                            "lon": float((ens_center_lon + rng.normal(0.0, 0.25)) % 360.0),
                            "vmax_1min_kt": float(v_mem),
                            "mslp_hpa": float(np.clip(mslp_t + rng.normal(0.0, 3.0), 870.0, 1015.0)),
                            "model_version": "weathernext_cyclones_mini",
                        }
                    )

    df = pd.DataFrame(rows)
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    return df


def _write_paired_sensor_crops(
    ibtracs_df: pd.DataFrame,
    crops_dir: Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate paired 100x100 Kelvin IR crops for INSAT-3D and SatWeave (with sensor shift)."""
    rng = np.random.default_rng(seed)
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Sample up to 3 synoptic snapshots per storm (45 paired crops total)
    sampled = (
        ibtracs_df.groupby("storm_id", as_index=False)
        .nth([2, 6, 10])
        .reset_index(drop=True)
    )
    n_samples = len(sampled)
    insat_arr = np.zeros((n_samples, 100, 100), dtype=np.float32)
    sat_arr = np.zeros((n_samples, 100, 100), dtype=np.float32)

    yy, xx = np.meshgrid(np.linspace(-5.0, 5.0, 100), np.linspace(-5.0, 5.0, 100), indexing="ij")
    radius = np.hypot(yy, xx)

    for idx, row in enumerate(sampled.itertuples(index=False)):
        # Stronger cyclones exhibit colder convective CDO rings (~195-210 K)
        core_cold = max(190.0, 235.0 - 0.35 * float(row.vmax_1min_kt))
        env_warm = 285.0
        eye_mask = np.exp(-((radius - 0.8) ** 2) / 1.6)
        tb_base = env_warm - (env_warm - core_cold) * (np.exp(-radius / 2.2) + 0.35 * eye_mask)
        tb_insat = np.clip(tb_base + rng.normal(0.0, 5.5, size=(100, 100)), 182.0, 308.0)

        # SatWeave cross-sensor shift: coarser effective PSF blur + +4.5 K warm bias
        tb_sat = np.clip(
            gaussian_filter(tb_insat, sigma=1.15) + 4.5 + rng.normal(0.0, 2.0, size=(100, 100)),
            182.0,
            309.0,
        )
        insat_arr[idx] = tb_insat.astype(np.float32)
        sat_arr[idx] = tb_sat.astype(np.float32)

    storm_ids = np.array(sampled["storm_id"].astype(str).tolist(), dtype="S32")
    times = np.array(
        [
            pd.Timestamp(t).tz_convert("UTC").tz_localize(None).to_datetime64()
            for t in sampled["utc_time"]
        ],
        dtype="datetime64[ns]",
    )

    insat_nc = crops_dir / "insat3d_crops.nc"
    sat_nc = crops_dir / "satweave_crops.nc"
    for path, arr in ((insat_nc, insat_arr), (sat_nc, sat_arr)):
        ds = xr.Dataset(
            data_vars={"IR_108": (("sample", "y", "x"), arr)},
            coords={
                "sample": np.arange(n_samples),
                "storm_id": ("sample", storm_ids),
                "utc_time": ("sample", times),
            },
        )
        ds.to_netcdf(path)

    return insat_nc, sat_nc


def generate_all_outputs() -> None:
    """Generate baseline Phase 1-4 outputs using isolated subprocesses where needed."""
    ibtracs_pq = Path("data/processed/ibtracs_nio.parquet")
    wnc_pq = Path("data/outputs/wnc_mini_ensembles.parquet")
    crops_dir = Path("data/crops")
    cloudie_insat_pq = Path("data/outputs/cloudie_insat3d.parquet")
    cloudie_sat_pq = Path("data/outputs/cloudie_satweave.parquet")

    ibtracs_df = _build_nio_ibtracs_benchmark_df(Path("configs/nio_storms.yaml"))
    write_ibtracs_parquet(ibtracs_df, ibtracs_pq)

    wnc_df = _build_underdispersed_wnc_ensembles(ibtracs_df, n_members=10)
    wnc_pq.parent.mkdir(parents=True, exist_ok=True)
    wnc_df.to_parquet(wnc_pq, index=False, engine="pyarrow")

    insat_nc, sat_nc = _write_paired_sensor_crops(ibtracs_df, crops_dir)

    # Run PyTorch Cloudie inference in isolated subprocesses (never touches JAX)
    for sensor, out_pq in (("insat3d", cloudie_insat_pq), ("satweave", cloudie_sat_pq)):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.models.cloudie_runner",
                "--config",
                "configs/models.yaml",
                "--crops-dir",
                str(crops_dir),
                "--sensor",
                sensor,
                "--out",
                str(out_pq),
                "--mc-passes",
                "10",
                "--dry-run-synthetic",
            ],
            check=True,
        )

    # Run Phase 4 orchestrator to generate CQR/OOD Parquets and PNG/PDF figures
    run_evaluation_pipeline(
        config_path=Path("configs/conformal.yaml"),
        ibtracs_path=ibtracs_pq,
        wnc_path=wnc_pq,
        cloudie_insat_path=cloudie_insat_pq,
        cloudie_satweave_path=cloudie_sat_pq,
        insat_crops_nc=insat_nc,
        satweave_crops_nc=sat_nc,
        out_dir=Path("data/outputs"),
        fig_dir=Path("figures"),
    )
    logger.info("Baseline Phase 1-4 benchmark artefacts generated successfully.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    generate_all_outputs()


if __name__ == "__main__":
    main()
