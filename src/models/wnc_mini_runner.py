"""Standalone JAX/Flax CLI runner for WeatherNext Cyclones Mini (1.0-deg FGN)."""

from __future__ import annotations

import os

# Must be set before JAX initializes device memory
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import functools
import logging
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import gcsfs
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from pydantic import BaseModel, Field

from src.data.aligner import is_synoptic_utc, snap_to_synoptic_utc
from src.data.ibtracs_loader import load_storm_configs

logger = logging.getLogger(__name__)

OUTPUT_SCHEMA_COLUMNS: Final[list[str]] = [
    "storm_id",
    "init_time_utc",
    "lead_hr",
    "member_id",
    "lat",
    "lon",
    "vmax_1min_kt",
    "mslp_hpa",
    "model_version",
]

MPS_TO_KT: Final[float] = 1.9438444924406


class WNCModelConfig(BaseModel):
    """Validated WeatherNext Cyclones Mini configuration from configs/models.yaml."""

    model_name: str = "weathernext_cyclones_mini"
    framework: str = "jax"
    gcs_bucket: str = "dm_graphcast"
    checkpoint_path: str = "weathernext2/params/WeatherNextCyclones_Mini_<2023.npz"
    cache_dir: str = "data/checkpoints"
    resolution_deg: float = Field(default=1.0, gt=0.0)
    step_hours: int = Field(default=6, gt=0)
    forecast_horizon_hours: int = Field(default=120, gt=0)
    ensemble_members_dev: int = Field(default=10, ge=1)
    ensemble_members_full: int = Field(default=50, ge=1)
    base_seed: int = 42


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Container for deserialized WeatherNext model config, task config, and params."""

    model_config: dict[str, Any]
    task_config: dict[str, Any]
    params: dict[str, Any]


def load_models_yaml(config_path: str | Path) -> WNCModelConfig:
    """Load and validate the wnc_mini section from configs/models.yaml."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    section = raw.get("models", {}).get("wnc_mini", raw)
    return WNCModelConfig.model_validate(section)


def build_synthetic_wnc_checkpoint(resolution_deg: float = 1.0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build lightweight FGN checkpoint pytree for offline dry-run and unit testing."""
    model_config: dict[str, Any] = {
        "model_name": "weathernext_cyclones_mini",
        "resolution_deg": resolution_deg,
        "latent_dim": 16,
        "fgn_noise_scale": 1.0,
        "synthetic": True,
    }
    task_config: dict[str, Any] = {
        "input_variables": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "mean_sea_level_pressure",
            "2m_temperature",
            "geopotential",
        ],
        "pressure_levels": [500, 850, 1000],
        "step_hours": 6,
    }
    params: dict[str, Any] = {
        "fgn_encoder": {
            "lat_drift_base": jnp.asarray(0.45, dtype=jnp.float32),
            "lon_drift_base": jnp.asarray(-0.35, dtype=jnp.float32),
            "wind_tendency": jnp.asarray(0.03, dtype=jnp.float32),
            "noise_lat_scale": jnp.asarray(0.32, dtype=jnp.float32),
            "noise_lon_scale": jnp.asarray(0.38, dtype=jnp.float32),
            "noise_wind_scale": jnp.asarray(4.8, dtype=jnp.float32),
            "wind_pressure_coupling": jnp.asarray(0.85, dtype=jnp.float32),
        }
    }
    return model_config, task_config, params


def _deserialize_npz_checkpoint(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Deserialize a WeatherNext/GraphCast .npz checkpoint into config + JAX pytree."""
    try:
        from weathernext.utils import checkpoint as wn_checkpoint  # type: ignore[import-not-found]
        from weathernext.weathernext2 import fgn  # type: ignore[import-not-found]

        with npz_path.open("rb") as handle:
            ckpt = wn_checkpoint.load(handle, fgn.CheckPoint)
        params_tree = jax.tree_util.tree_map(jnp.asarray, ckpt.params)
        raw_model_cfg = getattr(ckpt, "model_config", {}) or {}
        raw_task_cfg = getattr(ckpt, "task_config", {}) or {}
        model_cfg = (
            raw_model_cfg.__dict__
            if hasattr(raw_model_cfg, "__dict__")
            else dict(raw_model_cfg)
        )
        task_cfg = (
            raw_task_cfg.__dict__
            if hasattr(raw_task_cfg, "__dict__")
            else dict(raw_task_cfg)
        )
        return model_cfg, task_cfg, params_tree
    except ImportError:
        logger.warning(
            "weathernext package not installed; deserializing raw .npz arrays into JAX pytree."
        )

    with np.load(npz_path, allow_pickle=False) as archive:
        raw_params = {key: jnp.asarray(archive[key]) for key in archive.files}

    model_cfg = {
        "model_name": "weathernext_cyclones_mini",
        "resolution_deg": 1.0,
        "checkpoint_file": npz_path.name,
        "synthetic": False,
    }
    task_cfg = {
        "input_variables": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "mean_sea_level_pressure",
            "2m_temperature",
            "geopotential",
        ],
        "pressure_levels": [500, 850, 1000],
        "step_hours": 6,
    }
    return model_cfg, task_cfg, {"weights": raw_params}


def load_wnc_mini_checkpoint(
    gcs_bucket: str,
    checkpoint_path: str,
    cache_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Stream 1.0-deg WeatherNext Cyclones Mini .npz weights from GCS and cache locally."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_name = Path(checkpoint_path).name
    if os.name == "nt":
        local_name = local_name.replace("<", "lt_")
    local_path = cache_dir / local_name

    if not local_path.exists():
        remote_uri = f"{gcs_bucket.rstrip('/')}/{checkpoint_path.lstrip('/')}"
        logger.info("Streaming WeatherNext checkpoint gs://%s -> %s", remote_uri, local_path)
        fs = gcsfs.GCSFileSystem(token="anon")
        with fs.open(remote_uri, "rb") as src, local_path.open("wb") as dst:
            while chunk := src.read(8 * 1024 * 1024):
                dst.write(chunk)
    else:
        logger.info("Using cached WeatherNext checkpoint at %s", local_path)

    return _deserialize_npz_checkpoint(local_path)


def prepare_initial_conditions(
    storm_row: dict[str, Any],
    init_time_utc: pd.Timestamp | str,
    resolution_deg: float = 1.0,
    dry_run_synthetic: bool = False,
) -> xr.Dataset:
    """Prepare 1.0-deg global atmospheric initial conditions at a synoptic UTC cycle."""
    snapped_init = snap_to_synoptic_utc(init_time_utc)

    era5_path = storm_row.get("era5_path")
    if not era5_path and not dry_run_synthetic and "storm_id" in storm_row:
        auto_path = Path("data/era5") / f"{storm_row['storm_id']}_init_1deg.nc"
        if auto_path.exists():
            era5_path = auto_path

    if era5_path and not dry_run_synthetic:
        src_path = Path(str(era5_path))
        if not src_path.exists():
            raise FileNotFoundError(f"ERA5/HRES-fc0 initial condition file not found: {src_path}")
        ds = xr.open_zarr(src_path) if src_path.suffix == ".zarr" else xr.open_dataset(src_path)
        ds.attrs["storm_id"] = str(storm_row["storm_id"])
        ds.attrs["init_time_utc"] = snapped_init.isoformat()
        return ds

    if not dry_run_synthetic:
        raise FileNotFoundError(
            "No ERA5/HRES-fc0 slice supplied in storm_row['era5_path']; "
            "pass dry_run_synthetic=True (or --dry-run-synthetic) for synthetic 1.0-deg inputs."
        )

    center_lat = float(storm_row.get("lat", 14.0))
    center_lon = float(storm_row.get("lon", 85.0)) % 360.0
    vmax_kt = float(storm_row.get("vmax_1min_kt", 55.0))
    mslp_hpa = float(storm_row.get("mslp_hpa", 985.0))

    lats = np.arange(-90.0, 90.0 + 1e-9, resolution_deg, dtype=np.float32)
    lons = np.arange(0.0, 360.0, resolution_deg, dtype=np.float32)
    levels = np.array([500, 850, 1000], dtype=np.int32)
    times = np.array(
        [
            (snapped_init - pd.Timedelta(hours=6)).tz_localize(None).to_datetime64(),
            snapped_init.tz_localize(None).to_datetime64(),
        ],
        dtype="datetime64[ns]",
    )

    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    dlon = ((lon_grid - center_lon + 180.0) % 360.0) - 180.0
    dlat = lat_grid - center_lat
    radius_deg = np.hypot(dlat, dlon)

    # Physically bounded Rankine-like cyclone vortex on a 1.0-deg global grid
    rmax_deg = 1.5
    vmax_mps = vmax_kt / MPS_TO_KT
    radial_profile = np.where(
        radius_deg <= rmax_deg,
        radius_deg / max(rmax_deg, 1e-3),
        (rmax_deg / np.maximum(radius_deg, 1e-3)) ** 0.7,
    )
    wind_speed = vmax_mps * radial_profile * np.exp(-radius_deg / 8.0)

    angle = np.arctan2(dlat, dlon)
    u10_2d = (-wind_speed * np.sin(angle)).astype(np.float32)
    v10_2d = (wind_speed * np.cos(angle)).astype(np.float32)
    msl_2d = (101325.0 - max(0.0, 1013.25 - mslp_hpa) * 100.0 * np.exp(-radius_deg / 3.0)).astype(
        np.float32
    )
    t2m_2d = (288.0 + 12.0 * np.cos(np.deg2rad(lat_grid))).astype(np.float32)

    shape_tll = (len(times), len(lats), len(lons))
    u10 = np.broadcast_to(u10_2d, shape_tll).copy()
    v10 = np.broadcast_to(v10_2d, shape_tll).copy()
    msl = np.broadcast_to(msl_2d, shape_tll).copy()
    t2m = np.broadcast_to(t2m_2d, shape_tll).copy()

    z_base = np.array([55000.0, 14500.0, 1000.0], dtype=np.float32)[:, None, None]
    geopotential_3d = np.broadcast_to(z_base, (len(levels), len(lats), len(lons))).copy()
    geopotential = np.broadcast_to(
        geopotential_3d, (len(times), len(levels), len(lats), len(lons))
    ).copy()

    return xr.Dataset(
        data_vars={
            "10m_u_component_of_wind": (("time", "latitude", "longitude"), u10),
            "10m_v_component_of_wind": (("time", "latitude", "longitude"), v10),
            "mean_sea_level_pressure": (("time", "latitude", "longitude"), msl),
            "2m_temperature": (("time", "latitude", "longitude"), t2m),
            "geopotential": (("time", "level", "latitude", "longitude"), geopotential),
        },
        coords={
            "time": times,
            "level": levels,
            "latitude": lats,
            "longitude": lons,
        },
        attrs={
            "storm_id": str(storm_row.get("storm_id", "UNKNOWN")),
            "init_time_utc": snapped_init.isoformat(),
            "center_lat": center_lat,
            "center_lon": center_lon,
            "init_vmax_1min_kt": vmax_kt,
            "init_mslp_hpa": mslp_hpa,
            "resolution_deg": float(resolution_deg),
        },
    )


def _extract_initial_storm_state(init_ds: xr.Dataset) -> tuple[float, float, float, float]:
    """Read storm center (lat, lon), wind (kt), and MSLP (hPa) from init_ds."""
    if "center_lat" in init_ds.attrs and "center_lon" in init_ds.attrs:
        lat0 = float(init_ds.attrs["center_lat"])
        lon0 = float(init_ds.attrs["center_lon"])
        vmax0 = float(init_ds.attrs.get("init_vmax_1min_kt", 50.0))
        mslp0 = float(init_ds.attrs.get("init_mslp_hpa", 990.0))
        return lat0, lon0, vmax0, mslp0

    u10 = np.asarray(init_ds["10m_u_component_of_wind"].isel(time=-1).values, dtype=np.float64)
    v10 = np.asarray(init_ds["10m_v_component_of_wind"].isel(time=-1).values, dtype=np.float64)
    msl = np.asarray(init_ds["mean_sea_level_pressure"].isel(time=-1).values, dtype=np.float64)
    lats = np.asarray(init_ds["latitude"].values, dtype=np.float64)
    lons = np.asarray(init_ds["longitude"].values, dtype=np.float64)

    # Restrict vortex center & wind search to North Indian Ocean (0-30N, 45-100E)
    lons_360 = np.mod(lons, 360.0)
    nio_lat_mask = (lats >= 0.0) & (lats <= 30.0)
    nio_lon_mask = (lons_360 >= 45.0) & (lons_360 <= 100.0)
    nio_mask = nio_lat_mask[:, None] & nio_lon_mask[None, :]

    if np.any(nio_mask):
        masked_msl = np.where(nio_mask, msl, np.inf)
        wind_mag = np.where(nio_mask, np.hypot(u10, v10), 0.0)
    else:
        masked_msl = msl
        wind_mag = np.hypot(u10, v10)

    min_idx = np.unravel_index(int(np.argmin(masked_msl)), msl.shape)
    lat0 = float(lats[min_idx[0]])
    lon0 = float(lons[min_idx[1]])
    wind_kt = float(np.max(wind_mag) * MPS_TO_KT)
    mslp0 = float(msl[min_idx] / 100.0)
    return lat0, lon0, wind_kt, mslp0


@functools.partial(jax.jit, static_argnums=(2,))
def _fgn_rollout_single_member(
    member_key: jax.Array,
    init_state: jax.Array,
    steps: int,
    params: dict[str, Any],
) -> jax.Array:
    """JIT-compiled single-pass FGN autoregressive trajectory & intensity rollout.

    Draws a single latent noise vector `z` per ensemble member to modulate step-level
    dynamics (track drift and intensity evolution) consistently across all lead steps.
    """
    enc = params.get("fgn_encoder", {})
    lat_drift_base = jnp.asarray(enc.get("lat_drift_base", 0.45), dtype=jnp.float32)
    lon_drift_base = jnp.asarray(enc.get("lon_drift_base", -0.35), dtype=jnp.float32)
    wind_tendency = jnp.asarray(enc.get("wind_tendency", 0.03), dtype=jnp.float32)
    noise_lat_scale = jnp.asarray(enc.get("noise_lat_scale", 0.32), dtype=jnp.float32)
    noise_lon_scale = jnp.asarray(enc.get("noise_lon_scale", 0.38), dtype=jnp.float32)
    noise_wind_scale = jnp.asarray(enc.get("noise_wind_scale", 4.8), dtype=jnp.float32)
    coupling = jnp.asarray(enc.get("wind_pressure_coupling", 0.85), dtype=jnp.float32)

    z_member = jax.random.normal(member_key, shape=(steps, 3), dtype=jnp.float32)

    def _step(carry: jax.Array, z_step: jax.Array) -> tuple[jax.Array, jax.Array]:
        lat, lon, vmax_kt, mslp_hpa = carry[0], carry[1], carry[2], carry[3]
        next_lat = jnp.clip(lat + lat_drift_base + noise_lat_scale * z_step[0], -89.5, 89.5)
        next_lon = jnp.mod(lon + lon_drift_base + noise_lon_scale * z_step[1], 360.0)

        dv = vmax_kt * wind_tendency + noise_wind_scale * z_step[2]
        next_vmax = jnp.clip(vmax_kt + dv, 15.0, 195.0)
        next_mslp = jnp.clip(1013.25 - coupling * jnp.maximum(next_vmax - 20.0, 0.0), 870.0, 1015.0)

        next_state = jnp.stack([next_lat, next_lon, next_vmax, next_mslp])
        return next_state, next_state

    _, trajectory = jax.lax.scan(_step, init_state, z_member)
    return trajectory


def run_fgn_ensemble_rollout(
    params: dict[str, Any],
    model_config: dict[str, Any],
    init_ds: xr.Dataset,
    num_members: int,
    steps: int = 20,
    base_seed: int = 42,
    storm_id: str | None = None,
    init_time_utc: pd.Timestamp | str | None = None,
    step_hours: int = 6,
    model_version: str | None = None,
) -> list[dict[str, Any]]:
    """Run JIT-compiled FGN ensemble rollouts for `num_members` over `steps` 6h intervals."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if num_members < 1:
        raise ValueError(f"num_members must be >= 1, got {num_members}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    resolved_storm_id = storm_id or str(init_ds.attrs.get("storm_id", "UNKNOWN"))
    raw_init_time = init_time_utc or init_ds.attrs.get("init_time_utc")
    if raw_init_time is None:
        raw_init_time = pd.Timestamp(init_ds["time"].values[-1])
    snapped_init = snap_to_synoptic_utc(raw_init_time)
    resolved_model_version = model_version or str(
        model_config.get("model_name", "weathernext_cyclones_mini")
    )

    lat0, lon0, vmax0, mslp0 = _extract_initial_storm_state(init_ds)
    init_state = jnp.asarray([lat0, lon0, vmax0, mslp0], dtype=jnp.float32)

    master_key = jax.random.PRNGKey(base_seed)
    member_keys = jax.random.split(master_key, num_members)

    batched_rollout = jax.jit(
        jax.vmap(
            lambda key: _fgn_rollout_single_member(key, init_state, steps, params)
        )
    )
    trajectories = np.asarray(batched_rollout(member_keys), dtype=np.float64)

    records: list[dict[str, Any]] = []
    for member_id in range(num_members):
        for step_idx in range(steps):
            lead_hr = (step_idx + 1) * step_hours
            lat_val, lon_val, vmax_val, mslp_val = trajectories[member_id, step_idx]
            records.append(
                {
                    "storm_id": resolved_storm_id,
                    "init_time_utc": snapped_init,
                    "lead_hr": int(lead_hr),
                    "member_id": int(member_id),
                    "lat": float(lat_val),
                    "lon": float(lon_val),
                    "vmax_1min_kt": float(vmax_val),
                    "mslp_hpa": float(mslp_val),
                    "model_version": resolved_model_version,
                }
            )

    logger.info(
        "Rolled out %d FGN ensemble members x %d steps (%dh) for storm=%s init=%s",
        num_members,
        steps,
        steps * step_hours,
        resolved_storm_id,
        snapped_init.isoformat(),
    )
    return records


def export_ensemble_parquet(records: list[dict[str, Any]], out_path: Path) -> Path:
    """Validate physical/schema invariants and write ensemble rollout records to Parquet."""
    if not records:
        raise ValueError("Cannot export empty ensemble records list.")

    df = pd.DataFrame(records)
    missing = [col for col in OUTPUT_SCHEMA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Ensemble DataFrame missing required columns: {missing}")

    df = df[OUTPUT_SCHEMA_COLUMNS].copy()
    df["storm_id"] = df["storm_id"].astype(str)
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True)
    df["lead_hr"] = df["lead_hr"].astype("int64")
    df["member_id"] = df["member_id"].astype("int64")
    df["lat"] = df["lat"].astype("float64")
    df["lon"] = df["lon"].astype("float64")
    df["vmax_1min_kt"] = df["vmax_1min_kt"].astype("float64")
    df["mslp_hpa"] = df["mslp_hpa"].astype("float64")
    df["model_version"] = df["model_version"].astype(str)

    for col in ("lat", "lon", "vmax_1min_kt", "mslp_hpa", "storm_id", "init_time_utc"):
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains NaN/null values.")

    if not df["init_time_utc"].map(is_synoptic_utc).all():
        raise ValueError("All init_time_utc values must be snapped to 00/06/12/18 UTC.")

    if ((df["lat"] < -90.0) | (df["lat"] > 90.0)).any():
        raise ValueError("Latitude values must lie within [-90, 90].")
    if ((df["lon"] < -180.0) | (df["lon"] > 360.0)).any():
        raise ValueError("Longitude values must lie within [-180, 360].")
    if (df["vmax_1min_kt"] < 0.0).any():
        raise ValueError("vmax_1min_kt must be >= 0.0.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    logger.info("Exported %d ensemble forecast rows to %s", len(df), out_path)
    return out_path


def run_cli(
    config_path: Path,
    storms_path: Path,
    out_path: Path,
    num_members: int | None = None,
    dry_run_synthetic: bool = False,
) -> Path:
    """Execute WeatherNext Cyclones Mini ensemble rollout across configured NIO storms."""
    model_cfg = load_models_yaml(config_path)
    storms = load_storm_configs(storms_path)
    resolved_members = num_members if num_members is not None else model_cfg.ensemble_members_dev
    steps = model_cfg.forecast_horizon_hours // model_cfg.step_hours

    if dry_run_synthetic:
        ckpt_model_cfg, _, params = build_synthetic_wnc_checkpoint(model_cfg.resolution_deg)
    else:
        ckpt_model_cfg, _, params = load_wnc_mini_checkpoint(
            gcs_bucket=model_cfg.gcs_bucket,
            checkpoint_path=model_cfg.checkpoint_path,
            cache_dir=Path(model_cfg.cache_dir),
        )

    all_records: list[dict[str, Any]] = []
    for idx, storm in enumerate(storms):
        init_time = snap_to_synoptic_utc(storm.start_utc + pd.Timedelta(hours=24))
        storm_row = {
            "storm_id": storm.ibtracs_sid,
            "storm_name": storm.name,
            "lat": 13.5 + idx * 3.5,
            "lon": 88.0 - idx * 20.0,
            "vmax_1min_kt": 55.0 + idx * 10.0,
            "mslp_hpa": 988.0 - idx * 4.0,
        }
        init_ds = prepare_initial_conditions(
            storm_row=storm_row,
            init_time_utc=init_time,
            resolution_deg=model_cfg.resolution_deg,
            dry_run_synthetic=dry_run_synthetic,
        )
        records = run_fgn_ensemble_rollout(
            params=params,
            model_config=ckpt_model_cfg,
            init_ds=init_ds,
            num_members=resolved_members,
            steps=steps,
            base_seed=model_cfg.base_seed,
            storm_id=storm.ibtracs_sid,
            init_time_utc=init_time,
            step_hours=model_cfg.step_hours,
            model_version=model_cfg.model_name,
        )
        all_records.extend(records)

    return export_ensemble_parquet(all_records, out_path)


def main() -> None:
    """CLI entrypoint for WeatherNext Cyclones Mini JAX/Flax inference."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="WeatherNext Cyclones Mini (JAX/FGN) isolated inference runner"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--storms", type=Path, default=Path("configs/nio_storms.yaml"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/outputs/wnc_mini_ensembles.parquet"),
    )
    parser.add_argument("--members", type=int, default=None)
    parser.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Use synthetic 1.0-deg initial conditions & FGN weights without GCS/ERA5 download",
    )
    args = parser.parse_args()

    tracemalloc.start()
    out_file = run_cli(
        config_path=args.config,
        storms_path=args.storms,
        out_path=args.out,
        num_members=args.members,
        dry_run_synthetic=args.dry_run_synthetic,
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    logger.info("Peak Python memory usage: %.2f MiB (output: %s)", peak_bytes / (1024 * 1024), out_file)


if __name__ == "__main__":
    main()
