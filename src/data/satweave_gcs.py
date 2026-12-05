"""Lazy SatWeave GCS Zarr reader and storm-centered infrared crop extractor."""

from __future__ import annotations

import logging
from typing import Final

import gcsfs
import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)

DEFAULT_SATWEAVE_URI: Final[str] = "gs://satweave-public/satweave_01deg.zarr"
DEFAULT_GRID_RES_DEG: Final[float] = 0.1
TB_MIN_KELVIN: Final[float] = 180.0
TB_MAX_KELVIN: Final[float] = 310.0


def open_satweave_zarr(
    gcs_uri: str = DEFAULT_SATWEAVE_URI,
    token: str = "anon",
    consolidated: bool = True,
) -> xr.Dataset:
    """Open a SatWeave Zarr store lazily via anonymous GCS streaming."""
    logger.info("Opening SatWeave Zarr store lazily: %s (token=%s)", gcs_uri, token)
    fs = gcsfs.GCSFileSystem(token=token)
    mapper = fs.get_mapper(gcs_uri)
    try:
        return xr.open_zarr(mapper, consolidated=consolidated)
    except KeyError:
        if not consolidated:
            raise
        logger.warning("Consolidated Zarr metadata missing for %s; retrying consolidated=False", gcs_uri)
        return xr.open_zarr(mapper, consolidated=False)


def _resolve_coord_name(ds: xr.Dataset, candidates: tuple[str, ...], kind: str) -> str:
    """Find the first matching coordinate or dimension name on an xarray Dataset."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"Dataset missing {kind} coordinate; tried {candidates}, found {list(ds.coords)}")


def _to_naive_utc_datetime64(timestamp_utc: pd.Timestamp | str) -> np.datetime64:
    """Convert timestamp to timezone-naive UTC numpy datetime64[ns] for xarray indexing."""
    ts = pd.Timestamp(timestamp_utc)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_datetime64()


def _centered_window_slice(
    coord_values: np.ndarray,
    center: float,
    n_pixels: int,
    axis_name: str,
) -> slice:
    """Compute an exact n_pixels index slice centered on `center` along a 1D grid axis."""
    if coord_values.size < n_pixels:
        raise ValueError(
            f"Axis '{axis_name}' has {coord_values.size} grid points, fewer than required {n_pixels}"
        )

    center_idx = int(np.argmin(np.abs(coord_values - center)))
    half = n_pixels // 2
    start = center_idx - half
    end = start + n_pixels

    if start < 0 or end > coord_values.size:
        raise ValueError(
            f"Storm center {center:.2f} on axis '{axis_name}' "
            f"[{float(coord_values[0]):.2f}, {float(coord_values[-1]):.2f}] "
            f"cannot fit a full {n_pixels}-pixel crop without out-of-bounds truncation"
        )
    return slice(start, end)


def validate_brightness_temperature(
    tb_array: xr.DataArray,
    min_k: float = TB_MIN_KELVIN,
    max_k: float = TB_MAX_KELVIN,
) -> float:
    """Validate Tb values lie within [min_k, max_k] K (ignoring NaNs) and return NaN fraction."""
    values = np.asarray(tb_array.values, dtype=np.float64)
    nan_mask = np.isnan(values)
    nan_fraction = float(nan_mask.mean()) if values.size > 0 else 1.0
    logger.info("Extracted crop shape=%s, NaN fraction=%.4f", values.shape, nan_fraction)
    if nan_fraction > 0.0:
        logger.warning("Crop contains %.2f%% NaN pixels", nan_fraction * 100.0)

    valid = values[~nan_mask]
    if valid.size > 0:
        vmin = float(valid.min())
        vmax = float(valid.max())
        if vmin < min_k or vmax > max_k:
            raise ValueError(
                f"Brightness temperature out of physical bounds [{min_k}, {max_k}] K: "
                f"observed min={vmin:.2f} K, max={vmax:.2f} K"
            )
    return nan_fraction


def extract_storm_crop(
    ds: xr.Dataset,
    center_lat: float,
    center_lon: float,
    timestamp_utc: pd.Timestamp | str,
    channel: str = "IR_108",
    box_deg: float = 10.0,
) -> xr.DataArray:
    """Extract a storm-centered (100, 100) DataArray from a 0.1-deg SatWeave Dataset.

    Validates that non-NaN brightness temperatures lie strictly within [180.0, 310.0] K.
    """
    if channel not in ds.data_vars:
        raise KeyError(f"Channel '{channel}' not found in dataset variables: {list(ds.data_vars)}")

    time_dim = _resolve_coord_name(ds, ("time", "valid_time"), "time")
    lat_dim = _resolve_coord_name(ds, ("latitude", "lat"), "latitude")
    lon_dim = _resolve_coord_name(ds, ("longitude", "lon"), "longitude")

    lat_vals = np.asarray(ds[lat_dim].values, dtype=np.float64)
    lon_vals = np.asarray(ds[lon_dim].values, dtype=np.float64)
    if lat_vals.size < 2 or lon_vals.size < 2:
        raise ValueError("Latitude and longitude coordinates must each have at least 2 points")

    dlat = float(np.median(np.abs(np.diff(lat_vals))))
    dlon = float(np.median(np.abs(np.diff(lon_vals))))
    n_lat = int(round(box_deg / dlat))
    n_lon = int(round(box_deg / dlon))

    lat_slice = _centered_window_slice(lat_vals, float(center_lat), n_lat, lat_dim)
    lon_slice = _centered_window_slice(lon_vals, float(center_lon), n_lon, lon_dim)

    target_time = _to_naive_utc_datetime64(timestamp_utc)
    time_coord = ds[time_dim].values
    if np.issubdtype(time_coord.dtype, np.datetime64):
        sel_time = target_time
    else:
        sel_time = pd.Timestamp(target_time).tz_localize("UTC")

    crop = (
        ds[channel]
        .sel({time_dim: sel_time}, method="nearest")
        .isel({lat_dim: lat_slice, lon_dim: lon_slice})
        .compute()
    )

    # Ensure canonical ascending lat/lon order and 2D (lat, lon) shape
    if lat_vals[1] < lat_vals[0]:
        crop = crop.isel({lat_dim: slice(None, None, -1)})
    if lon_vals[1] < lon_vals[0]:
        crop = crop.isel({lon_dim: slice(None, None, -1)})

    crop = crop.transpose(lat_dim, lon_dim)
    expected_shape = (n_lat, n_lon)
    if crop.shape != expected_shape:
        raise ValueError(f"Expected crop shape {expected_shape}, got {crop.shape}")

    validate_brightness_temperature(crop)
    return crop


def create_synthetic_satweave_dataset(
    lat_min: float = 0.0,
    lat_max: float = 30.0,
    lon_min: float = 50.0,
    lon_max: float = 100.0,
    times: list[str] | None = None,
    channel: str = "IR_108",
    seed: int = 42,
) -> xr.Dataset:
    """Build an in-memory 0.1-deg SatWeave-like xarray Dataset for offline tests and smoke runs."""
    rng = np.random.default_rng(seed)
    lats = np.round(np.arange(lat_min, lat_max + 1e-9, DEFAULT_GRID_RES_DEG), 4)
    lons = np.round(np.arange(lon_min, lon_max + 1e-9, DEFAULT_GRID_RES_DEG), 4)
    if times is None:
        times = ["2023-05-12T00:00:00", "2023-05-12T06:00:00", "2023-06-11T06:00:00"]
    time_coords = pd.to_datetime(times).to_numpy(dtype="datetime64[ns]")

    tb = rng.uniform(205.0, 295.0, size=(len(time_coords), len(lats), len(lons))).astype(np.float32)
    return xr.Dataset(
        data_vars={channel: (("time", "latitude", "longitude"), tb, {"units": "K"})},
        coords={"time": time_coords, "latitude": lats, "longitude": lons},
    )
