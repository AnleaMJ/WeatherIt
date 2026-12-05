"""IBTrACS tropical cyclone track and intensity loader for the North Indian Ocean."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

IMD_WMO_3MIN_TO_1MIN_FACTOR: Final[float] = 0.88
NIO_BASIN_CODE: Final[str] = "NI"
WIND_SOURCE_JTWC: Final[str] = "JTWC_1MIN"
WIND_SOURCE_IMD: Final[str] = "IMD_3MIN_CONVERTED"
WIND_SOURCE_MISSING: Final[str] = "MISSING"

IBTRACS_SCHEMA_COLUMNS: Final[list[str]] = [
    "storm_id",
    "storm_name",
    "utc_time",
    "lat",
    "lon",
    "vmax_1min_kt",
    "mslp_hpa",
    "wind_source",
]

_MISSING_SENTINELS: Final[set[str]] = {"", " ", "NA", "N/A", "NaN", "nan", "MM", "-999", "-999.0"}


class StormConfig(BaseModel):
    """Validated storm configuration entry from configs/nio_storms.yaml."""

    name: str
    season: int = Field(ge=1842, le=2100)
    basin: Literal["NI"] = "NI"
    sub_basin: str | None = None
    ibtracs_sid: str = Field(min_length=5)
    imd_category: str | None = None
    peak_vmax_1min_kt: float | None = None
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    rapid_intensification: bool = False
    ri_confirmed: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _parse_utc_timestamp(cls, value: object) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")


class DynamicFilterConfig(BaseModel):
    """Optional dynamic IBTrACS storm filter for recent seasons."""

    enabled: bool = False
    min_season: int = Field(default=2024, ge=1842, le=2100)
    max_season: int = Field(default=2025, ge=1842, le=2100)
    min_peak_vmax_1min_kt: float = Field(default=64.0, ge=0.0)


class StormCatalogConfig(BaseModel):
    """Root configuration schema for nio_storms.yaml."""

    basin: Literal["NI"] = "NI"
    ibtracs_version: str = "v04r01"
    ri_threshold_kt_24h: float = 30.0
    storms: list[StormConfig] = Field(min_length=1)
    dynamic_filter: DynamicFilterConfig | None = None


def load_storm_catalog(config_path: str | Path) -> StormCatalogConfig:
    """Load and validate full storm catalog including dynamic_filter."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return StormCatalogConfig.model_validate(raw)


def load_storm_configs(config_path: str | Path) -> list[StormConfig]:
    """Load and validate storm entries from a YAML configuration file."""
    catalog = load_storm_catalog(config_path)
    logger.info("Loaded %d storm configs from %s", len(catalog.storms), config_path)
    return catalog.storms


def select_benchmark_storms(
    ibtracs_df: pd.DataFrame,
    catalog: StormCatalogConfig,
) -> pd.DataFrame:
    """Filter standardized NIO IBTrACS rows by curated SIDs plus optional dynamic_filter."""
    curated_sids = {s.ibtracs_sid for s in catalog.storms}
    keep_sids = set(curated_sids)

    if catalog.dynamic_filter is not None and catalog.dynamic_filter.enabled:
        df_tmp = ibtracs_df.copy()
        df_tmp["utc_time"] = pd.to_datetime(df_tmp["utc_time"], utc=True)
        storm_stats = df_tmp.groupby("storm_id", as_index=False).agg(
            season=("utc_time", lambda s: int(s.dt.year.max())),
            peak_vmax=("vmax_1min_kt", "max"),
        )
        dyn = catalog.dynamic_filter
        matched = storm_stats.loc[
            (storm_stats["season"] >= dyn.min_season)
            & (storm_stats["season"] <= dyn.max_season)
            & (storm_stats["peak_vmax"] >= dyn.min_peak_vmax_1min_kt),
            "storm_id",
        ]
        keep_sids.update(matched.astype(str).tolist())

    return ibtracs_df.loc[ibtracs_df["storm_id"].isin(keep_sids)].reset_index(drop=True)


def convert_imd_3min_to_1min(vmax_3min_kt: float) -> float:
    """Convert IMD 3-minute sustained winds (kt) to WMO 1-minute sustained winds (kt).

    Uses the WMO standard conversion factor: vmax_1min_kt = vmax_3min_kt / 0.88.
    Preserves NaNs cleanly and rejects negative wind speeds.
    """
    if vmax_3min_kt is None:
        return float("nan")
    val = float(vmax_3min_kt)
    if math.isnan(val):
        return float("nan")
    if math.isinf(val):
        raise ValueError(f"Wind speed must be finite, got {vmax_3min_kt}")
    if val < 0.0:
        raise ValueError(f"Wind speed cannot be negative, got {vmax_3min_kt}")
    return val / IMD_WMO_3MIN_TO_1MIN_FACTOR


def _decode_str_series(series: pd.Series) -> pd.Series:
    """Normalize string/bytes series into stripped Python strings."""
    return (
        series.apply(
            lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v
        )
        .astype("string")
        .str.strip()
    )


def _to_numeric_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Return first matching column coerced to float64, or all-NaN series if absent."""
    col_map = {col.upper(): col for col in df.columns}
    for name in candidates:
        matched = col_map.get(name.upper())
        if matched is not None:
            cleaned = df[matched].replace(list(_MISSING_SENTINELS), np.nan)
            return pd.to_numeric(cleaned, errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _get_text_series(df: pd.DataFrame, candidates: list[str], default: str = "") -> pd.Series:
    """Return first matching text column normalized as string."""
    col_map = {col.upper(): col for col in df.columns}
    for name in candidates:
        matched = col_map.get(name.upper())
        if matched is not None:
            return _decode_str_series(df[matched]).fillna(default)
    return pd.Series(default, index=df.index, dtype="string")


def _read_ibtracs_csv(path: Path) -> pd.DataFrame:
    """Read an IBTrACS CSV file, skipping the optional second-line units row."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.empty:
        return raw
    first_row_vals = {str(v).strip().lower() for v in raw.iloc[0].values}
    if "degrees_north" in first_row_vals or "kts" in first_row_vals or "mb" in first_row_vals:
        raw = raw.iloc[1:].reset_index(drop=True)
    return raw


def _read_ibtracs_netcdf(path: Path) -> pd.DataFrame:
    """Read an IBTrACS NetCDF file into a flat observation DataFrame."""
    with xr.open_dataset(path) as ds:
        # IBTrACS NetCDF files typically have dimensions (storm, date_time)
        vars_needed = [
            v
            for v in (
                "sid",
                "name",
                "iso_time",
                "time",
                "basin",
                "lat",
                "lon",
                "usa_wind",
                "usa_pres",
                "newdelhi_wind",
                "newdelhi_pres",
                "wmo_wind",
                "wmo_pres",
            )
            if v in ds.variables or v in ds.coords
        ]
        sub = ds[vars_needed]
        # Broadcast 1D storm-level vars (e.g. sid, name) across date_time if present
        if "storm" in sub.dims and "date_time" in sub.dims:
            df = sub.to_dataframe().reset_index()
        else:
            df = sub.to_dataframe().reset_index()
    return df


def standardize_ibtracs_dataframe(
    raw_df: pd.DataFrame,
    basin: str = NIO_BASIN_CODE,
    storm_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Filter raw IBTrACS records to NIO and standardize to the benchmark Parquet schema."""
    if raw_df.empty:
        return pd.DataFrame(columns=IBTRACS_SCHEMA_COLUMNS)

    basin_series = _get_text_series(raw_df, ["BASIN"])
    mask = basin_series == basin

    sid_series = _get_text_series(raw_df, ["SID", "STORM_ID"])
    if storm_ids is not None:
        mask = mask & sid_series.isin(storm_ids)

    filtered = raw_df.loc[mask].copy()
    if filtered.empty:
        logger.warning("No IBTrACS rows matched basin=%s", basin)
        return pd.DataFrame(columns=IBTRACS_SCHEMA_COLUMNS)

    storm_id = _get_text_series(filtered, ["SID", "STORM_ID"]).astype(str)
    storm_name = _get_text_series(filtered, ["NAME", "STORM_NAME"], default="UNNAMED").astype(str)

    time_raw = _get_text_series(filtered, ["ISO_TIME", "UTC_TIME", "TIME"])
    utc_time = pd.to_datetime(time_raw, utc=True, errors="coerce")

    lat = _to_numeric_series(filtered, ["LAT", "LATITUDE"])
    lon = _to_numeric_series(filtered, ["LON", "LONGITUDE"])

    usa_wind = _to_numeric_series(filtered, ["USA_WIND"])
    imd_wind = _to_numeric_series(filtered, ["NEWDELHI_WIND", "IMD_WIND"])
    wmo_wind = _to_numeric_series(filtered, ["WMO_WIND"])

    # In IBTrACS NIO, WMO_WIND mirrors IMD 3-min when NEWDELHI_WIND is absent.
    imd_fallback = imd_wind.where(imd_wind.notna(), wmo_wind)

    has_usa = usa_wind.notna() & (usa_wind >= 0.0)
    has_imd = (~has_usa) & imd_fallback.notna() & (imd_fallback >= 0.0)

    converted_imd = imd_fallback.map(convert_imd_3min_to_1min)
    vmax_1min_kt = np.where(has_usa, usa_wind, np.where(has_imd, converted_imd, np.nan))
    wind_source = np.where(
        has_usa,
        WIND_SOURCE_JTWC,
        np.where(has_imd, WIND_SOURCE_IMD, WIND_SOURCE_MISSING),
    )

    usa_pres = _to_numeric_series(filtered, ["USA_PRES"])
    imd_pres = _to_numeric_series(filtered, ["NEWDELHI_PRES", "IMD_PRES"])
    wmo_pres = _to_numeric_series(filtered, ["WMO_PRES"])
    mslp_hpa = usa_pres.where(usa_pres.notna(), imd_pres.where(imd_pres.notna(), wmo_pres))

    out = pd.DataFrame(
        {
            "storm_id": storm_id.to_numpy(),
            "storm_name": storm_name.to_numpy(),
            "utc_time": utc_time.array,
            "lat": lat.to_numpy(dtype="float64"),
            "lon": lon.to_numpy(dtype="float64"),
            "vmax_1min_kt": vmax_1min_kt.astype("float64"),
            "mslp_hpa": mslp_hpa.to_numpy(dtype="float64"),
            "wind_source": wind_source,
        }
    )
    out["utc_time"] = pd.to_datetime(out["utc_time"], utc=True)
    out = out.dropna(subset=["storm_id", "utc_time", "lat", "lon"]).reset_index(drop=True)
    out = out.sort_values(["storm_id", "utc_time"]).reset_index(drop=True)

    logger.info(
        "Standardized %d IBTrACS rows across %d storms (JTWC=%d, IMD_converted=%d, missing=%d)",
        len(out),
        out["storm_id"].nunique(),
        int((out["wind_source"] == WIND_SOURCE_JTWC).sum()),
        int((out["wind_source"] == WIND_SOURCE_IMD).sum()),
        int((out["wind_source"] == WIND_SOURCE_MISSING).sum()),
    )
    return out[IBTRACS_SCHEMA_COLUMNS]


def load_ibtracs(
    source_path: str | Path,
    basin: str = NIO_BASIN_CODE,
    storm_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Load an IBTrACS CSV or NetCDF file and return a standardized NIO DataFrame."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"IBTrACS file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw_df = _read_ibtracs_csv(path)
    elif suffix in {".nc", ".nc4", ".netcdf"}:
        raw_df = _read_ibtracs_netcdf(path)
    else:
        raise ValueError(f"Unsupported IBTrACS file extension '{suffix}'; expected .csv or .nc")

    return standardize_ibtracs_dataframe(raw_df, basin=basin, storm_ids=storm_ids)


def write_ibtracs_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Validate schema columns and persist standardized IBTrACS data to Parquet."""
    missing = [col for col in IBTRACS_SCHEMA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required schema columns: {missing}")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[IBTRACS_SCHEMA_COLUMNS].to_parquet(path, index=False, engine="pyarrow")
    logger.info("Wrote %d IBTrACS rows to %s", len(df), path)
    return path
