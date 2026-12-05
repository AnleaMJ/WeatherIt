"""Phase 1 Verification Gate tests for IBTrACS loading, SatWeave cropping, and synoptic alignment."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.data.aligner import (
    create_storm_folds,
    is_synoptic_utc,
    iter_storm_folds,
    run_smoke_pipeline,
    snap_dataframe_to_synoptic,
    snap_to_synoptic_utc,
)
from src.data.ibtracs_loader import (
    IBTRACS_SCHEMA_COLUMNS,
    WIND_SOURCE_IMD,
    WIND_SOURCE_JTWC,
    WIND_SOURCE_MISSING,
    convert_imd_3min_to_1min,
    load_ibtracs,
    load_storm_configs,
    write_ibtracs_parquet,
)
from src.data.satweave_gcs import (
    create_synthetic_satweave_dataset,
    extract_storm_crop,
    open_satweave_zarr,
)


def test_convert_imd_3min_to_1min_accuracy_and_nans() -> None:
    """Verify WMO 0.88 conversion factor, NaN/None handling, and negative rejection."""
    assert convert_imd_3min_to_1min(88.0) == pytest.approx(100.0, rel=1e-9)
    assert convert_imd_3min_to_1min(0.0) == pytest.approx(0.0)
    assert convert_imd_3min_to_1min(110.0) == pytest.approx(110.0 / 0.88, rel=1e-9)

    assert math.isnan(convert_imd_3min_to_1min(float("nan")))
    assert math.isnan(convert_imd_3min_to_1min(np.nan))
    assert math.isnan(convert_imd_3min_to_1min(None))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="negative"):
        convert_imd_3min_to_1min(-5.0)


def test_ibtracs_csv_loader_priority_and_parquet_schema(tmp_path: Path) -> None:
    """Verify IBTrACS CSV parsing (with units row), BASIN==NI filter, wind fallback, and Parquet."""
    csv_path = tmp_path / "ibtracs_sample.csv"
    csv_content = "\n".join(
        [
            "SID,SEASON,BASIN,NAME,ISO_TIME,LAT,LON,USA_WIND,USA_PRES,NEWDELHI_WIND,NEWDELHI_PRES",
            " ,Year, , ,YYYY-MM-DD HH:MM:SS,degrees_north,degrees_east,kts,mb,kts,mb",
            "2023131N11088,2023,NI,MOCHA,2023-05-12 00:00:00,13.2,88.1,95,965,80,970",
            "2023156N10067,2023,NI,BIPARJOY,2023-06-11 06:00:00,17.5,67.4, , ,88,968",
            "2023156N10067,2023,NI,BIPARJOY,2023-06-11 12:00:00,18.0,67.5, , , , ",
            "2023001S10100,2023,SI,OTHER,2023-01-01 00:00:00,-10.0,100.0,50,990, , ",
        ]
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    df = load_ibtracs(csv_path, basin="NI")
    assert list(df.columns) == IBTRACS_SCHEMA_COLUMNS
    assert len(df) == 3
    assert set(df["storm_id"]) == {"2023131N11088", "2023156N10067"}

    # Row 0: MOCHA uses JTWC/USA 1-min directly
    mocha_row = df.loc[df["storm_id"] == "2023131N11088"].iloc[0]
    assert mocha_row["vmax_1min_kt"] == pytest.approx(95.0)
    assert mocha_row["wind_source"] == WIND_SOURCE_JTWC
    assert mocha_row["mslp_hpa"] == pytest.approx(965.0)

    # Row 1: BIPARJOY falls back to IMD 3-min converted via / 0.88
    bip_rows = df.loc[df["storm_id"] == "2023156N10067"].reset_index(drop=True)
    assert bip_rows.loc[0, "vmax_1min_kt"] == pytest.approx(100.0)
    assert bip_rows.loc[0, "wind_source"] == WIND_SOURCE_IMD
    assert bip_rows.loc[0, "mslp_hpa"] == pytest.approx(968.0)

    # Row 2: Missing both winds recorded cleanly
    assert math.isnan(bip_rows.loc[1, "vmax_1min_kt"])
    assert bip_rows.loc[1, "wind_source"] == WIND_SOURCE_MISSING

    pq_path = write_ibtracs_parquet(df, tmp_path / "nio_tracks.parquet")
    assert pq_path.exists()
    roundtrip = pd.read_parquet(pq_path)
    assert list(roundtrip.columns) == IBTRACS_SCHEMA_COLUMNS
    assert len(roundtrip) == 3


def test_nio_storms_config_loads_mocha_and_biparjoy() -> None:
    """Verify configs/nio_storms.yaml parses with Mocha, Biparjoy, and NIO RI storms."""
    storms = load_storm_configs(Path("configs/nio_storms.yaml"))
    by_name = {s.name: s for s in storms}
    assert {"MOCHA", "BIPARJOY"}.issubset(by_name.keys())
    assert by_name["MOCHA"].season == 2023
    assert by_name["BIPARJOY"].season == 2023
    assert all(s.basin == "NI" and 2019 <= s.season <= 2025 for s in storms)


def test_synoptic_utc_snapping_and_rejection() -> None:
    """Verify 6-hourly UTC snapping and off-cycle rejection."""
    assert is_synoptic_utc("2023-05-12T06:00:00Z")
    assert not is_synoptic_utc("2023-05-12T03:00:00Z")

    # Snaps to nearest 00/06/12/18 UTC
    snapped_down = snap_to_synoptic_utc("2023-05-12T01:45:00Z")
    assert snapped_down == pd.Timestamp("2023-05-12T00:00:00Z")

    snapped_up = snap_to_synoptic_utc("2023-05-12T04:15:00Z")
    assert snapped_up == pd.Timestamp("2023-05-12T06:00:00Z")

    # Converts non-UTC timezone (e.g. IST +05:30 -> 00:00 UTC)
    snapped_ist = snap_to_synoptic_utc("2023-05-12T05:30:00+05:30")
    assert snapped_ist == pd.Timestamp("2023-05-12T00:00:00Z")

    # Rejects off-cycle timestamp exceeding tolerance
    with pytest.raises(ValueError, match="exceeding tolerance"):
        snap_to_synoptic_utc("2023-05-12T03:00:00Z", max_offset_minutes=60)

    df = pd.DataFrame(
        {
            "storm_id": ["S1", "S1", "S1"],
            "utc_time": [
                "2023-05-12T00:00:00Z",
                "2023-05-12T01:30:00Z",
                "2023-05-12T06:00:00Z",
            ],
            "lat": [13.0, 13.1, 13.5],
        }
    )
    rejected = snap_dataframe_to_synoptic(df, mode="reject")
    assert len(rejected) == 2
    assert all(is_synoptic_utc(ts) for ts in rejected["utc_time"])

    snapped_df = snap_dataframe_to_synoptic(df, mode="snap")
    assert len(snapped_df) == 2
    assert snapped_df.loc[0, "lat"] == pytest.approx(13.0)


def test_extract_storm_crop_shape_and_tb_bounds() -> None:
    """Verify (100, 100) crop shape on 0.1-deg grid and ValueError outside [180, 310] K."""
    ds = create_synthetic_satweave_dataset()
    # Inject benign NaNs within valid Tb range to verify NaN tolerance
    ds["IR_108"].values[0, 120:125, 220:225] = np.nan

    crop = extract_storm_crop(
        ds,
        center_lat=15.0,
        center_lon=75.0,
        timestamp_utc="2023-05-12T00:00:00Z",
        channel="IR_108",
        box_deg=10.0,
    )
    assert isinstance(crop, xr.DataArray)
    assert crop.shape == (100, 100)

    # Descending latitude grid must also yield exact (100, 100)
    ds_desc = ds.isel(latitude=slice(None, None, -1))
    crop_desc = extract_storm_crop(
        ds_desc,
        center_lat=15.0,
        center_lon=75.0,
        timestamp_utc="2023-05-12T00:00:00Z",
    )
    assert crop_desc.shape == (100, 100)

    # Out-of-bounds cold Tb (< 180 K) must raise ValueError
    ds_cold = ds.copy(deep=True)
    ds_cold["IR_108"].values[0, 150, 250] = 175.0
    with pytest.raises(ValueError, match="out of physical bounds"):
        extract_storm_crop(
            ds_cold,
            center_lat=15.0,
            center_lon=75.0,
            timestamp_utc="2023-05-12T00:00:00Z",
        )

    # Out-of-bounds warm Tb (> 310 K) must raise ValueError
    ds_hot = ds.copy(deep=True)
    ds_hot["IR_108"].values[0, 150, 250] = 315.5
    with pytest.raises(ValueError, match="out of physical bounds"):
        extract_storm_crop(
            ds_hot,
            center_lat=15.0,
            center_lon=75.0,
            timestamp_utc="2023-05-12T00:00:00Z",
        )


def test_open_satweave_zarr_offline_mock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify open_satweave_zarr delegates to gcsfs anonymous access using a local Zarr fixture."""
    zarr_dir = tmp_path / "satweave_mock.zarr"
    ds = create_synthetic_satweave_dataset()
    ds.to_zarr(zarr_dir, mode="w")

    captured: dict[str, object] = {}

    class _MockGCSFileSystem:
        def __init__(self, token: str) -> None:
            captured["token"] = token

        def get_mapper(self, uri: str) -> str:
            captured["uri"] = uri
            return str(zarr_dir)

    monkeypatch.setattr("src.data.satweave_gcs.gcsfs.GCSFileSystem", _MockGCSFileSystem)
    opened = open_satweave_zarr("gs://satweave-public/satweave_01deg.zarr", token="anon")
    assert captured["token"] == "anon"
    assert captured["uri"] == "gs://satweave-public/satweave_01deg.zarr"
    assert "IR_108" in opened.data_vars
    opened.close()


def test_create_storm_folds_zero_leakage() -> None:
    """Verify StratifiedGroupKFold produces zero storm_id overlap across all folds."""
    rows: list[dict[str, object]] = []
    # 10 storms across multiple Saffir-Simpson categories, 4 synoptic steps each
    peak_winds = [30.0, 45.0, 65.0, 85.0, 100.0, 120.0, 145.0, 55.0, 75.0, 110.0]
    for idx, peak in enumerate(peak_winds):
        sid = f"2023{100 + idx}N10080"
        for step in range(4):
            rows.append(
                {
                    "storm_id": sid,
                    "utc_time": pd.Timestamp("2023-05-01T00:00:00Z") + pd.Timedelta(hours=6 * step),
                    "vmax_1min_kt": peak - (3 - step) * 5.0,
                }
            )
    df = pd.DataFrame(rows)

    folded = create_storm_folds(df, n_splits=5)
    assert "fold" in folded.columns
    assert folded["fold"].nunique() == 5

    for fold_idx, train_df, val_df in iter_storm_folds(folded):
        train_storms = set(train_df["storm_id"])
        val_storms = set(val_df["storm_id"])
        assert len(val_storms) > 0, f"Fold {fold_idx} validation split is empty"
        assert train_storms.isdisjoint(val_storms), f"Leakage in fold {fold_idx}"

    # Rejects n_splits > unique storms
    with pytest.raises(ValueError, match="unique storms"):
        create_storm_folds(df.loc[df["storm_id"].isin(["2023100N10080", "2023101N10080"])], n_splits=5)


def test_smoke_pipeline_and_framework_isolation() -> None:
    """Verify offline smoke pipeline passes and neither jax nor torch is imported."""
    run_smoke_pipeline(Path("configs/nio_storms.yaml"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.data.aligner, src.data.ibtracs_loader, src.data.satweave_gcs; "
            "assert 'jax' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=True,
    )
