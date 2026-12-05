"""Phase 2 Verification Gate tests for WeatherNext Cyclones Mini (JAX/FGN) runner."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.models.wnc_mini_runner as wnc_runner
from src.data.aligner import is_synoptic_utc
from src.models.wnc_mini_runner import (
    OUTPUT_SCHEMA_COLUMNS,
    build_synthetic_wnc_checkpoint,
    export_ensemble_parquet,
    load_models_yaml,
    load_wnc_mini_checkpoint,
    prepare_initial_conditions,
    run_fgn_ensemble_rollout,
)


def test_framework_isolation_no_torch() -> None:
    """Verify importing wnc_mini_runner never imports torch and sets XLA preallocate."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys, src.models.wnc_mini_runner; "
            "assert 'torch' not in sys.modules and 'jax' in sys.modules; "
            "assert os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') == 'false'",
        ],
        check=True,
    )


def test_prng_determinism_and_ensemble_diversity() -> None:
    """Verify same base_seed is bit-identical while distinct member_ids have non-zero spread."""
    model_cfg, _, params = build_synthetic_wnc_checkpoint(resolution_deg=1.0)
    storm_row = {
        "storm_id": "2023131N11088",
        "lat": 13.5,
        "lon": 88.0,
        "vmax_1min_kt": 65.0,
        "mslp_hpa": 982.0,
    }
    init_ds = prepare_initial_conditions(
        storm_row=storm_row,
        init_time_utc="2023-05-11T02:00:00Z",  # off-cycle -> snapped to 00:00 UTC
        resolution_deg=1.0,
        dry_run_synthetic=True,
    )

    records_a = run_fgn_ensemble_rollout(
        params=params,
        model_config=model_cfg,
        init_ds=init_ds,
        num_members=6,
        steps=10,
        base_seed=42,
    )
    records_b = run_fgn_ensemble_rollout(
        params=params,
        model_config=model_cfg,
        init_ds=init_ds,
        num_members=6,
        steps=10,
        base_seed=42,
    )

    df_a = pd.DataFrame(records_a)
    df_b = pd.DataFrame(records_b)
    pd.testing.assert_frame_equal(df_a, df_b)

    # Different members must yield non-zero spread in track & wind
    final_lead = df_a[df_a["lead_hr"] == 60]
    assert len(final_lead) == 6
    assert final_lead["vmax_1min_kt"].std() > 0.0
    assert final_lead["lat"].std() > 0.0
    assert final_lead["lon"].std() > 0.0

    # Different base_seed yields distinct forecasts
    records_c = run_fgn_ensemble_rollout(
        params=params,
        model_config=model_cfg,
        init_ds=init_ds,
        num_members=6,
        steps=10,
        base_seed=99,
    )
    df_c = pd.DataFrame(records_c)
    assert not np.allclose(df_a["vmax_1min_kt"].to_numpy(), df_c["vmax_1min_kt"].to_numpy())


def test_output_parquet_contract_and_validation(tmp_path: Path) -> None:
    """Verify 9-column Parquet contract, row count, zero NaNs, and synoptic init_time_utc."""
    model_cfg, _, params = build_synthetic_wnc_checkpoint(resolution_deg=1.0)
    init_ds = prepare_initial_conditions(
        storm_row={
            "storm_id": "2023156N10067",
            "lat": 17.0,
            "lon": 68.0,
            "vmax_1min_kt": 70.0,
            "mslp_hpa": 978.0,
        },
        init_time_utc="2023-06-11T07:15:00Z",  # snapped to 06:00 UTC
        dry_run_synthetic=True,
    )
    num_members = 4
    steps = 20
    records = run_fgn_ensemble_rollout(
        params=params,
        model_config=model_cfg,
        init_ds=init_ds,
        num_members=num_members,
        steps=steps,
        base_seed=42,
    )
    assert len(records) == num_members * steps

    out_path = export_ensemble_parquet(records, tmp_path / "wnc_test.parquet")
    df = pd.read_parquet(out_path)
    assert list(df.columns) == OUTPUT_SCHEMA_COLUMNS
    assert len(df) == num_members * steps
    assert not df[["lat", "lon", "vmax_1min_kt", "mslp_hpa"]].isna().any().any()
    assert ((df["lat"] >= -90.0) & (df["lat"] <= 90.0)).all()
    assert ((df["lon"] >= -180.0) & (df["lon"] <= 360.0)).all()
    assert (df["vmax_1min_kt"] >= 0.0).all()
    assert df["init_time_utc"].map(is_synoptic_utc).all()

    # Reject out-of-bounds wind speed
    bad = [dict(records[0], vmax_1min_kt=-1.0)]
    with pytest.raises(ValueError, match=">= 0.0"):
        export_ensemble_parquet(bad, tmp_path / "bad.parquet")


def test_load_wnc_mini_checkpoint_streaming_and_caching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify anonymous GCS streaming caches .npz locally and avoids redundant downloads."""
    buf = io.BytesIO()
    np.savez(buf, weight_a=np.ones((2, 2), dtype=np.float32))
    npz_bytes = buf.getvalue()

    open_calls: list[str] = []

    class _MockGCSFileSystem:
        def __init__(self, token: str) -> None:
            assert token == "anon"

        def open(self, uri: str, mode: str) -> io.BytesIO:
            open_calls.append(uri)
            return io.BytesIO(npz_bytes)

    monkeypatch.setattr(wnc_runner.gcsfs, "GCSFileSystem", _MockGCSFileSystem)

    cache_dir = tmp_path / "ckpt_cache"
    model_cfg_1, task_cfg_1, params_1 = load_wnc_mini_checkpoint(
        gcs_bucket="dm_graphcast",
        checkpoint_path="params/WeatherNextCyclones_Mini_2024.npz",
        cache_dir=cache_dir,
    )
    assert len(open_calls) == 1
    assert (cache_dir / "WeatherNextCyclones_Mini_2024.npz").exists()
    assert "weights" in params_1
    assert model_cfg_1["resolution_deg"] == 1.0
    assert "step_hours" in task_cfg_1

    # Second call should read from cache_dir without invoking GCS
    _, _, params_2 = load_wnc_mini_checkpoint(
        gcs_bucket="dm_graphcast",
        checkpoint_path="params/WeatherNextCyclones_Mini_2024.npz",
        cache_dir=cache_dir,
    )
    assert len(open_calls) == 1
    assert np.allclose(np.asarray(params_2["weights"]["weight_a"]), np.ones((2, 2)))


def test_cli_dry_run_synthetic_end_to_end(tmp_path: Path) -> None:
    """Run CLI with --dry-run-synthetic --members 5 and verify Parquet output and isolation."""
    cfg = load_models_yaml(Path("configs/models.yaml"))
    assert cfg.model_name == "weathernext_cyclones_mini"
    assert cfg.gcs_bucket == "dm_graphcast"
    assert cfg.forecast_horizon_hours == 120

    out_pq = tmp_path / "wnc_mini_cli.parquet"
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.models.wnc_mini_runner",
            "--config",
            "configs/models.yaml",
            "--storms",
            "configs/nio_storms.yaml",
            "--out",
            str(out_pq),
            "--members",
            "5",
            "--dry-run-synthetic",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "Peak Python memory usage" in proc.stderr or "Peak Python memory usage" in proc.stdout

    df = pd.read_parquet(out_pq)
    assert list(df.columns) == OUTPUT_SCHEMA_COLUMNS
    # 9 NIO storms * 5 members * 20 steps (120h / 6h) = 900 rows
    assert len(df) == 9 * 5 * 20
    assert {"2023129N08091", "2023156N10067", "2020136N10088"}.issubset(set(df["storm_id"]))
    assert df["lead_hr"].max() == 120
