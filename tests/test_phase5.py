"""Phase 5 Verification Gate tests: demo bundle, headless Colab notebook, and docs audit."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import nbformat
import pandas as pd
import yaml

from src.pipeline.build_demo_bundle import MAX_BUNDLE_BYTES


def test_demo_bundle_integrity() -> None:
    """Verify data/demo_bundle/ exists, total size < 25 MB, and Parquet files load cleanly."""
    bundle_dir = Path("data/demo_bundle")
    expected_files = [
        "nio_ibtracs_truth.parquet",
        "wnc_mini_ensembles_sample.parquet",
        "cloudie_cross_sensor.parquet",
        "ir_feature_tables.parquet",
    ]
    assert bundle_dir.exists()

    total_bytes = 0
    for fname in expected_files:
        fpath = bundle_dir / fname
        assert fpath.exists(), f"Missing demo bundle file: {fpath}"
        total_bytes += fpath.stat().st_size
        df = pd.read_parquet(fpath)
        assert not df.empty, f"Demo bundle file is empty: {fpath}"
        assert not df.isna().any().any(), f"Demo bundle file contains NaNs: {fpath}"

    assert total_bytes < MAX_BUNDLE_BYTES, (
        f"Demo bundle size {total_bytes / (1024 * 1024):.2f} MB exceeds 25 MB"
    )


def test_notebook_headless_execution(tmp_path: Path) -> None:
    """Execute Colab notebook headlessly via jupyter nbconvert and assert zero cell errors."""
    nb_path = Path("notebooks/01_wnc_nio_recalibration_demo.ipynb")
    assert nb_path.exists()

    out_nb_name = "executed_demo.ipynb"
    env = os.environ.copy()
    env["IPYTHONDIR"] = str(tmp_path / "ipython")
    env["JUPYTER_CONFIG_DIR"] = str(tmp_path / "jupyter_cfg")
    env["JUPYTER_DATA_DIR"] = str(tmp_path / "jupyter_data")
    env["JUPYTER_RUNTIME_DIR"] = str(tmp_path / "jupyter_runtime")

    start_ts = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.timeout=300",
            "--output",
            out_nb_name,
            "--output-dir",
            str(tmp_path),
            str(nb_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    elapsed_sec = time.perf_counter() - start_ts
    assert proc.returncode == 0, f"nbconvert failed ({proc.stderr})"
    assert elapsed_sec < 120.0, f"Notebook took {elapsed_sec:.1f}s (> 120s target)"
    print(f"Notebook headless execution time: {elapsed_sec:.2f}s")

    executed_path = tmp_path / out_nb_name
    assert executed_path.exists()
    with executed_path.open("r", encoding="utf-8") as handle:
        nb = nbformat.read(handle, as_version=4)

    for cell_idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            for output in cell.get("outputs", []):
                assert output.get("output_type") != "error", (
                    f"Cell {cell_idx} raised error: {output.get('ename')}: {output.get('evalue')}"
                )


def test_docs_and_assets_audit() -> None:
    """Verify REPORT.md, README.md, and CITATION.cff are complete with valid figure assets."""
    citation_path = Path("CITATION.cff")
    assert citation_path.exists()
    with citation_path.open("r", encoding="utf-8") as handle:
        cff = yaml.safe_load(handle)
    assert cff["title"].startswith("weathernext-nio-bench")

    forbidden = re.compile(r"\b(TODO|TBD|PLACEHOLDER)\b", re.IGNORECASE)
    img_pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

    report_text = Path("REPORT.md").read_text(encoding="utf-8")
    readme_text = Path("README.md").read_text(encoding="utf-8")

    word_count = len(report_text.split())
    assert 600 <= word_count <= 1600, f"Unexpected REPORT.md word count: {word_count}"

    for doc_name, text in (("REPORT.md", report_text), ("README.md", readme_text)):
        assert not forbidden.search(text), f"Forbidden placeholder token found in {doc_name}"
        local_imgs = [
            m for m in img_pattern.findall(text) if not m.startswith(("http://", "https://"))
        ]
        assert local_imgs, f"No local figure references found in {doc_name}"
        for rel_img in local_imgs:
            img_path = Path(rel_img)
            assert img_path.exists(), f"Missing image referenced in {doc_name}: {rel_img}"
            assert img_path.stat().st_size > 1000, f"Image is empty: {rel_img}"
