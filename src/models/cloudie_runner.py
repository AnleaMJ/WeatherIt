"""Standalone PyTorch CLI runner for Cloudie cross-sensor TC intensity inference."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models
import xarray as xr
import yaml
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field

from src.data.aligner import snap_to_synoptic_utc

logger = logging.getLogger(__name__)

CLOUDIE_SCHEMA_COLUMNS: Final[list[str]] = [
    "storm_id",
    "utc_time",
    "sensor",
    "vmax_pred_1min_kt",
    "mc_std_kt",
    "model_arch",
]

TB_MIN_K: Final[float] = 180.0
TB_MAX_K: Final[float] = 310.0


class CloudieConfig(BaseModel):
    """Validated Cloudie configuration from configs/models.yaml."""

    hf_repo_id: str = "Anlea/cloudie-weights"
    arch: str = "resnet18"
    mc_dropout_passes: int = Field(default=20, ge=1)
    input_size: tuple[int, int] = (100, 100)
    checkpoint_filename: str = "cloudie_resnet18.pt"


def load_cloudie_config(config_path: str | Path) -> CloudieConfig:
    """Load and validate the models.cloudie section from configs/models.yaml."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    section = raw.get("models", {}).get("cloudie", raw)
    return CloudieConfig.model_validate(section)


class CloudieResNet18(nn.Module):
    """1-channel IR ResNet-18 intensity regressor with MC Dropout head."""

    def __init__(self, dropout_p: float = 0.2) -> None:
        super().__init__()
        backbone = tv_models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features).squeeze(-1)


class CloudieConvLSTM4Frame(nn.Module):
    """Lightweight 4-frame spatiotemporal ConvLSTM-style regressor with MC Dropout."""

    def __init__(self, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.lstm = nn.LSTM(input_size=32 * 16, hidden_size=64, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(64, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, 1, H, W) by repeating across 4 temporal frames, or (B, T, 1, H, W)
        if x.ndim == 4:
            x = x.unsqueeze(1).repeat(1, 4, 1, 1, 1)
        bsz, t_steps, chans, height, width = x.shape
        flat = x.view(bsz * t_steps, chans, height, width)
        encoded = self.encoder(flat).flatten(start_dim=1).view(bsz, t_steps, -1)
        seq_out, _ = self.lstm(encoded)
        return self.head(seq_out[:, -1, :]).squeeze(-1)


def _build_cloudie_architecture(arch: str) -> nn.Module:
    """Instantiate the requested Cloudie neural architecture."""
    normalized = arch.lower().strip()
    if normalized == "resnet18":
        return CloudieResNet18()
    if normalized == "convlstm_4frame":
        return CloudieConvLSTM4Frame()
    raise ValueError(f"Unsupported Cloudie architecture '{arch}'; expected resnet18 or convlstm_4frame")


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm in eval mode while activating Dropout layers for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def load_cloudie_model(
    hf_repo_id: str,
    arch: str = "resnet18",
    device: str = "cpu",
    dry_run_synthetic: bool = False,
    checkpoint_filename: str = "cloudie_resnet18.pt",
) -> nn.Module:
    """Load Cloudie PyTorch model from Hugging Face Hub or initialize a synthetic stub."""
    model = _build_cloudie_architecture(arch)
    target_device = torch.device(device)

    if dry_run_synthetic:
        logger.info("Initialized synthetic Cloudie stub (%s) on device=%s", arch, target_device)
        model.to(target_device)
        model.eval()
        return model

    ckpt_path = Path(
        hf_hub_download(
            repo_id=hf_repo_id,
            filename=checkpoint_filename,
        )
    )
    state_dict = torch.load(ckpt_path, map_location=target_device, weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.to(target_device)
    model.eval()
    logger.info("Loaded Cloudie weights (%s) from %s onto %s", arch, hf_repo_id, target_device)
    return model


def _normalize_ir_crop(crop_k: np.ndarray) -> np.ndarray:
    """Validate Tb in [180, 310] K, impute sparse NaNs, and normalize consistently."""
    arr = np.asarray(crop_k, dtype=np.float32)
    if arr.shape != (100, 100):
        raise ValueError(f"Expected 100x100 IR crop, got {arr.shape}")

    nan_mask = np.isnan(arr)
    if nan_mask.all():
        raise ValueError("IR crop contains 100% NaN values.")

    valid = arr[~nan_mask]
    if float(valid.min()) < TB_MIN_K or float(valid.max()) > TB_MAX_K:
        raise ValueError(
            f"Crop Tb outside [{TB_MIN_K}, {TB_MAX_K}] K: "
            f"[{float(valid.min()):.2f}, {float(valid.max()):.2f}]"
        )

    if nan_mask.any():
        arr = arr.copy()
        arr[nan_mask] = float(np.median(valid))

    # Zero-centered scaling around 245 K (midpoint of [180, 310] K)
    return (arr - 245.0) / 35.0


def _decode_str(val: Any) -> str:
    """Decode bytes/np.bytes_ cleanly into a stripped str."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _load_sensor_crops(crops_dir: Path, sensor: str) -> list[tuple[str, pd.Timestamp, np.ndarray]]:
    """Load (storm_id, utc_time, crop_100x100) tuples for a given sensor from NetCDF or NPZ."""
    crops_dir = Path(crops_dir)
    if not crops_dir.exists():
        raise FileNotFoundError(f"Crops directory not found: {crops_dir}")

    nc_candidates = [
        crops_dir / f"{sensor}_crops.nc",
        crops_dir / f"{sensor}.nc",
    ]
    for nc_path in nc_candidates:
        if nc_path.exists():
            with xr.open_dataset(nc_path) as ds:
                var_name = "IR_108" if "IR_108" in ds.data_vars else next(iter(ds.data_vars))
                data = np.asarray(ds[var_name].values, dtype=np.float32)
                storm_ids = ds["storm_id"].values
                utc_times = ds["utc_time"].values
                samples: list[tuple[str, pd.Timestamp, np.ndarray]] = []
                for idx in range(data.shape[0]):
                    sid = _decode_str(storm_ids[idx])
                    ts = snap_to_synoptic_utc(pd.Timestamp(utc_times[idx]))
                    samples.append((sid, ts, data[idx]))
                return samples

    sensor_dir = crops_dir / sensor
    search_dir = sensor_dir if sensor_dir.exists() else crops_dir
    files = sorted(list(search_dir.glob("*.nc")) + list(search_dir.glob("*.npz")))
    if not files:
        raise FileNotFoundError(f"No NetCDF/NPZ crop files found for sensor='{sensor}' in {crops_dir}")

    samples = []
    for path in files:
        if path.suffix == ".nc":
            with xr.open_dataset(path) as ds:
                var_name = "IR_108" if "IR_108" in ds.data_vars else next(iter(ds.data_vars))
                arr = np.asarray(ds[var_name].values, dtype=np.float32)
                sid = str(ds.attrs.get("storm_id", path.stem.split("_")[0]))
                raw_ts = ds.attrs.get("utc_time", path.stem.split("_")[-1])
                ts = snap_to_synoptic_utc(raw_ts)
                samples.append((sid, ts, arr))
        else:
            with np.load(path, allow_pickle=False) as zf:
                arr = np.asarray(zf["tb_k"], dtype=np.float32)
                sid = str(zf["storm_id"].item())
                ts = snap_to_synoptic_utc(str(zf["utc_time"].item()))
                samples.append((sid, ts, arr))
    return samples


def run_cloudie_inference(
    model: nn.Module,
    crops_dir: Path,
    sensor: str,
    mc_passes: int = 20,
    device: str = "cpu",
    arch: str = "resnet18",
) -> list[dict[str, Any]]:
    """Run MC Dropout Cloudie inference over 100x100 Kelvin IR crops."""
    if mc_passes < 1:
        raise ValueError(f"mc_passes must be >= 1, got {mc_passes}")

    samples = _load_sensor_crops(crops_dir, sensor)
    if not samples:
        raise ValueError(f"No valid crops loaded for sensor='{sensor}' from {crops_dir}")

    norm_arrays = np.stack([_normalize_ir_crop(crop) for _, _, crop in samples], axis=0)
    tensor_in = torch.from_numpy(norm_arrays).unsqueeze(1).to(torch.device(device))

    enable_mc_dropout(model)
    pass_preds: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(mc_passes):
            out = model(tensor_in).detach().cpu().numpy().astype(np.float64)
            pass_preds.append(out)

    stacked = np.stack(pass_preds, axis=0)  # (mc_passes, n_samples)
    means = np.maximum(0.0, stacked.mean(axis=0))
    stds = np.maximum(0.0, stacked.std(axis=0, ddof=0))

    records: list[dict[str, Any]] = []
    for idx, (storm_id, utc_time, _) in enumerate(samples):
        records.append(
            {
                "storm_id": storm_id,
                "utc_time": utc_time,
                "sensor": sensor,
                "vmax_pred_1min_kt": float(means[idx]),
                "mc_std_kt": float(stds[idx]),
                "model_arch": arch,
            }
        )

    logger.info(
        "Completed Cloudie MC=%d inference on %d %s crops (arch=%s)",
        mc_passes,
        len(records),
        sensor,
        arch,
    )
    return records


def export_cloudie_parquet(records: list[dict[str, Any]], out_path: Path) -> Path:
    """Validate Cloudie prediction schema/bounds and persist to Parquet."""
    if not records:
        raise ValueError("Cannot export empty Cloudie records list.")

    df = pd.DataFrame(records)
    missing = [col for col in CLOUDIE_SCHEMA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required Cloudie columns: {missing}")

    df = df[CLOUDIE_SCHEMA_COLUMNS].copy()
    df["storm_id"] = df["storm_id"].astype(str)
    df["utc_time"] = pd.to_datetime(df["utc_time"], utc=True)
    df["sensor"] = df["sensor"].astype(str)
    df["vmax_pred_1min_kt"] = df["vmax_pred_1min_kt"].astype("float64")
    df["mc_std_kt"] = df["mc_std_kt"].astype("float64")
    df["model_arch"] = df["model_arch"].astype(str)

    if df.isna().any().any():
        raise ValueError("Cloudie output contains NaN/null values.")
    if (df["vmax_pred_1min_kt"] < 0.0).any():
        raise ValueError("vmax_pred_1min_kt must be >= 0.0.")
    if (df["mc_std_kt"] < 0.0).any():
        raise ValueError("mc_std_kt must be >= 0.0.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    logger.info("Exported %d Cloudie rows to %s", len(df), out_path)
    return out_path


def main() -> None:
    """CLI entrypoint for isolated PyTorch Cloudie cross-sensor inference."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Cloudie (PyTorch) cross-sensor TC inference runner")
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--crops-dir", type=Path, default=Path("data/crops"))
    parser.add_argument("--sensor", type=str, required=True, choices=["insat3d", "satweave"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--mc-passes", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()

    cfg = load_cloudie_config(args.config)
    arch = args.arch or cfg.arch
    mc_passes = args.mc_passes if args.mc_passes is not None else cfg.mc_dropout_passes

    model = load_cloudie_model(
        hf_repo_id=cfg.hf_repo_id,
        arch=arch,
        device=args.device,
        dry_run_synthetic=args.dry_run_synthetic,
        checkpoint_filename=cfg.checkpoint_filename,
    )
    records = run_cloudie_inference(
        model=model,
        crops_dir=args.crops_dir,
        sensor=args.sensor,
        mc_passes=mc_passes,
        device=args.device,
        arch=arch,
    )
    export_cloudie_parquet(records, args.out)


if __name__ == "__main__":
    main()
