"""Patient-level training with explicit cohorts, validation, and resumable state."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from bmd_regression.config import save_config
from bmd_regression.data.dataset import VertebraDataset
from bmd_regression.data.splits import validate_splits
from bmd_regression.evaluation.metrics import regression_metrics
from bmd_regression.evaluation.plots import plot_regression
from bmd_regression.models.resnet3d import build_model
from bmd_regression.utils.artifacts import (
    environment_record, experiment_logger, file_sha256, run_directory, target_contract,
    timestamp, write_json,
)
from bmd_regression.utils.reproducibility import (
    capture_rng_state, restore_rng_state, seed_everything, seed_worker,
)


def _configuration_signature(config: dict) -> str:
    relevant = {key: config[key] for key in ["data", "model", "training", "validation"]}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def load_cohort(manifest_path: Path, splits_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(manifest_path, dtype={"patient_id": str}, keep_default_na=False,
                           float_precision="round_trip")
    splits = pd.read_csv(splits_path, dtype={"patient_id": str}, keep_default_na=False)
    if not {"patient_id", "target"} <= set(manifest.columns):
        raise ValueError("Manifest requires patient_id and target")
    manifest["target"] = pd.to_numeric(manifest["target"], errors="raise")
    if not np.isfinite(manifest["target"].to_numpy(dtype=float)).all():
        raise ValueError("Manifest contains non-finite targets")
    validate_splits(manifest, splits)
    return manifest, splits


def _verify_preparation(config: dict, manifest_path: Path, splits_path: Path) -> None:
    if manifest_path.parent != splits_path.parent:
        raise ValueError("Manifest and splits must belong to the same frozen preparation directory")
    metadata_path = manifest_path.parent / "preparation.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("Missing preparation.json; use the explicit prepare command first")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["target_contract"] != target_contract(config):
        raise ValueError("Manifest target semantics or source contract differs from this configuration")
    if metadata["split_contract"] != config["validation"]:
        raise ValueError("Frozen split configuration differs from this YAML; prepare a new cohort")
    for key, path in [("manifest_sha256", manifest_path), ("splits_sha256", splits_path)]:
        if metadata[key] != file_sha256(path):
            raise ValueError(f"Frozen cohort was modified: {path}")


def _partition(manifest: pd.DataFrame, splits: pd.DataFrame, fold: int, split: str) -> pd.DataFrame:
    rows = splits.loc[(splits["fold"] == fold) & (splits["split"] == split)]
    if rows.empty:
        raise ValueError(f"No patients for fold={fold}, split={split}")
    frame = manifest.set_index("patient_id", drop=False).loc[rows["patient_id"]].copy()
    return frame.reset_index(drop=True)


def _loader(frame: pd.DataFrame, config: dict, training: bool, device: torch.device,
            generator: torch.Generator) -> DataLoader:
    dataset = VertebraDataset(frame, config, training=training)
    parameters = {
        "batch_size": config["training"]["batch_size"],
        "shuffle": training,
        "num_workers": config["training"]["num_workers"],
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
        "drop_last": False,
    }
    return DataLoader(dataset, **parameters)


def _criterion(config: dict) -> nn.Module:
    training = config["training"]
    if training["loss"] == "huber":
        return nn.HuberLoss(delta=training["huber_delta"])
    if training["loss"] == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss: {training['loss']}")


def _scheduler(optimizer: torch.optim.Optimizer, config: dict):
    training = config["training"]
    scheduler = training["scheduler"]
    if scheduler["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=training["epochs"], eta_min=scheduler["min_learning_rate"]
        )
    if scheduler["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=scheduler["patience"], factor=scheduler["factor"]
        )
    if scheduler["name"] == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {scheduler['name']}")


def _device(config: dict) -> torch.device:
    device = torch.device(config["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no automatic CPU fallback")
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Use an explicit cuda or cpu device")
    return device


def predict(model: nn.Module, loader: DataLoader, criterion: nn.Module,
            device: torch.device, amp: bool, amp_dtype: torch.dtype = torch.float16) -> tuple[float, pd.DataFrame]:
    """Compute deterministic predictions and a patient-weighted loss."""
    model.eval()
    total_loss, total_patients = 0.0, 0
    rows = []
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                prediction = model(image)
                loss = criterion(prediction.float(), target.float())
            if not torch.isfinite(loss) or not torch.isfinite(prediction).all():
                raise FloatingPointError("Non-finite validation loss or prediction")
            count = image.shape[0]
            total_loss += float(loss) * count
            total_patients += count
            masks = batch["valid_mask"].cpu().numpy()
            for patient, actual, estimated, mask in zip(
                batch["patient_id"], target.detach().cpu().flatten().tolist(),
                prediction.detach().float().cpu().flatten().tolist(), masks, strict=True,
            ):
                rows.append({
                    "patient_id": patient, "y_true": actual, "y_pred": estimated,
                    "valid_vertebrae": int(mask.sum()),
                    "valid_mask": json.dumps(mask.astype(bool).tolist()),
                })
    if total_patients == 0:
        raise ValueError("Empty evaluation cohort")
    return total_loss / total_patients, pd.DataFrame(rows)


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                criterion: nn.Module, scaler: torch.amp.GradScaler, device: torch.device,
                amp: bool, clip_norm: float | None, amp_dtype: torch.dtype = torch.float16) -> float:
    model.train()
    total_loss, total_patients = 0.0, 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
            prediction = model(image)
            loss = criterion(prediction.float(), target.float())
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; inspect data and numerical settings")
        scaler.scale(loss).backward()
        if clip_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        count = image.shape[0]
        total_loss += float(loss.detach()) * count
        total_patients += count
    if total_patients == 0:
        raise ValueError("Empty training cohort")
    return total_loss / total_patients


def _save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _publish_epoch_artifacts(directory: Path, state: dict) -> None:
    """Rebuild derived files from the atomically committed authoritative last state."""
    best = {
        "checkpoint_role": "best_validation_model",
        "epoch": state["best_epoch"], "model": state["best_model"],
        "config": state["config"], "provenance": state["provenance"],
    }
    _save_checkpoint(directory / "checkpoints" / "best.pt", best)
    _write_frame(directory / "validation_predictions.csv", pd.DataFrame(state["best_predictions"]))
    write_json(directory / "validation_metrics.json", state["best_metrics"])
    _write_frame(directory / "history.csv", pd.DataFrame(state["history"]))


def fit(config: dict, manifest_path: str | Path, splits_path: str | Path, fold: int = 0,
        run_name: str | None = None, resume: str | Path | None = None,
        stop_after_epoch: int | None = None) -> Path:
    """Run one fold only. ``stop_after_epoch`` supports synthetic resumption tests."""
    manifest_path, splits_path = Path(manifest_path).resolve(), Path(splits_path).resolve()
    _verify_preparation(config, manifest_path, splits_path)
    manifest, splits = load_cohort(manifest_path, splits_path)
    training_frame = _partition(manifest, splits, fold, "train")
    validation_frame = _partition(manifest, splits, fold, "val")
    environment = environment_record(Path(config["_project_root"]))
    provenance = {
        "manifest_sha256": file_sha256(manifest_path), "splits_sha256": file_sha256(splits_path),
        "configuration_sha256": _configuration_signature(config), "fold": fold,
        "source_sha256": environment["source_sha256"],
    }
    device = _device(config)
    seed_everything(config["training"]["seed"], config["training"]["deterministic"])
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    scheduler = _scheduler(optimizer, config)
    criterion = _criterion(config)
    amp = bool(config["training"]["amp"] and device.type == "cuda")
    amp_dtype = getattr(torch, config["training"].get("amp_dtype", "float16"))
    if amp and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The requested BF16 precision is not supported on this GPU")
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    train_generator = torch.Generator().manual_seed(config["training"]["seed"])
    validation_generator = torch.Generator().manual_seed(config["training"]["seed"] + 1)
    train_loader = _loader(training_frame, config, True, device, train_generator)
    validation_loader = _loader(validation_frame, config, False, device, validation_generator)
    start_epoch, best_loss, best_epoch = 1, float("inf"), None
    history, best_predictions, best_metrics, best_model = [], None, None, None
    if resume is not None:
        resume = Path(resume).resolve()
        if resume.name != "last.pt" or resume.parent.name != "checkpoints":
            raise ValueError("Resume from this project's checkpoints/last.pt")
        # Checkpoints created by this project contain RNG and optimizer state.
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state.get("checkpoint_role") != "last_resumable":
            raise ValueError("This is not a resumable project checkpoint")
        if state["provenance"] != provenance:
            raise ValueError("Resume configuration, fold, or frozen cohort differs from the checkpoint")
        directory = resume.parent.parent
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng_state(state["rng"])
        train_generator.set_state(state["train_generator"])
        validation_generator.set_state(state["validation_generator"])
        start_epoch = state["epoch"] + 1
        best_loss, best_epoch = state["best_val_loss"], state["best_epoch"]
        history, best_predictions = state["history"], state["best_predictions"]
        best_metrics, best_model = state["best_metrics"], state["best_model"]
        _publish_epoch_artifacts(directory, state)
    else:
        directory = run_directory(config, fold, run_name)
        save_config(config, directory / "config.resolved.yaml")
        shutil.copyfile(manifest_path, directory / "manifest.csv")
        shutil.copyfile(splits_path, directory / "splits.csv")
        shutil.copyfile(manifest_path.parent / "preparation.json", directory / "preparation.json")
        write_json(directory / "environment.json", environment)
        write_json(directory / "provenance.json", provenance)
    logger = experiment_logger(directory)
    logger.info("Run=%s fold=%d train=%d val=%d device=%s parameters=%d",
                directory.name, fold, len(training_frame), len(validation_frame), device,
                sum(parameter.numel() for parameter in model.parameters()))
    final_epoch = config["training"]["epochs"]
    if stop_after_epoch is not None:
        final_epoch = min(final_epoch, stop_after_epoch)
    if final_epoch < start_epoch:
        if resume is None or state["epoch"] != config["training"]["epochs"]:
            raise ValueError("No remaining epochs under the requested configuration")
        logger.info("Checkpoint already completed all epochs; rebuilding final artifacts only")
    for epoch in range(start_epoch, final_epoch + 1):
        epoch_started = time.monotonic()
        rate = optimizer.param_groups[0]["lr"]
        train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device, amp,
                                 config["training"]["gradient_clip_norm"], amp_dtype)
        val_loss, predictions = predict(model, validation_loader, criterion, device, amp, amp_dtype)
        metrics = regression_metrics(predictions["y_true"], predictions["y_pred"])
        if scheduler is not None:
            if config["training"]["scheduler"]["name"] == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        improved = val_loss < best_loss
        if improved:
            best_loss, best_epoch = val_loss, epoch
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_predictions = predictions.to_dict(orient="records")
            best_metrics = {
                **metrics, "loss": val_loss, "selected_epoch": epoch,
                "split": "validation", "target_unit": config["data"]["target_unit"],
            }
        history.append({
            "epoch": epoch, "learning_rate": rate, "train_loss": train_loss,
            "val_loss": val_loss, "val_mae": metrics["mae"], "val_rmse": metrics["rmse"],
            "val_r2": metrics["r2"],
        })
        state = {
            "checkpoint_role": "last_resumable",
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(), "rng": capture_rng_state(),
            "train_generator": train_generator.get_state(),
            "validation_generator": validation_generator.get_state(),
            "best_val_loss": best_loss, "best_epoch": best_epoch,
            "config": config, "provenance": provenance,
            "history": history, "best_predictions": best_predictions,
            "best_metrics": best_metrics, "best_model": best_model,
        }
        # last.pt commits all state first. Any interrupted derived write is recoverable.
        _save_checkpoint(directory / "checkpoints" / "last.pt", state)
        _publish_epoch_artifacts(directory, state)
        logger.info("epoch=%d train_loss=%.6f val_loss=%.6f val_mae=%.6f val_r2=%s seconds=%.1f",
                    epoch, train_loss, val_loss, metrics["mae"], metrics["r2"], time.monotonic() - epoch_started)
    best_predictions = pd.read_csv(directory / "validation_predictions.csv", dtype={"patient_id": str})
    plot_regression(best_predictions, directory / "figures")
    write_json(directory / "status.json", {
        "status": "completed" if final_epoch == config["training"]["epochs"] else "stopped_after_epoch",
        "completed_epoch": final_epoch, "best_epoch": best_epoch, "best_val_loss": best_loss,
        "evaluation_scope": "Validation used for checkpoint selection; no independent test claim.",
    })
    logger.info("Saved best epoch=%s to %s", best_epoch, directory)
    return directory


def evaluate_checkpoint(checkpoint: str | Path, manifest_path: str | Path,
                        splits_path: str | Path, split: str = "val", fold: int = 0) -> Path:
    """Evaluate a saved checkpoint; loading never updates optimizer/model parameters."""
    checkpoint = Path(checkpoint).resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("checkpoint_role") not in {"last_resumable", "best_validation_model"}:
        raise ValueError("Use a checkpoint produced by this project")
    config = state["config"]
    if split == "test":
        status_path = checkpoint.parent.parent / "status.json"
        if state.get("checkpoint_role") != "best_validation_model" or not status_path.exists():
            raise ValueError("Test evaluation requires the selected best checkpoint after completed training")
        status = json.loads(status_path.read_text())
        if status.get("status") != "completed":
            raise ValueError("Test evaluation is forbidden before all prespecified epochs complete")
    manifest_path, splits_path = Path(manifest_path).resolve(), Path(splits_path).resolve()
    _verify_preparation(config, manifest_path, splits_path)
    provenance = state["provenance"]
    if (provenance["manifest_sha256"] != file_sha256(manifest_path)
            or provenance["splits_sha256"] != file_sha256(splits_path)
            or provenance["fold"] != fold):
        raise ValueError("Evaluation must use the checkpoint's original frozen cohort and fold")
    if environment_record(Path(config["_project_root"]))["source_sha256"] != provenance["source_sha256"]:
        raise ValueError("Evaluation source code differs from the checkpoint")
    seed_everything(config["training"]["seed"], config["training"]["deterministic"])
    manifest, splits = load_cohort(manifest_path, splits_path)
    frame = _partition(manifest, splits, fold, split)
    device = _device(config)
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    generator = torch.Generator().manual_seed(config["training"]["seed"] + 1)
    loader = _loader(frame, config, False, device, generator)
    amp = bool(config["training"]["amp"] and device.type == "cuda")
    amp_dtype = getattr(torch, config["training"].get("amp_dtype", "float16"))
    loss, predictions = predict(model, loader, _criterion(config), device, amp, amp_dtype)
    directory = checkpoint.parent.parent / "evaluations" / f"{split}_fold{fold}_{timestamp()}"
    directory.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(directory / "predictions.csv", index=False)
    write_json(directory / "metrics.json", {
        **regression_metrics(predictions["y_true"], predictions["y_pred"]),
        "loss": loss, "split": split, "fold": fold, "selected_epoch": state["epoch"],
        "checkpoint_sha256": file_sha256(checkpoint),
        "manifest_sha256": file_sha256(Path(manifest_path)),
        "splits_sha256": file_sha256(Path(splits_path)),
        "target_unit": config["data"]["target_unit"],
    })
    plot_regression(predictions, directory / "figures", split_label={"train": "Training", "val": "Validation", "test": "Held-out internal test"}[split])
    return directory
