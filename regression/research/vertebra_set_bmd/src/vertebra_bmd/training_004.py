"""Fixed-budget development training with packed volumes and patient-weighted loss."""
from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from .common import capture_rng, environment, event, json_write, seed_all, seed_worker, sha256, source_inventory, utc_now
from .data import PatientSetDataset, collate_patients, development_partition
from .models import subset_mask
from .models_004 import ControlsRegressor as VertebralSetRegressor, initialization_audit
from .reporting import finish_report, metrics


def make_loader(frame, config, stats, training, generator):
    workers = config["training"]["workers"]
    return DataLoader(PatientSetDataset(frame, config, stats, training),
                      batch_size=config["training"]["patient_batch_size"], shuffle=training,
                      num_workers=workers, pin_memory=True, collate_fn=collate_patients,
                      worker_init_fn=seed_worker, generator=generator,
                      persistent_workers=False, **({"prefetch_factor": 2} if workers else {}))


def device_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def encode_batch(model, batch):
    return model.encode(batch["images"], batch["statistics"], batch["levels"],
                        batch["patient_indices"], len(batch["patient_id"]))


@torch.inference_mode()
def predict(model, loader, config, scalers, warmup=False):
    model.eval()
    records, loss_sum = [], 0.0
    for batch in loader:
        batch = device_batch(batch, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, valid = encode_batch(model, batch)
            standardized = model.fuse(tokens, valid, warmup)
        target = (batch["target"] - scalers["target_mean"]) / scalers["target_std"]
        loss_sum += float(F.huber_loss(standardized.float(), target, delta=config["training"]["huber_delta"], reduction="sum"))
        prediction = standardized.float().cpu().numpy() * scalers["target_std"] + scalers["target_mean"]
        for pid, true, pred, source, count in zip(batch["patient_id"], batch["target"].cpu().tolist(), prediction,
                                                 batch["image_source"], batch["n_levels"]):
            records.append({"patient_id": pid, "y_true": true, "y_pred": float(pred),
                            "image_source": source, "n_levels": count})
    return loss_sum / len(records), pd.DataFrame(records)


def set_rates(optimizer, config, epoch):
    training = config["training"]
    warmup = training["warmup_epochs"]
    if epoch <= warmup:
        rates = [training["warmup_learning_rate"]] * 2
    else:
        fraction = (epoch - warmup - 1) / max(1, training["epochs"] - warmup - 1)
        multiplier = training["minimum_learning_rate_ratio"] + (1 - training["minimum_learning_rate_ratio"]) * (1 + math.cos(math.pi * fraction)) / 2
        rates = [training["encoder_learning_rate"] * multiplier, training["fusion_learning_rate"] * multiplier]
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate
    return rates


def train_epoch(model, loader, optimizer, config, scalers, subset_generator, warmup):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_patients, pending = 0.0, 0, 0
    training = config["training"]
    for step, batch in enumerate(loader, 1):
        batch = device_batch(batch, "cuda")
        target = (batch["target"] - scalers["target_mean"]) / scalers["target_std"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, valid = encode_batch(model, batch)
            full_prediction = model.fuse(tokens, valid, warmup)
        full_loss = F.huber_loss(full_prediction.float(), target, delta=training["huber_delta"], reduction="none")
        loss = full_loss
        if not warmup and model.uses_subset_training:
            subset = subset_mask(valid, subset_generator, training["subset_minimum_levels"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sub_prediction = model.fuse(tokens, subset)
            sub_loss = F.huber_loss(sub_prediction.float(), target, delta=training["huber_delta"], reduction="none")
            weight = training["subset_weight"]
            # Three-level patients retain only their full objective, with equal patient weight.
            loss = torch.where(valid.sum(dim=1) > training["subset_minimum_levels"],
                               (full_loss + weight * sub_loss) / (1 + weight), full_loss)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite patient loss; run stopped without silent skipping")
        loss.sum().backward()
        batch_patients = len(batch["patient_id"])
        pending += batch_patients
        total_patients += batch_patients
        total_loss += float(loss.detach().sum())
        if step % training["accumulation_steps"] == 0 or step == len(loader):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
    return total_loss / total_patients


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train_run(config, frame, stats, scalers, variant, run, project):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    (run / "checkpoints").mkdir()
    source = source_inventory(project)
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    json_write(run / "source_inventory.json", source)
    json_write(run / "environment.json", environment())
    json_write(run / "scalers.json", scalers)
    # An exact per-run source snapshot makes later project additions harmless.
    for relative in source:
        destination = run / "code_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / relative, destination)
    seed = config["experiment"]["seed"]
    seed_all(seed, config["training"]["deterministic"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required; no silent device/precision fallback")
    torch.set_num_threads(4)
    model = VertebralSetRegressor(config, scalers, variant)
    json_write(run / "initialization_audit.json", initialization_audit(model, config, scalers))
    model = model.cuda()
    encoder_ids = {id(parameter) for parameter in model.encoder.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder.parameters())},
        {"params": [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]}],
        lr=config["training"]["warmup_learning_rate"], weight_decay=config["training"]["weight_decay"])
    # Same training/dropout stream after variant-specific initialization; loaders have separate RNGs.
    seed_all(seed + 1000, config["training"]["deterministic"])
    train_generator = torch.Generator().manual_seed(seed)
    val_generator = torch.Generator().manual_seed(seed + 1)
    subset_generator = torch.Generator().manual_seed(seed + 2)
    train_frame, val_frame = development_partition(frame, "train"), development_partition(frame, "val")
    train_loader = make_loader(train_frame, config, stats, True, train_generator)
    val_loader = make_loader(val_frame, config, stats, False, val_generator)
    events = run / "events.jsonl"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    event(events, "run_started", variant=variant, parameters=parameters, train=len(train_frame), val=len(val_frame), test_evaluated=False)
    print(f"RUN_STARTED variant={variant} parameters={parameters} directory={run}", flush=True)
    start = time.monotonic()
    history, best_mae, best_epoch = [], float("inf"), None
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config["training"]["epochs"] + 1):
        epoch_start = time.monotonic()
        warmup = epoch <= config["training"]["warmup_epochs"]
        rates = set_rates(optimizer, config, epoch)
        train_loss = train_epoch(model, train_loader, optimizer, config, scalers, subset_generator, warmup)
        val_loss, predictions = predict(model, val_loader, config, scalers, warmup)
        result = metrics(predictions.y_true, predictions.y_pred)
        record = {"epoch": epoch, "phase": "warmup" if warmup else "joint", "train_loss": train_loss,
                  "val_loss": val_loss, "val_mae": result["mae"], "val_rmse": result["rmse"], "val_r2": result["r2"],
                  "encoder_lr": rates[0], "fusion_lr": rates[1], "seconds": time.monotonic() - epoch_start}
        history.append(record)
        # All variants use the same post-warmup checkpoint selection window.
        improved = not warmup and result["mae"] < best_mae
        if improved:
            best_mae, best_epoch = result["mae"], epoch
        provenance = {"manifest_sha256": config["data"]["manifest_sha256"], "splits_sha256": config["data"]["splits_sha256"],
                      "source_inventory": source, "variant": variant, "seed": seed}
        checkpoint = {"role": "last_resumable", "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch, "best_epoch": best_epoch, "best_mae": best_mae, "config": config,
                      "scalers": scalers, "variant": variant, "provenance": provenance, "history": history,
                      "rng": capture_rng(), "train_generator": train_generator.get_state(),
                      "val_generator": val_generator.get_state(), "subset_generator": subset_generator.get_state()}
        atomic_checkpoint(run / "checkpoints" / "last.pt", checkpoint)
        if improved:
            best = {key: checkpoint[key] for key in ("model", "epoch", "config", "scalers", "variant", "provenance")}
            best["role"] = "best_validation_model"
            atomic_checkpoint(run / "checkpoints" / "best.pt", best)
            predictions.to_csv(run / "validation_predictions.csv", index=False)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        status = {"status": "running", "variant": variant, "epoch": epoch, "total_epochs": config["training"]["epochs"],
                  "best_epoch": best_epoch, "best_val_mae": best_mae if best_epoch is not None else None,
                  "parameters": parameters, "elapsed_seconds": time.monotonic() - start,
                  "peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3, "test_evaluated": False, "utc": utc_now()}
        json_write(run / "status.json", status)
        event(events, "epoch_completed", **record, selected=improved)
        print(f"EPOCH variant={variant} epoch={epoch} phase={record['phase']} train={train_loss:.5f} val_mae={result['mae']:.5f} val_r2={result['r2']:.4f} seconds={record['seconds']:.1f}", flush=True)
    # Verify saved selected weights really reproduce the recorded selected predictions.
    best = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    _, restored = predict(model, val_loader, config, scalers)
    predictions = pd.read_csv(run / "validation_predictions.csv", dtype={"patient_id": str})
    if list(predictions.patient_id) != list(restored.patient_id) or not np.allclose(predictions.y_pred, restored.y_pred, atol=1e-7, rtol=0):
        raise RuntimeError("Best checkpoint does not reproduce selected validation predictions")
    result = finish_report(run, restored, history, config, best_epoch)
    status.update({"status": "completed", "elapsed_seconds": time.monotonic() - start,
                   "best_checkpoint_sha256": sha256(run / "checkpoints" / "best.pt"), "checkpoint_predictions_verified": True})
    json_write(run / "status.json", status)
    event(events, "run_completed", **status)
    print(f"RUN_COMPLETED variant={variant} best_epoch={best_epoch} val_mae={result['mae']:.6f} val_r2={result['r2']:.6f}", flush=True)
    return result
