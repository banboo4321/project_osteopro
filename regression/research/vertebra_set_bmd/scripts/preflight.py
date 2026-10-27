"""Actual-volume BF16/gradient check, separate from all recorded training runs."""
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import torch

from vertebra_bmd.common import environment, json_write, load_config, seed_all
from vertebra_bmd.data import development_partition, load_frozen
from vertebra_bmd.models import VertebralSetRegressor, subset_mask
from vertebra_bmd.training import device_batch, encode_batch, make_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    suite = Path(args.suite)
    config = load_config(suite / "config.resolved.yaml")
    scalers = json.loads((suite / "scalers.json").read_text())
    stats = pd.read_csv(suite / "patch_statistics_train_val.csv", dtype={"patient_id": str})
    frame = development_partition(load_frozen(config), "train")
    seed_all(config["experiment"]["seed"], True)
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested GPU/BF16 unavailable")
    config["training"]["workers"] = 0
    loader = make_loader(frame, config, stats, False, torch.Generator().manual_seed(42))
    batch = device_batch(next(iter(loader)), "cuda")
    model = VertebralSetRegressor(config, scalers, "anatomical_subset").cuda()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, valid = encode_batch(model, batch)
        full = model.fuse(tokens, valid)
        subset = model.fuse(tokens, subset_mask(valid, torch.Generator().manual_seed(44)))
    target = (batch["target"] - scalers["target_mean"]) / scalers["target_std"]
    loss = (torch.nn.functional.huber_loss(full.float(), target) +
            .5 * torch.nn.functional.huber_loss(subset.float(), target)) / 1.5
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    torch.cuda.synchronize()
    result = {**environment(), "status": "passed", "patients": len(batch["patient_id"]),
              "real_vertebrae": int(valid.sum()), "patch_shape": list(batch["images"].shape[1:]),
              "loss": float(loss), "gradient_norm_before_clip": float(norm),
              "seconds": time.monotonic() - start,
              "peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "model_parameters": sum(p.numel() for p in model.parameters()),
              "scope": "One training-batch numerical preflight; not an efficacy experiment."}
    json_write(suite / "preflight.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
