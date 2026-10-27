"""Replay audited fold-specific models and cache head inputs, without training."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from regression import sha, write_json


def source_run(config, fold, seed):
    relative = Path("folds") / f"fold{fold}" / f"seed{seed}" / "runs" / "transformer_aux"
    choices = [Path(config["study"][name]) / relative for name in ("previous_group", "original_group")]
    for run in choices:
        if (run / "checkpoints/best.pt").is_file():
            status = json.loads((run / "status.json").read_text())
            if status.get("status") == "completed" and status.get("postprocessing_complete"):
                return run
    raise ValueError(f"No completed audited source: fold={fold}, seed={seed}")


@torch.inference_mode()
def one(config, out, fold, seed):
    from bmd5.data import read_inputs, fold_frames
    from bmd5.models import build_model, forward_batch
    from bmd5.engine import loader, device
    from bmd5.postprocess import masks_for_patient
    from bmd5.reference.common import seed_all

    run = source_run(config, fold, seed)
    checkpoint = run / "checkpoints/best.pt"
    digest = sha(checkpoint)
    old_status = json.loads((run / "status.json").read_text())
    assert digest == old_status["best_checkpoint_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["fold"] == fold and state["seed"] == seed and state["method"] == "transformer_aux"
    old_config, scalers = state["config"], state["scalers"]
    frame, stats, _ = read_inputs(old_config)
    parts = pd.read_csv(Path(config["study"]["previous_group"]) / "partitions.csv", dtype={"patient_id": str})
    frames = fold_frames(frame, parts, fold)
    assert sorted(frames["train"].patient_id) == sorted(state["provenance"]["inner_training_ids"])
    assert sorted(frames["inner_val"].patient_id) == sorted(state["provenance"]["inner_validation_ids"])
    assert sorted(frames["outer"].patient_id) == sorted(state["provenance"]["outer_ids"])
    seed_all(seed, True)
    model = build_model(old_config, scalers, "transformer_aux")
    model.load_state_dict(state["model"], strict=True); model = model.cuda().eval()
    out.mkdir(parents=True, exist_ok=False)
    captured = []
    handle = model.head.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().float().cpu().numpy()))
    records, latents, masks, mask_latents, replay = [], [], [], [], {}
    try:
        for role, f in frames.items():
            role_rows = []
            # Exact engine.py contract: inner validation uses configured batch2;
            # original post-training train/outer predictions use batch1.
            dl = loader(f, old_config, stats, False, torch.Generator().manual_seed(99),
                        batch_size=None if role == "inner_val" else 1)
            for batch in dl:
                batch = device(batch)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, _, _ = forward_batch(model, batch, "transformer_aux")
                latent = captured.pop(); assert not captured and latent.shape[1] == 128
                values = pred.float().cpu().numpy() * scalers["target_std"] + scalers["target_mean"]
                for i, pid in enumerate(batch["patient_id"]):
                    row = {"patient_id": pid, "role": role, "y_pred": float(values[i])}
                    records.append(row); role_rows.append(row); latents.append(latent[i])
            if role in ("inner_val", "outer"):
                filename = "inner_predictions.csv" if role == "inner_val" else "outer_predictions.csv"
                original = pd.read_csv(run / filename, dtype={"patient_id": str}, float_precision="round_trip").set_index("patient_id")
                current = pd.DataFrame(role_rows).set_index("patient_id")
                a = current.loc[original.index, "y_pred"].to_numpy(); b = original.y_pred.to_numpy()
                assert np.array_equal(a, b), (role, float(abs(a-b).max()))
                replay[role] = {"exact": True, "max_absolute_difference": 0., "csv_sha256": sha(run / filename)}

        complete = frames["outer"][frames["outer"].n_levels.eq(7)]
        truth = complete.set_index("patient_id").target.to_dict()
        for batch in loader(complete, old_config, stats, False, torch.Generator().manual_seed(99), batch_size=1):
            batch = device(batch); pid = batch["patient_id"][0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens, valid = model.encode(batch["images"], batch["statistics"], batch["levels"], batch["patient_indices"], 1)
            for mask in masks_for_patient(pid, old_config["analysis"]):
                selected = torch.tensor([[x == "1" for x in mask["mask_bits"]]], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.fuse(tokens, selected)
                latent = captured.pop(); assert not captured
                value = float(pred.float().cpu().item()*scalers["target_std"] + scalers["target_mean"])
                masks.append({"patient_id": pid, **mask, "y_true": truth[pid], "y_pred": value})
                mask_latents.append(latent[0])
        masked = pd.DataFrame(masks)
        keys = ["patient_id", "pattern", "n_retained", "repeat", "mask_bits"]
        original = pd.read_csv(run / "missingness_outer/all_mask_predictions.csv",
                               dtype={"patient_id": str, "mask_bits": str}, float_precision="round_trip")
        a = masked.set_index(keys).sort_index(); b = original.set_index(keys).sort_index()
        assert a.index.equals(b.index) and np.array_equal(a.y_pred.to_numpy(), b.y_pred.to_numpy())
        assert len(masked) == len(complete)*25
        pd.DataFrame(records).to_csv(out / "full_index.csv", index=False)
        masked.to_csv(out / "mask_index.csv", index=False)
        np.savez_compressed(out / "latent.npz", full=np.asarray(latents), masked=np.asarray(mask_latents))
        assert sha(checkpoint) == digest
        write_json(out / "provenance.json", {"status": "completed", "fold": fold, "seed": seed,
                   "source_run": str(run), "checkpoint_sha256": digest,
                   "inner_and_outer_replay": replay, "mask_replay_exact": True,
                   "mask_count": len(masked), "complete_outer_patients": len(complete),
                   "latent_sha256": sha(out / "latent.npz"), "weights_frozen": True,
                   "new_neural_training": False, "holdout_images_read": False})
    finally:
        handle.remove(); del model; torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); args = p.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")); args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, config["study"]["original_source"])
    torch.set_num_threads(4); start = time.monotonic(); done = 0
    for seed in config["study"]["seeds"]:
        for fold in range(5):
            one(config, args.out/f"seed{seed}"/f"fold{fold}", fold, seed); done += 1
            status = {"status": "running" if done < 15 else "completed", "completed": done,
                      "planned": 15, "seconds": time.monotonic()-start,
                      "new_neural_training": False, "holdout_images_read": False}
            write_json(args.out / "status.json", status); print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
