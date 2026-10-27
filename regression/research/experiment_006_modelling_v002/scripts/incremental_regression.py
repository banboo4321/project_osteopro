"""Frozen-image-only and radiomic+image Ridge controls on the same outer folds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from regression import wide_features, fit_one, metrics, sha, write_json


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True); p.add_argument("--latents", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); args = p.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")); args.out.mkdir(parents=True, exist_ok=False)
    old = Path(config["study"]["previous_group"])
    frame = pd.read_csv(old/"development_manifest.csv", dtype={"patient_id": str}, float_precision="round_trip")
    parts = pd.read_csv(old/"partitions.csv", dtype={"patient_id": str})
    base = wide_features(pd.read_csv(args.features, dtype={"patient_id": str}, float_precision="round_trip"))
    assert json.loads((args.latents/"status.json").read_text())["status"] == "completed"
    all_predictions = []; done = 0; provenance = []
    for seed in config["study"]["seeds"]:
        for fold in range(5):
            source = args.latents/f"seed{seed}"/f"fold{fold}"
            evidence = json.loads((source/"provenance.json").read_text())
            assert evidence["status"] == "completed" and evidence["mask_replay_exact"]
            assert sha(source/"latent.npz") == evidence["latent_sha256"]
            index = pd.read_csv(source/"full_index.csv", dtype={"patient_id": str})
            with np.load(source/"latent.npz", allow_pickle=False) as z:
                deep = pd.DataFrame(z["full"].astype(float), index=index.patient_id,
                                    columns=[f"deep_{i:03d}" for i in range(128)])
            assert deep.index.is_unique and set(deep.index) == set(base.index)
            wide = base.join(deep, validate="one_to_one")
            for method in config["regression"]["frozen_feature_methods"]:
                pred, result = fit_one(method, frame, parts, wide, config,
                                       args.out/f"seed{seed}"/f"fold{fold}"/method, fold, seed)
                all_predictions.append(pred); done += 1
                provenance.append({"method": method, "fold": fold, "seed": seed,
                                   "frozen_source_checkpoint_sha256": evidence["checkpoint_sha256"],
                                   "feature_table_sha256": sha(args.features)})
                write_json(args.out/"status.json", {"status": "running", "completed": done, "planned": 30})
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(args.out/"outer_predictions.csv", index=False)
    summaries = [{"method": method, "seed": int(seed), **metrics(g.y_true, g.y_pred)}
                 for (method, seed), g in predictions.groupby(["method", "seed"])]
    assert all(r["n"] == 330 for r in summaries)
    pd.DataFrame(summaries).to_csv(args.out/"summary_metrics.csv", index=False)
    write_json(args.out/"source_provenance.json", provenance)
    write_json(args.out/"status.json", {"status": "completed", "completed": 30, "planned": 30,
               "all_saved_models_replayed": True, "new_neural_training": False, "holdout_images_read": False})
    print(pd.DataFrame(summaries).to_json(orient="records"), flush=True)


if __name__ == "__main__":
    main()
