"""Create an immutable named development suite and cheap baseline results."""
from pathlib import Path
import argparse
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import yaml

from vertebra_bmd.baselines import run_baselines
from vertebra_bmd.common import environment, event, json_write, load_config, sha256, source_inventory, utc_now
from vertebra_bmd.data import build_patch_statistics, fit_scalers, load_frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if Path(args.name).name != args.name or args.name in {".", ".."}:
        raise ValueError("Suite name must be a plain directory name")
    suite = Path(config["output"]["root"]) / args.name
    if shutil.disk_usage(suite.parent.parent).free < config["reporting"]["minimum_free_disk_gb"] * 1024 ** 3:
        raise RuntimeError("Insufficient free disk; no automatic cleanup")
    suite.mkdir(parents=True, exist_ok=False)
    (suite / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    event(suite / "events.jsonl", "suite_created", suite_name=args.name, test_evaluated=False)
    frame = load_frozen(config)
    folder = Path(config["data"]["preparation"])
    for filename in ("manifest.csv", "splits.csv", "preparation.json"):
        shutil.copyfile(folder / filename, suite / filename)
    project = Path(__file__).resolve().parents[1]
    json_write(suite / "source_inventory_at_preparation.json", source_inventory(project))
    json_write(suite / "environment.json", environment())
    development = frame.loc[frame["split"].isin(["train", "val"])]
    counts = frame.groupby(["split", "n_levels"]).size().reset_index(name="n")
    counts.to_csv(suite / "coverage_by_split.csv", index=False)
    print("BUILDING_TRAIN_VAL_STATISTICS_ONLY", flush=True)
    stats = build_patch_statistics(frame, config, suite / "patch_statistics_train_val.csv")
    scalers = fit_scalers(frame, stats)
    json_write(suite / "scalers.json", scalers)
    baselines = run_baselines(frame, stats, suite / "simple_baselines", config)
    json_write(suite / "preparation_summary.json", {
        "prepared_utc": utc_now(), "suite": str(suite), "n_train": int((frame["split"] == "train").sum()),
        "n_val": int((frame["split"] == "val").sum()), "n_test_reserved": int((frame["split"] == "test").sum()),
        "n_development_patches": len(stats), "test_images_read": False, "test_predictions_generated": False,
        "target": config["data"]["target"], "manifest_sha256": sha256(suite / "manifest.csv"),
        "splits_sha256": sha256(suite / "splits.csv"), "statistics_sha256": sha256(suite / "patch_statistics_train_val.csv"),
        "simple_baselines": baselines, "evaluation_scope": "Development only; not independent validation."})
    event(suite / "events.jsonl", "preparation_completed", development_patches=len(stats))
    print("PREPARED", suite, flush=True)
    print(pd.DataFrame(baselines).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
