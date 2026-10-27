"""Finite queue with source verification and explicit failure preservation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import yaml
from regression import sha, write_json


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".yaml", ".md") and "__pycache__" not in p.parts}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--group", type=Path, required=True); args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")); group = args.group
    # Corrected phase2 is a fresh child directory. Phase1 extraction is shared
    # read-only; the failed phase2 registration and all its traces remain intact.
    extraction_group = group.parent if group.name == "phase2_corrected_v002" else group
    group.mkdir(parents=True, exist_ok=False)
    assert not (group/"modelling_registration.json").exists(), "No duplicate queue or automatic restart"
    inv = inventory(root)
    write_json(group/"modelling_registration.json", {"utc": datetime.now(timezone.utc).isoformat(),
               "source_inventory": inv, "fixed_traditional_runs": 30, "fixed_incremental_runs": 30,
               "frozen_existing_encoders": 15, "new_neural_training": False,
               "primary_metric": "mae", "holdout_images_read": False})
    def verify():
        assert inventory(root) == inv, "Frozen phase2 source changed"
    def run(script, extra):
        verify()
        cmd = [sys.executable, "-B", "-u", str(root/"scripts"/script), "--config", str(args.config), *extra]
        print("STAGE", script, flush=True)
        with (group/(script+".log")).open("x") as log:
            subprocess.run(cmd, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify()
    try:
        write_json(group/"group_status.json", {"status": "running", "stage": "frozen_features", "holdout_images_read": False})
        run("frozen_features.py", ["--out", str(group/"frozen_features")])
        status_file = extraction_group/"extraction/status.json"
        while True:
            if (extraction_group/"extraction/failure.json").exists():
                raise RuntimeError("Feature extraction failed; preserve results and diagnose")
            if status_file.exists() and json.loads(status_file.read_text()).get("status") == "completed":
                break
            launcher = json.loads((extraction_group/"extraction_launcher.json").read_text())
            assert Path(f"/proc/{launcher['pid']}").exists(), "Extraction process absent without completion"
            time.sleep(10)
        features = extraction_group/"extraction/patch_features.csv"
        write_json(group/"group_status.json", {"status": "running", "stage": "traditional_regression", "holdout_images_read": False})
        run("regression.py", ["--features", str(features), "--out", str(group/"regression")])
        write_json(group/"group_status.json", {"status": "running", "stage": "incremental_regression", "holdout_images_read": False})
        run("incremental_regression.py", ["--features", str(features), "--latents", str(group/"frozen_features"),
                                        "--out", str(group/"incremental")])
        write_json(group/"group_status.json", {"status": "modelling_completed", "stage": "awaiting_independent_analysis",
                   "traditional_runs": 30, "incremental_runs": 30, "holdout_images_read": False})
        print("MODELLING_COMPLETED", flush=True)
    except BaseException as exc:
        write_json(group/"group_status.json", {"status": "failed", "error": repr(exc), "holdout_images_read": False})
        raise


if __name__ == "__main__":
    main()
