"""One frozen full experiment, followed once by held-out test evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bmd_regression.config import load_config, save_config
from bmd_regression.data.inventory import build_manifest
from bmd_regression.data.quality import check_image_content
from bmd_regression.data.splits import create_splits
from bmd_regression.evaluation.plots import plot_regression
from bmd_regression.evaluation.reporting import cohort_statistics, plot_learning_curves, regression_metrics_with_ci
from bmd_regression.training.engine import evaluate_checkpoint, fit
from bmd_regression.utils.artifacts import file_sha256, preparation_record, timestamp, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["output"]["root"])
    launchers = root / "launchers"
    launchers.mkdir(parents=True, exist_ok=True)
    status_path = launchers / f"{args.run_name}.status.json"
    started = time.monotonic()
    status = {"status": "running", "phase": "preparation", "started_utc": timestamp()}
    write_json(status_path, status)
    try:
        manifest, audit = build_manifest(config)
        splits = create_splits(manifest, config)
        prepared = root / "prepared" / args.run_name
        prepared.mkdir(parents=True, exist_ok=False)
        manifest.to_csv(prepared / "manifest.csv", index=False)
        splits.to_csv(prepared / "splits.csv", index=False)
        write_json(prepared / "audit.json", audit)
        save_config(config, prepared / "config.resolved.yaml")
        write_json(prepared / "preparation.json", preparation_record(config, prepared / "manifest.csv", prepared / "splits.csv"))
        print("FROZEN_COHORT", json.dumps({"patients": len(manifest), "splits": splits.split.value_counts().to_dict()}), flush=True)
        status.update(phase="image_quality", prepared=str(prepared))
        write_json(status_path, status)
        quality = check_image_content(manifest, config)
        quality.to_csv(prepared / "image_quality.csv", index=False)
        print(f"IMAGE_QUALITY_PASSED patches={len(quality)} cross_patient_duplicates=0", flush=True)
        status.update(phase="training")
        write_json(status_path, status)
        run = fit(config, prepared / "manifest.csv", prepared / "splits.csv", run_name=args.run_name)
        shutil.copyfile(prepared / "image_quality.csv", run / "image_quality.csv")
        write_json(run / "image_content_provenance.json", {"image_quality_csv_sha256": file_sha256(run / "image_quality.csv"),
                                                         "scope": "All selected input NPY file contents hashed before training."})
        snapshot = run / "code_snapshot"
        snapshot.mkdir()
        project = Path(config["_project_root"])
        for folder in ["src", "configs", "scripts", "tests", "docs"]:
            shutil.copytree(project / folder, snapshot / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ["README.md", "pyproject.toml"]:
            shutil.copyfile(project / name, snapshot / name)
        status.update(phase="final_evaluation", run_directory=str(run))
        write_json(status_path, status)
        checkpoint = run / "checkpoints/best.pt"
        test_directory = evaluate_checkpoint(checkpoint, run / "manifest.csv", run / "splits.csv", split="test")
        train_directory = evaluate_checkpoint(checkpoint, run / "manifest.csv", run / "splits.csv", split="train")
        reporting = config.get("reporting", {})
        parameters = {"n_bootstrap": reporting.get("bootstrap_samples", 2000), "seed": reporting.get("bootstrap_seed", 42)}
        results = {}
        for split, path in [("train", train_directory / "predictions.csv"), ("val", run / "validation_predictions.csv"), ("test", test_directory / "predictions.csv")]:
            frame = pd.read_csv(path, dtype={"patient_id": str})
            frame["residual"] = frame.y_pred - frame.y_true
            frame["absolute_error"] = frame.residual.abs()
            frame.to_csv(run / f"{split}_predictions.csv", index=False)
            results[split] = regression_metrics_with_ci(frame.y_true, frame.y_pred, **parameters)
            write_json(run / f"{split}_metrics_with_ci.json", results[split])
            plot_regression(frame, run / "figures" / split, split_label={"train": "Training: selected checkpoint", "val": "Validation: checkpoint selection", "test": "Held-out internal test"}[split])
        training_ids = set(splits.loc[splits.split == "train", "patient_id"])
        training_mean = float(manifest.loc[manifest.patient_id.isin(training_ids), "target"].mean())
        test_frame = pd.read_csv(run / "test_predictions.csv", dtype={"patient_id": str})
        baseline = regression_metrics_with_ci(test_frame.y_true, np.full(len(test_frame), training_mean), **parameters)
        write_json(run / "training_mean_baseline_test.json", {"training_mean_bmd": training_mean, **baseline})
        best = torch.load(checkpoint, map_location="cpu", weights_only=False)
        # Simple state_dict for model deployment, with its architecture YAML stored alongside.
        torch.save(best["model"], run / "checkpoints/model_weights.pt")
        plot_learning_curves(pd.read_csv(run / "history.csv"), run / "figures", best["epoch"])
        statistics = cohort_statistics(manifest, splits, run / "figures")
        statistics.to_csv(run / "cohort_statistics.csv", index=False)
        metric_rows = []
        for split, metrics in [*results.items(), ("test_training_mean_baseline", baseline)]:
            for metric in ["mae", "rmse", "r2", "pearson_r", "bias", "lower_loa", "upper_loa"]:
                metric_rows.append({"split": split, "n": metrics["n"], "metric": metric, "estimate": metrics[metric],
                                    **metrics["confidence_intervals_95"][metric]})
        pd.DataFrame(metric_rows).to_csv(run / "results_table.csv", index=False)
        report = ["# Experiment 001: plain 3D CNN", "", f"Selected checkpoint: epoch {best['epoch']} of {config['training']['epochs']}, chosen only by minimum validation Huber loss.",
                  "", "Target: one report-level L1–L4 BMD value (g/cm²). Inputs: T6–T12; at least three available levels; legacy per-patch z-score normalization and fixed position channel.",
                  "", "Frozen patient split uses five BMD quantile strata, seed 42; test count rounds upward and validation count rounds to nearest integer. No patient appears in more than one split. Held-out test predictions are generated only after all training epochs complete.",
                  "", "| Split | n | MAE (g/cm²) | RMSE (g/cm²) | Predictive R² | Pearson r |", "|---|---:|---:|---:|---:|---:|"]
        def formatted(value): return "undefined" if value is None else f"{value:.4f}"
        for split, values in [*results.items(), ("Test: training-mean baseline", baseline)]:
            report.append(f"| {split} | {values['n']} | {formatted(values['mae'])} | {formatted(values['rmse'])} | {formatted(values['r2'])} | {formatted(values['pearson_r'])} |")
        report.extend(["", "The JSON and CSV metric files include 95% paired-patient percentile bootstrap confidence intervals (2,000 resamples). They quantify held-out sampling uncertainty conditional on this fitted model, not uncertainty from retraining, alternative splits or repeated model selection.",
                       "", "Bland–Altman lines are mean difference and limits of agreement (bias ± 1.96 sample SD); these limits are not confidence intervals and rely on the usual distribution assumptions. Residuals use prediction minus reference. Predictive R² is not squared Pearson correlation.",
                       "", "Training curves use augmented training data and dropout; final training metrics use deterministic inference with the selected checkpoint. No test-based recalibration or fitted-line correction is applied.",
                       "", "This is one internal held-out experiment, not external validation, cross-validation, or evidence of clinical readiness. Labels and pairing are inherited from the current spreadsheets; unresolved duplicate IDs remain excluded. Per-patch normalization does not retain absolute HU calibration.",
                       "", "Weights: checkpoints/best.pt (selected model and provenance), checkpoints/last.pt (full resumable state), checkpoints/model_weights.pt (plain state_dict). PNG figures are 300 dpi; PDF and SVG are vector exports.",
                       "", "Reporting reference: Collins et al., TRIPOD+AI, BMJ 2024;385:e078378. https://www.bmj.com/content/385/bmj-2023-078378"])
        (run / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        write_json(run / "experiment_summary.json", {"status": "completed", "selected_epoch": best["epoch"], "results": results,
                                                   "test_mean_baseline": baseline, "test_directory": str(test_directory),
                                                   "elapsed_seconds": time.monotonic() - started, "completed_utc": timestamp()})
        status.update(status="completed", phase="completed", completed_utc=timestamp(), elapsed_seconds=time.monotonic() - started)
        write_json(status_path, status)
        print("EXPERIMENT_COMPLETE", str(run), json.dumps(results["test"]), flush=True)
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error), failed_utc=timestamp())
        write_json(status_path, status)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
