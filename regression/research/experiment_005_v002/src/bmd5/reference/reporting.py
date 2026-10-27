"""Patient-level metrics and exportable development figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import json_write


def metrics(true, predicted):
    true, predicted = np.asarray(true, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if true.ndim != 1 or true.shape != predicted.shape or not len(true):
        raise ValueError("Expected equal nonempty patient-level prediction vectors")
    if not np.isfinite(true).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite target/prediction")
    error = predicted - true
    denominator = np.square(true - true.mean()).sum()
    correlation = np.corrcoef(true, predicted)[0, 1] if len(true) > 1 and np.std(true) > 0 and np.std(predicted) > 1e-12 else None
    error_std = error.std(ddof=1) if len(error) > 1 else 0.0
    return {"n": len(true), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "r2": float(1 - np.square(error).sum() / denominator) if denominator > 0 else None,
            "pearson_r": float(correlation) if correlation is not None else None,
            "bias": float(error.mean()), "lower_loa": float(error.mean() - 1.96 * error_std),
            "upper_loa": float(error.mean() + 1.96 * error_std)}


def bootstrap(true, predicted, samples, seed):
    true, predicted = np.asarray(true), np.asarray(predicted)
    generator = np.random.default_rng(seed)
    records = [metrics(true[indices], predicted[indices]) for indices in
               generator.integers(0, len(true), size=(samples, len(true)))]
    return {key: {"lower": float(np.quantile(values, .025)), "upper": float(np.quantile(values, .975))}
            for key in ("mae", "rmse", "r2", "pearson_r", "bias")
            if (values := [r[key] for r in records if r[key] is not None])}


def save_figure(figure, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def prediction_figures(frame, folder, title="Development validation; selected checkpoint"):
    from pathlib import Path
    folder = Path(folder)
    result = metrics(frame.y_true, frame.y_pred)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    low = min(frame.y_true.min(), frame.y_pred.min()) - .03
    high = max(frame.y_true.max(), frame.y_pred.max()) + .03
    axes[0].scatter(frame.y_true, frame.y_pred, s=23, alpha=.8, edgecolor="white", linewidth=.4)
    axes[0].plot([low, high], [low, high], "k--", lw=1)
    axes[0].set(xlim=(low, high), ylim=(low, high), xlabel="Report BMD (g/cm²)", ylabel="Predicted BMD (g/cm²)")
    axes[0].text(.04, .96, f"n={result['n']}\nMAE={result['mae']:.4f}\nPredictive R²={result['r2']:.3f}",
                 transform=axes[0].transAxes, va="top")
    average, difference = (frame.y_true + frame.y_pred) / 2, frame.y_pred - frame.y_true
    axes[1].scatter(average, difference, s=23, alpha=.8, edgecolor="white", linewidth=.4)
    for key, color in (("bias", "black"), ("lower_loa", "gray"), ("upper_loa", "gray")):
        axes[1].axhline(result[key], color=color, linestyle="--", lw=1)
    axes[1].set(xlabel="Mean of report and prediction (g/cm²)", ylabel="Prediction − report (g/cm²)")
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    save_figure(figure, folder / "validation_regression")


def training_figures(history, folder, warmup_epochs):
    from pathlib import Path
    data = pd.DataFrame(history)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].plot(data.epoch, data.train_loss, label="Training objective")
    axes[0].plot(data.epoch, data.val_loss, label="Validation Huber")
    axes[0].set(ylabel="Standardized-target loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(data.epoch, data.val_mae)
    axes[1].set(ylabel="Validation MAE (g/cm²)")
    axes[2].plot(data.epoch, data.val_r2)
    axes[2].set(ylabel="Validation predictive R²")
    for axis in axes:
        axis.axvline(warmup_epochs + .5, color="gray", ls=":", lw=1)
        axis.set(xlabel="Epoch")
        axis.grid(alpha=.2)
    figure.tight_layout()
    save_figure(figure, Path(folder) / "training_curves")


def finish_report(run, predictions, history, config, best_epoch):
    result = metrics(predictions.y_true, predictions.y_pred)
    result.update({"selected_epoch": best_epoch, "split": "development_validation",
                   "checkpoint_selection": "minimum validation MAE after CNN warmup",
                   "evaluation_scope": "Used for model development and checkpoint selection; not independent confirmation.",
                   "confidence_intervals_95": bootstrap(predictions.y_true.to_numpy(), predictions.y_pred.to_numpy(),
                                                        config["reporting"]["bootstrap_resamples"],
                                                        config["reporting"]["analysis_seed"]),
                   "bootstrap_scope": "Patient resampling conditional on selected fitted model; excludes training/model-selection variability."})
    json_write(run / "validation_metrics.json", result)
    prediction_figures(predictions, run / "figures")
    training_figures(history, run / "figures", config["training"]["warmup_epochs"])
    subgroup = []
    for column in ("image_source", "n_levels"):
        for value, group in predictions.groupby(column):
            subgroup.append({"variable": column, "group": str(value), **metrics(group.y_true, group.y_pred)})
    pd.DataFrame(subgroup).to_csv(run / "validation_subgroups.csv", index=False)
    return result
