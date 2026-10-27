"""Patient-level uncertainty estimates and reproducible scientific reports."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import _validated_pair, regression_metrics


def _agreement(true, pred):
    error = pred - true
    bias = float(error.mean())
    sd = float(error.std(ddof=1)) if len(error) > 1 else None
    return {"bias": bias, "lower_loa": bias - 1.96 * sd if sd is not None else None,
            "upper_loa": bias + 1.96 * sd if sd is not None else None}


def regression_metrics_with_ci(y_true, y_pred, n_bootstrap=2000, seed=42):
    """Percentile CIs resample paired patient predictions, without refitting."""
    true, pred = _validated_pair(y_true, y_pred)
    point = {**regression_metrics(true, pred), **_agreement(true, pred)}
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in point if key != "n"}
    if n_bootstrap < 100:
        raise ValueError("At least 100 bootstrap resamples are required")
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(true), len(true))
        estimates = {**regression_metrics(true[indices], pred[indices]), **_agreement(true[indices], pred[indices])}
        for key in samples:
            if estimates[key] is not None:
                samples[key].append(estimates[key])
    ci = {key: {"lower": float(np.percentile(values, 2.5)) if values else None,
                "upper": float(np.percentile(values, 97.5)) if values else None,
                "valid_resamples": len(values)} for key, values in samples.items()}
    return {**point, "confidence_intervals_95": ci,
            "bootstrap": {"method": "paired-patient percentile", "resamples": n_bootstrap, "seed": seed,
                          "scope": "Conditional on the fixed fitted model; training and split variability are not included."}}


def save_figure(fig, path: Path):
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(path.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(history: pd.DataFrame, out_dir: Path, best_epoch: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    epoch = history.epoch
    axes[0, 0].plot(epoch, history.train_loss, label="Training (augmentation + dropout)")
    axes[0, 0].plot(epoch, history.val_loss, label="Validation")
    axes[0, 0].set(ylabel="Huber loss", title="Loss during training")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(epoch, history.val_mae, label="Validation MAE")
    axes[0, 1].plot(epoch, history.val_rmse, label="Validation RMSE")
    axes[0, 1].set(ylabel="Error (g/cm²)", title="Validation error")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].plot(epoch, history.val_r2)
    axes[1, 0].axhline(0, color="grey", linestyle=":")
    axes[1, 0].set(ylabel="Predictive R²", title="Validation predictive R²")
    axes[1, 1].plot(epoch, history.learning_rate)
    axes[1, 1].set(ylabel="Learning rate", title="Prespecified cosine schedule")
    for ax in axes.flat:
        ax.axvline(best_epoch, color="tab:red", linestyle="--", linewidth=1, label="Selected epoch")
        ax.set(xlabel="Epoch")
    save_figure(fig, out_dir / "learning_curves")


def cohort_statistics(manifest: pd.DataFrame, splits: pd.DataFrame, out_dir: Path):
    frame = manifest.merge(splits[splits.fold == 0], on="patient_id", validate="one_to_one")
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(frame.target.min(), frame.target.max(), 16)
    for split, group in frame.groupby("split", sort=False):
        values = group.target.to_numpy(float)
        rows.append({"split": split, "n": len(group), "bmd_mean": float(values.mean()),
                     "bmd_sd": float(values.std(ddof=1)), "bmd_median": float(np.median(values)),
                     "bmd_min": float(values.min()), "bmd_max": float(values.max()),
                     "batch_2025": int((group.image_source == "batch_2025").sum()) if "image_source" in group else None,
                     "batch_2026": int((group.image_source == "batch_2026").sum()) if "image_source" in group else None})
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5, label=f"{split} (n={len(group)})")
    ax.set(xlabel="Report L1–L4 BMD (g/cm²)", ylabel="Density", title="Frozen patient cohorts")
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_dir / "cohort_bmd_distribution")
    return pd.DataFrame(rows)
