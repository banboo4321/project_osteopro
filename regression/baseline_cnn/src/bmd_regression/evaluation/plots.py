"""Save regression figures without opening a desktop window."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import _validated_pair, regression_metrics


def _finish(fig: plt.Figure, destination: Path) -> None:
    fig.tight_layout()
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_regression(predictions: pd.DataFrame, out_dir: Path, split_label: str = "Validation") -> dict[str, Path]:
    """Save scatter, residual and Bland-Altman figures for patient predictions.

    ``predictions`` must contain ``patient_id``, ``y_true`` and ``y_pred``.
    Metrics are computed on the supplied predictions without calibration or
    fitted-line correction. The caller determines whether they are validation,
    out-of-fold, or independent test predictions.
    """
    required = {"patient_id", "y_true", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    true, pred = _validated_pair(predictions["y_true"], predictions["y_pred"])
    metrics = regression_metrics(true, pred)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "scatter": out_dir / "prediction_scatter.png",
        "residuals": out_dir / "residuals.png",
        "bland_altman": out_dir / "bland_altman.png",
    }
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true, pred, alpha=0.7, s=28, edgecolors="none")
    low, high = float(min(true.min(), pred.min())), float(max(true.max(), pred.max()))
    margin = 0.05 * (high - low) if high > low else max(abs(low) * 0.05, 0.05)
    limits = [low - margin, high + margin]
    ax.plot(limits, limits, color="black", linestyle="--", linewidth=1.3, label="Identity (y = x)")
    ax.set(xlim=limits, ylim=limits, xlabel="Reference BMD (g/cm²)", ylabel="Predicted BMD (g/cm²)", title=split_label)
    ax.set_aspect("equal", adjustable="box")
    r2_label = "undefined" if metrics["r2"] is None else f"{metrics['r2']:.3f}"
    annotation = f"n = {metrics['n']}\nPrediction R² = {r2_label}\nMAE = {metrics['mae']:.4f}\nRMSE = {metrics['rmse']:.4f}"
    ax.text(0.04, 0.96, annotation, transform=ax.transAxes, va="top")
    ax.legend(loc="lower right")
    _finish(fig, outputs["scatter"])

    residual = pred - true
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(true, residual, alpha=0.7, s=28, edgecolors="none")
    ax.axhline(0, color="black", linestyle="--", linewidth=1.3)
    ax.set(xlabel="Reference BMD (g/cm²)", ylabel="Prediction minus reference (g/cm²)", title=f"{split_label} (n={len(true)})")
    _finish(fig, outputs["residuals"])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter((pred + true) / 2, residual, alpha=0.7, s=28, edgecolors="none")
    bias = float(residual.mean())
    ax.axhline(bias, color="black", linewidth=1.3, label=f"Mean difference = {bias:.4f}")
    if len(residual) >= 2:
        sd = float(residual.std(ddof=1))
        for limit, name in [(bias - 1.96 * sd, "Lower"), (bias + 1.96 * sd, "Upper")]:
            ax.axhline(limit, color="tab:red", linestyle="--", linewidth=1.1,
                       label=f"{name} 95% limit = {limit:.4f}")
    ax.set(xlabel="Mean of prediction and reference (g/cm²)",
           ylabel="Prediction minus reference (g/cm²)", title=f"{split_label} (n={len(true)})")
    ax.legend(fontsize=9)
    _finish(fig, outputs["bland_altman"])
    return outputs
