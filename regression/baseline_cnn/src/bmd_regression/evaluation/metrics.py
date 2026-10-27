"""Regression metrics with predictive R-squared distinct from correlation."""

from typing import Any

import numpy as np
from sklearn.metrics import r2_score


def _validated_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate one finite target and prediction per patient."""
    try:
        true = np.asarray(y_true, dtype=np.float64)
        pred = np.asarray(y_pred, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Targets and predictions must be numeric vectors") from exc
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("Targets and predictions must be one-dimensional vectors")
    if true.size == 0 or true.size != pred.size:
        raise ValueError("Targets and predictions must have equal nonzero lengths")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Targets and predictions must contain only finite values")
    return true, pred


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, int | float | None]:
    """Return JSON-safe ``n``, ``mae``, ``rmse``, ``r2`` and ``pearson_r``.

    ``r2`` is sklearn's predictive coefficient of determination, not the
    squared Pearson correlation displayed by the earlier plotting scripts.
    R-squared is undefined for one sample or constant targets. Correlation
    is also undefined when predictions are constant. Undefined values are
    represented by ``None`` rather than a misleading finite score or NaN.
    """
    true, pred = _validated_pair(y_true, y_pred)
    n = int(true.size)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        error = pred - true
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(np.square(error))))
    if not np.isfinite(mae) or not np.isfinite(rmse):
        raise ValueError("The input magnitudes do not permit finite error metrics")

    r2: float | None = None
    pearson_r: float | None = None
    if n >= 2 and not np.all(true == true[0]):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r2 = float(r2_score(true, pred, force_finite=False))
            if not np.all(pred == pred[0]):
                pearson_r = float(np.corrcoef(true, pred)[0, 1])
        if not np.isfinite(r2):
            raise ValueError("The input magnitudes do not permit finite R-squared")
        if pearson_r is not None:
            if not np.isfinite(pearson_r):
                raise ValueError("The input magnitudes do not permit finite correlation")
            pearson_r = float(np.clip(pearson_r, -1.0, 1.0))
    return {"n": n, "mae": mae, "rmse": rmse, "r2": r2, "pearson_r": pearson_r}
