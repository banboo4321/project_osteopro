"""Cheap train-only-fitted baselines; validation is explicitly developmental."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import json_write
from .reporting import metrics, prediction_figures


def run_baselines(frame, stats, folder, config):
    folder.mkdir(exist_ok=False)
    development = frame.loc[frame["split"].isin(["train", "val"])].reset_index(drop=True)
    ids = development.patient_id.tolist()
    lookup = {(str(r["patient_id"]), int(r["level"])): r for r in stats.to_dict("records")}
    flags, intensity = [], []
    for pid in ids:
        available = [(pid, level) in lookup for level in config["data"]["levels"]]
        flags.append([int(value) for value in available])
        intensity.append([lookup[(pid, level)][stat] if (pid, level) in lookup else np.nan
                          for level in config["data"]["levels"] for stat in ("mean", "std")])
    flags, intensity = np.asarray(flags, dtype=float), np.asarray(intensity, dtype=float)
    train, val = development["split"].eq("train").to_numpy(), development["split"].eq("val").to_numpy()
    y = development.target.to_numpy()
    candidates, selected = [], []
    mean_prediction = np.full(val.sum(), y[train].mean())
    candidates.append({"model": "training_mean", "alpha": None, **metrics(y[val], mean_prediction)})
    selected.append(candidates[-1])
    base = development.loc[val, ["patient_id", "image_source", "n_levels"]].copy()
    base["y_true"] = y[val]
    base["y_pred"] = mean_prediction
    base.to_csv(folder / "training_mean_validation_predictions.csv", index=False)
    for name, features in (("coverage_mask_ridge", flags),
                           ("raw_statistics_and_mask_ridge", np.concatenate([intensity, flags], axis=1))):
        best = None
        for alpha in (.1, 1.0, 10.0, 100.0):
            estimator = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
            estimator.fit(features[train], y[train])
            predicted = estimator.predict(features[val])
            record = {"model": name, "alpha": alpha, **metrics(y[val], predicted)}
            candidates.append(record)
            if best is None or record["mae"] < best[0]["mae"]:
                best = (record, predicted, estimator)
        selected.append(best[0])
        predictions = base.copy()
        predictions["y_pred"] = best[1]
        predictions.to_csv(folder / f"{name}_validation_predictions.csv", index=False)
        prediction_figures(predictions, folder / name, title=f"Development validation: {name}")
        # Numeric parameters only, avoiding nonportable pickled estimators.
        imputer, scaler, ridge = best[2].steps[0][1], best[2].steps[1][1], best[2].steps[2][1]
        json_write(folder / f"{name}_parameters.json", {"imputer": imputer.statistics_.tolist(),
                   "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                   "coefficients": ridge.coef_.tolist(), "intercept": float(ridge.intercept_),
                   "alpha": best[0]["alpha"], "fitted_on": "training only", "alpha_selection": "validation MAE"})
    pd.DataFrame(candidates).to_csv(folder / "all_validation_candidates.csv", index=False)
    pd.DataFrame(selected).to_csv(folder / "selected_validation_baselines.csv", index=False)
    json_write(folder / "scope.json", {"scope": "Development validation; alpha selected on these same 58 patients.",
               "test_evaluated": False, "n_train": int(train.sum()), "n_val": int(val.sum())})
    return selected
