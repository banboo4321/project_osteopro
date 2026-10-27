"""Matched train-only pipelines; no preselected historical radiomic features."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import yaml


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    slope, intercept = np.polyfit(pred, y, 1) if pred.std() > 0 else (float("nan"), float("nan"))
    return {"n": len(y), "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": float(r2_score(y, pred)),
            "bias": float((pred-y).mean()), "calibration_intercept": float(intercept),
            "calibration_slope": float(slope)}


def wide_features(features):
    assert not features.duplicated(["patient_id", "level"]).any()
    cols = [c for c in features if "__" in c and not c.startswith("qc__")]
    wide = features.pivot(index="patient_id", columns="level", values=cols)
    wide.columns = [f"T{int(level)}::{feature}" for feature, level in wide.columns]
    wide = wide.sort_index(axis=1)
    for level in range(6, 13):
        present = set(features.loc[features.level.eq(level), "patient_id"])
        wide[f"present_T{level}"] = [float(pid in present) for pid in wide.index]
    return wide.astype(float)


def select_columns(wide, method):
    available = [c for c in wide if c.startswith("present_")]
    if method == "hu_ridge":
        selected = [c for c in wide if "::body_hu__" in c or "::internal_hu__" in c]
    elif method == "body_lasso":
        selected = [c for c in wide if "::body__original_" in c]
    elif method == "whole_lasso":
        selected = [c for c in wide if "::whole__original_" in c]
    elif method == "deep_ridge":
        return [c for c in wide if c.startswith("deep_")]
    else:
        selected = [c for c in wide if "::body__original_" in c or "::whole__original_" in c or "::internal_hu__" in c]
        if method == "fusion_ridge":
            selected += [c for c in wide if c.startswith("deep_")]
    assert selected
    return selected + available


def drop_levels(wide, keep):
    result = wide.copy()
    for level in range(6, 13):
        if level not in keep:
            for col in result:
                if col.startswith(f"T{level}::"):
                    result[col] = np.nan
            result[f"present_T{level}"] = 0.
    return result


def pipeline_and_grid(method, config):
    reg = config["regression"]
    if "lasso" in method:
        estimator = Lasso(max_iter=reg["lasso_max_iter"], tol=1e-5, selection="cyclic")
        grid = {"regressor__alpha": reg["lasso_alphas"]}
    elif "svr" in method:
        estimator = SVR(kernel="rbf")
        grid = {"regressor__C": reg["svr_C"], "regressor__epsilon": reg["svr_epsilon"],
                "regressor__gamma": reg["svr_gamma"]}
    else:
        estimator = Ridge(solver="svd")
        grid = {"regressor__alpha": reg["ridge_alphas"]}
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("variance", VarianceThreshold(0.)), ("scale", StandardScaler()),
                         ("regressor", estimator)])
    return pipeline, grid


def fit_one(method, frame, parts, wide, config, out, fold, seed=None):
    out.mkdir(parents=True, exist_ok=False)
    columns = select_columns(wide, method)
    truth = frame.set_index("patient_id")["target"]
    ids = {role: sorted(parts.loc[(parts.fold == fold) & (parts.role == role), "patient_id"])
           for role in ("train", "inner_val", "outer")}
    assert {k: len(v) for k, v in ids.items()} == {"train": 211, "inner_val": 53, "outer": 66}
    assert len(set(sum(ids.values(), []))) == 330
    pipe, grid = pipeline_and_grid(method, config)
    cv = KFold(config["regression"]["inner_cv_folds"], shuffle=True,
               random_state=config["regression"]["inner_cv_seed"] + fold)
    cv_splits = list(cv.split(ids["train"]))
    search = GridSearchCV(pipe, grid, scoring=config["regression"]["search_metric"], cv=cv_splits,
                          n_jobs=config["regression"]["jobs"], refit=True, error_score="raise",
                          return_train_score=True)
    start = time.monotonic()
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            search.fit(wide.loc[ids["train"], columns], truth.loc[ids["train"]])
        model = search.best_estimator_
        estimator = model.named_steps["regressor"]
        if hasattr(estimator, "n_iter_") and "lasso" in method:
            assert estimator.n_iter_ < config["regression"]["lasso_max_iter"], "Selected Lasso did not converge"
        pd.DataFrame(search.cv_results_).to_csv(out / "cv_results.csv", index=False)
        joblib.dump({"pipeline": model, "columns": columns}, out / "model.joblib", compress=3)
        write_json(out / "training_scope.json", {"fold": fold, "seed": seed, "ids": ids,
                   "cv_ids": [{"train": [ids['train'][i] for i in a], "validation": [ids['train'][i] for i in b]}
                              for a, b in cv_splits], "feature_columns": columns,
                   "preprocessing_fitted_inside_each_cv_fold": True, "refit_patients": 211,
                   "inner_validation_used_for_fit": False, "outer_used_for_fit": False})
        rows, all_metrics = [], {}
        loaded = joblib.load(out / "model.joblib")
        for role, patient_ids in ids.items():
            x = wide.loc[patient_ids, columns]
            with threadpool_limits(limits=1):
                predictions = model.predict(x)
                replay = loaded["pipeline"].predict(x)
            assert np.array_equal(predictions, replay), "Saved model replay mismatch"
            output = pd.DataFrame({"patient_id": patient_ids, "y_true": truth.loc[patient_ids].values,
                                   "y_pred": predictions, "fold": fold, "method": method})
            if seed is not None:
                output["seed"] = seed
            output.to_csv(out / f"{role}_predictions.csv", index=False)
            saved = pd.read_csv(out / f"{role}_predictions.csv", float_precision="round_trip")
            assert np.array_equal(saved.y_pred.to_numpy(), replay)
            all_metrics[role] = metrics(output.y_true, predictions)
            if role == "outer": rows = output
        support = model.named_steps["variance"].get_support()
        if hasattr(estimator, "coef_"):
            pd.DataFrame({"feature": np.array(columns)[support], "coefficient": estimator.coef_}).to_csv(out / "coefficients.csv", index=False)
        result = {"status": "completed", "method": method, "fold": fold, "seed": seed,
                  "best_parameters": search.best_params_, "best_training_cv_mae": -float(search.best_score_),
                  "metrics": all_metrics, "model_sha256": sha(out / "model.joblib"),
                  "saved_model_prediction_replay_exact": True, "selected_lasso_iterations": getattr(estimator, "n_iter_", None),
                  "captured_warnings": [str(w.message) for w in caught],
                  "seconds": time.monotonic()-start, "holdout_images_read": False}
        write_json(out / "status.json", result)
        print(json.dumps({k: result[k] for k in ["method", "fold", "seed", "status", "seconds"]}), flush=True)
        return rows, result
    except BaseException as exc:
        write_json(out / "failure.json", {"error": repr(exc), "method": method, "fold": fold, "seed": seed})
        raise


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(); config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    old = Path(config["study"]["previous_group"])
    frame = pd.read_csv(old / "development_manifest.csv", dtype={"patient_id": str}, float_precision="round_trip")
    parts = pd.read_csv(old / "partitions.csv", dtype={"patient_id": str})
    features = pd.read_csv(args.features, dtype={"patient_id": str})
    wide = wide_features(features)
    assert set(wide.index) == set(frame.patient_id) and len(wide) == 330
    registration = {"config_sha256": sha(args.config), "features_sha256": sha(args.features),
                    "manifest_sha256": sha(old / "development_manifest.csv"),
                    "partitions_sha256": sha(old / "partitions.csv"),
                    "planned_runs": 30, "methods": config["regression"]["baseline_methods"],
                    "historical_36_feature_list_used": False, "holdout_images_read": False}
    write_json(args.out / "registration.json", registration)
    all_predictions, results = [], []
    for fold in range(5):
        candidates = []
        for method in config["regression"]["baseline_methods"]:
            pred, result = fit_one(method, frame, parts, wide, config, args.out / f"fold{fold}" / method, fold)
            all_predictions.append(pred); results.append(result); candidates.append((pred, result))
            write_json(args.out / "status.json", {"status": "running", "completed": len(results), "planned": 30})
        pred, result = min(candidates, key=lambda x: (x[1]["metrics"]["inner_val"]["mae"], x[1]["method"]))
        selected = pred.copy(); selected["selected_method"] = result["method"]; selected["method"] = "selected_traditional"
        all_predictions.append(selected)
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(args.out / "outer_predictions.csv", index=False)
    summaries = [{"method": name, **metrics(g.y_true, g.y_pred)} for name, g in predictions.groupby("method")]
    assert all(r["n"] == 330 for r in summaries)
    pd.DataFrame(summaries).to_csv(args.out / "summary_metrics.csv", index=False)
    assert sha(args.features) == registration["features_sha256"] and sha(args.config) == registration["config_sha256"]
    write_json(args.out / "status.json", {"status": "completed", "completed": 30, "planned": 30,
               "all_saved_models_replayed": True, "holdout_images_read": False})
    print(pd.DataFrame(summaries).to_json(orient="records"), flush=True)


if __name__ == "__main__":
    main()
