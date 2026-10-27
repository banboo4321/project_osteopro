"""Load inherited YAML configurations and resolve paths explicitly."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import yaml


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read(path: Path, seen: set[Path]) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular YAML inheritance: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _merge(_read(path.parent / parent, seen | {path}), data)


def validate_config(config: dict) -> None:
    required = {"experiment", "data", "model", "training", "validation", "output"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    name = config["experiment"]["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
        raise ValueError("Experiment name must be a plain filename")
    data = config["data"]
    vertebrae = data["vertebrae"]
    if not vertebrae or len(set(vertebrae)) != len(vertebrae):
        raise ValueError("data.vertebrae must contain distinct ordered positions")
    if not set(vertebrae) <= {f"T{i}" for i in range(6, 13)}:
        raise ValueError("This baseline accepts only T6 through T12")
    if len(data["patch_shape"]) != 3 or any(int(v) <= 0 for v in data["patch_shape"]):
        raise ValueError("data.patch_shape must be a positive D,H,W shape")
    if not 1 <= data["minimum_vertebrae"] <= len(vertebrae):
        raise ValueError("Invalid minimum_vertebrae")
    if data["normalization"]["mode"] != "per_patch_zscore":
        raise ValueError("The current baseline preserves legacy per-patch z-score normalization")
    if data["normalization"]["epsilon"] <= 0:
        raise ValueError("Normalization epsilon must be positive")
    if data["position_encoding"] not in {"fraction", "tenths"}:
        raise ValueError("Unsupported position channel")
    if not 0 <= data["training_flip_probability"] <= 1:
        raise ValueError("Flip probability must be in [0,1]")
    if not data["target_column"]:
        raise ValueError("An explicitly confirmed target column is required")
    if config["model"]["in_channels"] != 2:
        raise ValueError("The baseline requires image and position channels")
    training = config["training"]
    if training.get("amp_dtype", "float16") not in {"float16", "bfloat16"}:
        raise ValueError("AMP precision must be float16 or bfloat16")
    if training["epochs"] < 1 or training["batch_size"] < 1 or training["num_workers"] < 0:
        raise ValueError("Invalid epochs, batch size, or worker count")
    if training["loss"] not in {"huber", "mse"}:
        raise ValueError("Loss must be huber or mse")
    if training["huber_delta"] <= 0 or training["learning_rate"] <= 0:
        raise ValueError("Huber delta and learning rate must be positive")
    if training["scheduler"]["name"] not in {"cosine", "plateau", "none"}:
        raise ValueError("Unsupported scheduler")
    if config["validation"]["protocol"] not in {"holdout", "kfold", "train_val_test"}:
        raise ValueError("Validation protocol must be holdout, kfold or train_val_test")
    if config["validation"]["protocol"] == "train_val_test":
        validation = config["validation"]
        if not 0 < validation["test_fraction"] < 1 - validation["fraction"]:
            raise ValueError("Invalid independent test fraction")
        if validation.get("stratification_bins", 5) < 2:
            raise ValueError("At least two BMD strata are required")
    if not 0 < config["validation"]["fraction"] < 1:
        raise ValueError("Validation fraction must lie between zero and one")
    if config["validation"]["n_folds"] < 2:
        raise ValueError("At least two folds are required")


def load_config(path: str | Path) -> dict[str, Any]:
    """Resolve dataset paths relative to the repository, never the shell's cwd."""
    path = Path(path).resolve()
    config = _read(path, set())
    repository = path.parent.parent
    data_root = (repository / config["data"]["root"]).resolve()
    config["data"]["root"] = str(data_root)
    for source in config["data"]["image_sources"]:
        source["directory"] = str((data_root / source["directory"]).resolve())
    for source in config["data"]["label_sources"]:
        source["file"] = str((data_root / source["file"]).resolve())
    config["output"]["root"] = str((repository / config["output"]["root"]).resolve())
    config["_project_root"] = str(repository)
    config["_config_path"] = str(path)
    validate_config(config)
    return config


def save_config(config: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
