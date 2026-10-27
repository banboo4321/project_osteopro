"""Read every selected patch before training and freeze voxel-content digests."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def check_image_content(manifest: pd.DataFrame, config: dict, workers: int = 4) -> pd.DataFrame:
    tasks = [(str(row.patient_id), level, str(row[f"path_{level}"]))
             for _, row in manifest.iterrows() for level in config["data"]["vertebrae"]
             if str(row[f"path_{level}"]).strip()]
    expected = tuple(config["data"]["patch_shape"])

    def inspect(task):
        patient, level, name = task
        content = Path(name).read_bytes()
        patch = np.load(BytesIO(content), allow_pickle=False)
        if patch.shape != expected or not np.issubdtype(patch.dtype, np.number) or np.iscomplexobj(patch):
            raise ValueError(f"Invalid patch shape or dtype: {patient} {level} {name}")
        if not np.isfinite(patch).all():
            raise ValueError(f"Nonfinite image values: {patient} {level} {name}")
        std = float(patch.std(dtype=np.float64))
        if std <= config["data"]["normalization"]["epsilon"]:
            raise ValueError(f"Constant or near-constant patch requires review: {patient} {level} {name}")
        return {"patient_id": patient, "vertebra": level, "path": name,
                "sha256": sha256(content).hexdigest(), "dtype": str(patch.dtype),
                "shape": str(list(patch.shape)), "minimum": float(patch.min()),
                "maximum": float(patch.max()), "mean": float(patch.mean(dtype=np.float64)), "std": std}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = pd.DataFrame(pool.map(inspect, tasks))
    duplicated = result.groupby("sha256").patient_id.nunique()
    if (duplicated > 1).any():
        detail = result[result.sha256.isin(duplicated[duplicated > 1].index)]
        raise ValueError(f"Identical patch content across different IDs requires review: {detail[['patient_id', 'vertebra']].to_dict('records')}")
    return result
