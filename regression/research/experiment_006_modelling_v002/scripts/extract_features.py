"""Label-blind extraction from hash-linked retained masks and existing CT patches."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import concurrent.futures
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
import yaml


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scalar(value):
    x = float(value)
    return x if np.isfinite(x) else None


def extract(item):
    row, masks_root, parameter_file, destination = item
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    path = Path(row["path"])
    assert sha(path) == row["sha256"]
    mask_path = Path(masks_root) / row["mask_file"]
    assert sha(mask_path) == row["mask_file_sha256"]
    hu = np.load(path, allow_pickle=False)
    assert hu.shape == (96, 128, 128) and hu.dtype == np.float32 and np.isfinite(hu).all()
    result = {"patient_id": row["patient_id"], "level": int(row["level"]),
              "image_sha256": row["sha256"], "mask_sha256": row["mask_file_sha256"]}
    with np.load(mask_path, allow_pickle=False) as bundle:
        assert str(bundle["image_npy_sha256"]) == row["sha256"]
        meta = json.loads(str(bundle["metadata_json"]))
        image = sitk.GetImageFromArray(hu)
        grid = meta["grid"]
        image.SetSpacing(tuple(grid["spacing_xyz_mm"]))
        image.SetDirection(tuple(np.asarray(grid["direction_lps"]).ravel()))
        image.SetOrigin(tuple(grid["origin_lps_mm"]))
        extractor = featureextractor.RadiomicsFeatureExtractor(str(parameter_file))
        for name, region in (("body", "body_mask"), ("whole", "whole_mask")):
            mask_array = (bundle[region] > 0).astype(np.uint8)
            mask = sitk.GetImageFromArray(mask_array); mask.CopyInformation(image)
            values = extractor.execute(image, mask, label=1)
            result.update({name + "__" + k: scalar(v) for k, v in values.items() if k.startswith("original_")})
        for name, region in (("body_hu", "body_mask"), ("internal_hu", "internal_proxy_mask")):
            mask = bundle[region] > 0
            values = hu[mask].astype(np.float64)
            assert len(values) > 0
            result.update({name + "__Mean": float(values.mean()), name + "__Median": float(np.median(values)),
                           name + "__Std": float(values.std()), name + "__Volume": float(mask.sum())})
            for q in (10, 25, 75, 90):
                result[f"{name}__P{q}"] = float(np.percentile(values, q))
        result.update({"qc__body_patch_fraction": float((bundle["body_mask"] > 0).mean()),
                       "qc__body_retained_fraction": float(meta["body_retained_fraction"]),
                       "qc__whole_retained_fraction": float(meta["whole_retained_fraction"]),
                       "qc__body_largest_component_fraction": float(meta["body_components"]["largest_component_fraction"]),
                       "qc__minimum_scan_margin_mm": float(np.min(meta["scan_boundary_margin_mm_zyx"]))})
    target = Path(destination) / "patches" / f"{row['patient_id']}_T{int(row['level'])}.json"
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=False); (args.out / "patches").mkdir()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    project = Path(__file__).resolve().parents[1]
    parameter_file = project / config["extraction"]["radiomics_yaml"]
    links = json.loads((args.bundle / "mask_links.json").read_text(encoding="utf-8"))
    assert len(links) == 2103 and all(r["mask_link_status"] == "verified_image_and_masks" for r in links)
    expected_patients = set(pd.read_csv(Path(config["study"]["previous_group"]) / "development_manifest.csv", dtype={"patient_id": str}).patient_id)
    assert len(expected_patients) == 330 and {r["patient_id"] for r in links} == expected_patients
    jobs = [(r, args.bundle / "masks", parameter_file, args.out) for r in links]
    start = time.monotonic(); records = []
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=config["extraction"]["processes"]) as pool:
            for result in pool.map(extract, jobs, chunksize=1):
                records.append(result)
                if len(records) % 50 == 0:
                    status = {"status": "extracting", "completed": len(records), "total": 2103,
                              "elapsed_seconds": time.monotonic() - start, "holdout_images_read": False}
                    (args.out / "status.json").write_text(json.dumps(status), encoding="utf-8")
                    print(json.dumps(status), flush=True)
        table = pd.DataFrame(records).sort_values(["patient_id", "level"])
        assert len(table) == 2103 and not table.duplicated(["patient_id", "level"]).any()
        table.to_csv(args.out / "patch_features.csv", index=False)
        qc = table[[c for c in table if c.startswith("qc__")]].describe(percentiles=[.05, .5, .95])
        qc.to_csv(args.out / "quality_description.csv")
        import radiomics
        status = {"status": "completed", "completed": len(records), "patients": len(expected_patients),
                  "feature_table_sha256": sha(args.out / "patch_features.csv"),
                  "parameter_sha256": sha(parameter_file), "radiomics_version": radiomics.__version__,
                  "feature_columns": [c for c in table if "__" in c and not c.startswith("qc__")],
                  "nonfinite_features": {c: int(table[c].isna().sum()) for c in table if table[c].isna().any()},
                  "elapsed_seconds": time.monotonic() - start, "holdout_images_read": False}
        (args.out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in status.items() if k != "feature_columns"}), flush=True)
    except BaseException as exc:
        (args.out / "failure.json").write_text(json.dumps({"error": repr(exc), "completed": len(records)}), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
