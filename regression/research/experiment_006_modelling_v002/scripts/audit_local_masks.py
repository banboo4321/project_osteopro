"""Read only explicit CT export metadata; never scan original CT or holdout images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--statistics", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--validate-arrays", action="store_true")
    p.add_argument("--pack-masks", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.pack_masks:
        assert args.validate_arrays
        (args.out / "masks").mkdir()
    with args.statistics.open(encoding="utf-8-sig", newline="") as f:
        statistics = list(csv.DictReader(f))
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        patients = list(csv.DictReader(f))
    allowed = {r["patient_id"] for r in patients}
    assert len(allowed) == len(patients) == 330
    assert len(statistics) == 2103 and {r["patient_id"] for r in statistics} == allowed

    candidates = defaultdict(list)
    metadata_inputs = {}
    # Bounded search: batch roots -> their explicit export metadata directory.
    # No descent into cache, source CT, image results or individual case trees.
    for batch in sorted(args.pipeline.glob("全量处理中间结果*")):
        state_path = batch / "批处理状态.json"
        if not state_path.is_file():
            continue
        state = read_json(state_path)
        run = Path(state["run_directory"])
        for meta_path in sorted((batch / "本地质控与空间信息").glob("*_npy.json")):
            data = read_json(meta_path)
            metadata_inputs[str(meta_path)] = sha(meta_path)
            for row in data.get("vertebrae", []):
                if row.get("sha256") and row.get("roi_file"):
                    candidates[row["sha256"]].append({
                        "metadata_file": str(meta_path),
                        "npz": str(run / "cases" / data["case_id"] / "roi" / row["roi_file"]),
                        "metadata": row.get("metadata", {}),
                        "export_state": row.get("export_state"),
                        "source_status": row.get("status"),
                    })

    special = args.pipeline / "NPY交付_三例" / "本地空间信息与质控.json"
    pointer = args.pipeline / "测试输出" / "CURRENT_RUN.json"
    if special.exists() and pointer.exists():
        metadata_inputs[str(special)] = sha(special)
        data, ptr = read_json(special), read_json(pointer)
        run = pointer.parent / ptr["current_run"]
        for row in data.get("vertebrae", []):
            if row.get("sha256") and row.get("roi_file"):
                candidates[row["sha256"]].append({
                    "metadata_file": str(special),
                    "npz": str(run / "cases" / row["case_id"] / "roi" / row["roi_file"]),
                    "metadata": row.get("metadata", {}),
                    "export_state": row.get("export_state"),
                    "source_status": row.get("status"),
                })

    records, counts = [], Counter()
    for i, row in enumerate(statistics):
        hits = candidates.get(row["sha256"], [])
        hit_paths = sorted({r["npz"] for r in hits if Path(r["npz"]).is_file()})
        record = dict(row, candidate_npz_paths=hit_paths)
        if not hit_paths:
            record["mask_link_status"] = "missing_exact_hash_link"
        elif not args.validate_arrays:
            record["mask_link_status"] = "exact_export_hash_link_arrays_not_checked"
        else:
            identities = []
            first_payload = None
            for source in hit_paths:
                source_bytes = Path(source).read_bytes()
                with np.load(io.BytesIO(source_bytes), allow_pickle=False) as bundle:
                    hu = np.ascontiguousarray(bundle["hu"])
                    buf = io.BytesIO(); np.save(buf, hu, allow_pickle=False)
                    if hashlib.sha256(buf.getvalue()).hexdigest() != row["sha256"]:
                        raise ValueError(f"HU roundtrip hash mismatch: {source}")
                    body = bundle["body_mask"]
                    internal = bundle["internal_proxy_mask"]
                    whole = bundle["whole_mask"]
                    meta = json.loads(str(bundle["metadata_json"]))
                    assert hu.shape == body.shape == internal.shape == whole.shape == (96, 128, 128)
                    assert hu.dtype == np.float32 and np.isfinite(hu).all()
                    assert meta["vertebra"] == f"T{int(row['level'])}"
                    assert np.allclose(meta["grid"]["spacing_xyz_mm"], [1, 1, 1])
                    assert meta["status"] == "valid" and body.any() and internal.any()
                    assert not np.any((internal > 0) & (body == 0))
                    identities.append(hashlib.sha256(body.tobytes() + internal.tobytes() + whole.tobytes()).hexdigest())
                    if first_payload is None:
                        first_payload = (body.copy(), internal.copy(), whole.copy(), meta,
                                         hashlib.sha256(source_bytes).hexdigest())
            if len(set(identities)) != 1:
                record["mask_link_status"] = "ambiguous_different_masks_same_image"
            else:
                record.update(mask_link_status="verified_image_and_masks", npz=hit_paths[0],
                              mask_payload_sha256=identities[0], source_npz_sha256=first_payload[4])
                if args.pack_masks:
                    filename = f"{row['patient_id']}_T{int(row['level'])}_masks.npz"
                    body, internal, whole, meta, _ = first_payload
                    dest = args.out / "masks" / filename
                    np.savez_compressed(dest, body_mask=body, internal_proxy_mask=internal,
                                        whole_mask=whole, metadata_json=np.array(json.dumps(meta)),
                                        image_npy_sha256=np.array(row["sha256"]))
                    record.update(mask_file=filename, mask_file_sha256=sha(dest))
        counts[record["mask_link_status"]] += 1
        records.append(record)
        if (i + 1) % 100 == 0:
            print(json.dumps({"checked": i + 1, "counts": counts}), flush=True)
    (args.out / "mask_links.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"development_patients": 330, "development_patches": 2103,
               "status_counts": dict(counts), "metadata_files_read": len(metadata_inputs),
               "original_CT_read": False, "holdout_images_read": False,
               "statistics_sha256": sha(args.statistics), "manifest_sha256": sha(args.manifest),
               "metadata_input_hashes": metadata_inputs}
    (args.out / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "metadata_input_hashes"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
