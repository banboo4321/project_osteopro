"""Synthetic-data tests for cohort exclusion and patient-level evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from bmd_regression.data import (
    VertebraDataset,
    build_manifest,
    canonical_patient_id,
    create_splits,
    validate_splits,
)

TARGET = "L1-L4 BMD\n(g/cm²)"
T_SCORE = "L1-L4 T"
DATE = "实际测量日期"


class PatientIdTests(unittest.TestCase):
    def test_excel_suffix_padding_and_long_id_preservation(self):
        self.assertEqual(canonical_patient_id(" 123.0 "), "0000000123")
        self.assertEqual(canonical_patient_id(123.0), "0000000123")
        self.assertEqual(canonical_patient_id("00000123"), "0000000123")
        self.assertEqual(canonical_patient_id("123456789012"), "123456789012")

    def test_invalid_ids_are_never_silently_truncated(self):
        for value in [None, np.nan, -3, "12.5", "12x", True, np.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_patient_id(value)


class SyntheticDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.image_a = self.root / "images_a"
        self.image_b = self.root / "images_b"
        self.image_a.mkdir()
        self.image_b.mkdir()
        self.label_file = self.root / "labels.xlsx"
        self.shape = (2, 3, 4)
        self.config = {
            "data": {
                "root": str(self.root),
                "image_sources": [{"name": "a", "directory": str(self.image_a)}],
                "label_sources": [{"name": "labels", "file": str(self.label_file)}],
                "sheet_name": "腰椎骨密度",
                "id_column": "ID",
                "target_column": TARGET,
                "conflict_columns": [TARGET, T_SCORE, DATE],
                "vertebrae": ["T6", "T7", "T8"],
                "minimum_vertebrae": 3,
                "patch_shape": list(self.shape),
                "normalization": {"mode": "per_patch_zscore", "epsilon": 1e-6},
                "position_encoding": "fraction",
                "training_flip_probability": 0.5,
            },
            "validation": {"protocol": "holdout", "fraction": 0.2, "seed": 42},
            "training": {"seed": 42},
        }

    def labels(self, rows, path=None):
        records = [
            {"ID": row.get("ID", "123"), TARGET: row.get(TARGET, 0.85), T_SCORE: row.get(T_SCORE, -1.2), DATE: row.get(DATE, "2026-01-02"), **row}
            for row in rows
        ]
        pd.DataFrame(records).to_excel(
            path or self.label_file, sheet_name="腰椎骨密度", index=False
        )

    def images(self, pid="123", levels=None, directory=None, suffix="_patch", shape=None):
        paths = {}
        for level in levels or self.config["data"]["vertebrae"]:
            path = (directory or self.image_a) / f"{canonical_patient_id(pid)}_{level}{suffix}.npy"
            array_shape = shape or self.shape
            np.save(path, np.arange(np.prod(array_shape), dtype=np.float32).reshape(array_shape))
            paths[level] = path
        return paths

    def reasons(self, audit, pid="123"):
        patient = next(item for item in audit["excluded_patients"] if item["patient_id"] == canonical_patient_id(pid))
        return patient["reasons"]

    def test_identical_reports_keep_all_source_rows_and_legacy_file_names(self):
        self.images(suffix="")
        self.labels([{"ID": "123.0"}])
        second = self.root / "second.xlsx"
        self.labels([{"ID": 123, TARGET: "0.8500", T_SCORE: "-1.200", DATE: pd.Timestamp("2026-01-02")}], path=second)
        self.config["data"]["label_sources"].append({"name": "second", "file": str(second)})
        manifest, audit = build_manifest(self.config)
        self.assertEqual(manifest["patient_id"].tolist(), ["0000000123"])
        self.assertEqual(manifest.loc[0, "target"], 0.85)
        self.assertEqual(len(json.loads(manifest.loc[0, "label_sources"])), 2)
        self.assertEqual(audit["duplicate_label_patients"], [{"patient_id": "0000000123", "n_rows": 2}])
        self.assertTrue(manifest.loc[0, "path_T6"].endswith("_T6.npy"))
        json.dumps(audit)

    def test_multiple_image_sources_are_excluded_even_outside_selected_levels(self):
        self.images()
        self.images(levels=["T1"], directory=self.image_b)
        self.labels([{}])
        self.config["data"]["image_sources"].append({"name": "b", "directory": str(self.image_b)})
        manifest, audit = build_manifest(self.config)
        self.assertTrue(manifest.empty)
        self.assertIn("multiple_image_sources", self.reasons(audit))

    def test_duplicate_files_for_unselected_vertebra_exclude_entire_patient(self):
        self.images()
        self.images(levels=["T1"], suffix="")
        self.images(levels=["T1"], suffix="_patch")
        self.labels([{}])
        manifest, audit = build_manifest(self.config)
        self.assertTrue(manifest.empty)
        self.assertIn("duplicate_vertebra_files", self.reasons(audit))

    def test_target_t_score_and_date_conflicts_each_exclude_patient(self):
        self.images()
        for column, different in [(TARGET, 0.86), (T_SCORE, -1.3), (DATE, "2026-01-03")]:
            with self.subTest(column=column):
                self.labels([{}, {column: different}])
                manifest, audit = build_manifest(self.config)
                self.assertTrue(manifest.empty)
                self.assertIn("conflicting_labels", self.reasons(audit))
                self.assertIn(column, audit["excluded_patients"][0]["conflicting_columns"])

    def test_missing_target_is_compared_before_conflict_exclusion(self):
        self.images()
        self.labels([{TARGET: np.nan}, {TARGET: 0.85}])
        manifest, audit = build_manifest(self.config)
        self.assertTrue(manifest.empty)
        self.assertIn("conflicting_labels", self.reasons(audit))
        self.assertNotIn("missing_or_invalid_target", self.reasons(audit))

    def test_non_target_inference_flag_does_not_expand_exclusion(self):
        self.images()
        self.labels([{T_SCORE: "-1.2（推断值）", "备注": "推断值待核对"}])
        manifest, audit = build_manifest(self.config)
        self.assertEqual(len(manifest), 1)
        self.assertEqual(len(audit["flagged_labels"]), 1)
        self.assertIn(T_SCORE, audit["flagged_labels"][0]["cells"])

    def test_numbers_embedded_in_target_text_are_never_extracted(self):
        self.images()
        self.labels([{TARGET: "0.85（推断值）"}])
        manifest, audit = build_manifest(self.config)
        self.assertTrue(manifest.empty)
        self.assertIn("missing_or_invalid_target", self.reasons(audit))
        self.assertEqual(len(audit["flagged_labels"]), 1)

    def test_missing_label_missing_images_and_insufficient_patches_are_audited(self):
        self.images("123")
        self.images("456", levels=["T6"])
        self.labels([{"ID": "456"}, {"ID": "789"}])
        manifest, audit = build_manifest(self.config)
        self.assertTrue(manifest.empty)
        self.assertIn("no_label", self.reasons(audit, "123"))
        self.assertIn("insufficient_vertebrae", self.reasons(audit, "456"))
        self.assertIn("no_images", self.reasons(audit, "789"))
        self.assertEqual(audit["summary"]["excluded_patient_count"], 3)

    def test_validation_is_deterministic_and_does_not_consume_randomness(self):
        self.images()
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        dataset = VertebraDataset(manifest, self.config, training=False)
        with patch("numpy.random.random", side_effect=AssertionError("Validation must not draw randomness")):
            first, second = dataset[0], dataset[0]
        self.assertTrue(torch.equal(first["image"], second["image"]))
        self.assertEqual(first["image"].shape, (2, 6, 3, 4))
        self.assertEqual(first["valid_mask"].dtype, torch.bool)
        self.assertTrue(first["valid_mask"].all())
        self.assertEqual(first["target"].shape, (1,))
        self.assertAlmostEqual(first["image"][0].mean().item(), 0.0, places=6)

    def test_missing_patch_uses_configured_96_depth_and_retains_position(self):
        self.config["data"]["patch_shape"] = [96, 128, 128]
        self.config["data"]["minimum_vertebrae"] = 1
        self.images(levels=["T6"], shape=(96, 128, 128))
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        item = VertebraDataset(manifest, self.config, training=False)[0]
        self.assertEqual(item["image"].shape, (2, 288, 128, 128))
        self.assertEqual(item["valid_mask"].tolist(), [True, False, False])
        self.assertEqual(torch.count_nonzero(item["image"][0, 96:]).item(), 0)
        self.assertTrue(torch.allclose(item["image"][1, 96:192], torch.full((96, 128, 128), 2 / 3)))

    def test_training_flip_is_only_applied_to_training_samples(self):
        self.images()
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        self.config["data"]["training_flip_probability"] = 1.0
        train = VertebraDataset(manifest, self.config, training=True)[0]
        validation = VertebraDataset(manifest, self.config, training=False)[0]
        self.assertTrue(torch.equal(train["image"], torch.flip(validation["image"], dims=[-1])))

    def test_reused_manifest_cannot_admit_patients_missing_current_vertebral_range(self):
        paths = self.images()
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        for source_level, other_level in zip(["T6", "T7", "T8"], ["T10", "T11", "T12"]):
            manifest[f"path_{other_level}"] = str(paths[source_level])
            manifest[f"path_{source_level}"] = ""
        with self.assertRaisesRegex(ValueError, "has 0 configured vertebrae"):
            VertebraDataset(manifest, self.config, training=True)

    def test_stricter_threshold_rejects_old_manifest_without_dropping_patients(self):
        self.config["data"]["minimum_vertebrae"] = 2
        self.images(levels=["T6", "T7"])
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        self.assertEqual(len(VertebraDataset(manifest, self.config, training=False)), 1)
        self.config["data"]["minimum_vertebrae"] = 3
        with self.assertRaisesRegex(ValueError, "has 2 configured vertebrae"):
            VertebraDataset(manifest, self.config, training=False)
        self.assertEqual(len(manifest), 1)

    def test_dataset_init_rejects_missing_path_columns_duplicate_ids_and_bad_targets(self):
        self.images()
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            VertebraDataset(manifest.drop(columns=["path_T7"]), self.config, training=False)
        with self.assertRaisesRegex(ValueError, "one nonmissing row"):
            VertebraDataset(pd.concat([manifest, manifest]), self.config, training=False)
        for target in [np.nan, np.inf, "0.85（推断值）", True, 1e100]:
            with self.subTest(target=target):
                invalid = manifest.copy()
                invalid["target"] = target
                with self.assertRaisesRegex(ValueError, "target"):
                    VertebraDataset(invalid, self.config, training=False)

    def test_shape_dtype_and_nonfinite_values_fail_without_reshape(self):
        paths = self.images()
        self.labels([{}])
        manifest, _ = build_manifest(self.config)
        dataset = VertebraDataset(manifest, self.config, training=False)
        cases = [
            (np.ones((4, 3, 2), dtype=np.float32), ValueError),
            (np.full(self.shape, "not_numeric"), TypeError),
            (np.full(self.shape, np.nan, dtype=np.float32), ValueError),
            (np.ones(self.shape, dtype=np.complex64), TypeError),
        ]
        for array, error_type in cases:
            with self.subTest(dtype=str(array.dtype), shape=array.shape):
                np.save(paths["T6"], array)
                with self.assertRaises(error_type):
                    dataset[0]


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.manifest = pd.DataFrame({"patient_id": [canonical_patient_id(i) for i in range(11)]})
        self.config = {"validation": {"protocol": "holdout", "fraction": 0.2, "seed": 42}}

    def test_holdout_is_deterministic_complete_and_independent_of_row_order(self):
        first = create_splits(self.manifest, self.config)
        second = create_splits(self.manifest.iloc[::-1], self.config)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["fold"].unique().tolist(), [0])
        self.assertEqual(first["split"].value_counts().to_dict(), {"train": 8, "val": 3})
        validate_splits(self.manifest, first)

    def test_kfold_has_no_within_fold_leakage_and_each_patient_validates_once(self):
        self.config["validation"] = {"protocol": "kfold", "n_folds": 5, "seed": 42}
        splits = create_splits(self.manifest, self.config)
        self.assertEqual(len(splits), 55)
        counts = splits.loc[splits["split"] == "val", "patient_id"].value_counts()
        self.assertEqual(len(counts), 11)
        self.assertTrue(counts.eq(1).all())
        for _, group in splits.groupby("fold"):
            self.assertFalse(group["patient_id"].duplicated().any())
            self.assertEqual(set(group["patient_id"]), set(self.manifest["patient_id"]))

    def test_validator_rejects_duplicates_missing_unknown_and_empty_partitions(self):
        valid = create_splits(self.manifest, self.config)
        unknown = valid.copy()
        unknown.loc[0, "patient_id"] = "9999999999"
        empty_val = valid.copy()
        empty_val["split"] = "train"
        for invalid in [pd.concat([valid, valid.iloc[[0]]]), valid.iloc[1:], unknown, empty_val]:
            with self.subTest(rows=len(invalid)), self.assertRaises(ValueError):
                validate_splits(self.manifest, invalid)

    def test_validator_rejects_kfold_patient_validating_twice(self):
        self.config["validation"] = {"protocol": "kfold", "n_folds": 3, "seed": 42}
        splits = create_splits(self.manifest, self.config)
        victim = splits.loc[(splits["fold"] == 0) & (splits["split"] == "val"), "patient_id"].iloc[0]
        splits.loc[(splits["fold"] == 1) & (splits["patient_id"] == victim), "split"] = "val"
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_splits(self.manifest, splits)

    def test_manifest_must_be_eligible_unique_and_large_enough(self):
        with self.assertRaises(ValueError):
            create_splits(pd.concat([self.manifest, self.manifest.iloc[[0]]]), self.config)
        with self.assertRaises(ValueError):
            create_splits(self.manifest.iloc[:1], self.config)
        self.config["validation"] = {"protocol": "kfold", "n_folds": 12}
        with self.assertRaises(ValueError):
            create_splits(self.manifest, self.config)


if __name__ == "__main__":
    unittest.main()
