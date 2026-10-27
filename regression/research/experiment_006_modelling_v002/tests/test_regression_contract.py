"""Small synthetic checks for CV isolation and missing-patch interventions."""
from pathlib import Path
import sys
import unittest
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from regression import drop_levels, wide_features, select_columns


class ObservedImputer(SimpleImputer):
    observations = []

    def fit(self, x, y=None):
        type(self).observations.append(float(np.nanmedian(np.asarray(x)[:, 0])))
        return super().fit(x, y)


class Contracts(unittest.TestCase):
    def test_preprocessor_is_fitted_for_each_training_cv_fold(self):
        x = np.array([[1., np.nan], [2., 0.], [4., 1.], [8., 2.], [16., 3.], [32., 4.]])
        y = np.arange(6, dtype=float)
        splits = list(KFold(3).split(x))
        ObservedImputer.observations = []
        pipeline = Pipeline([("imputer", ObservedImputer()), ("scale", StandardScaler()), ("model", Ridge())])
        search = GridSearchCV(pipeline, {"model__alpha": [1.]}, cv=splits, n_jobs=1)
        search.fit(x, y)
        expected = [float(np.nanmedian(x[a, 0])) for a, _ in splits] + [float(np.nanmedian(x[:, 0]))]
        self.assertEqual(Counter(ObservedImputer.observations), Counter(expected))
        before = search.best_estimator_["imputer"].statistics_.copy()
        search.predict(np.array([[1e9, np.nan]]))
        np.testing.assert_array_equal(before, search.best_estimator_["imputer"].statistics_)

    def test_dropped_level_cannot_retain_numeric_features(self):
        table = pd.DataFrame({"T6::body__original_firstorder_Mean": [100.],
                              "T7::whole__original_shape_VoxelVolume": [200.],
                              "T7::internal_hu__Mean": [300.], "present_T6": [1.], "present_T7": [1.],
                              **{f"present_T{i}": [0.] for i in range(8, 13)}})
        dropped = drop_levels(table, {6})
        self.assertTrue(dropped.filter(like="T7::").isna().all().all())
        self.assertEqual(float(dropped.present_T7.iloc[0]), 0.)
        self.assertEqual(float(dropped.iloc[0, 0]), 100.)
        self.assertEqual(float(table.present_T7.iloc[0]), 1.)

    def test_pivot_preserves_patient_missingness_and_excludes_qc(self):
        long = pd.DataFrame({"patient_id": ["a", "a", "b"], "level": [6, 7, 6],
                             "body__original_firstorder_Mean": [1., 2., 3.],
                             "internal_hu__Mean": [4., 5., 6.], "qc__body_patch_fraction": [.1, .2, .3]})
        wide = wide_features(long)
        self.assertTrue(np.isnan(wide.loc["b", "T7::body__original_firstorder_Mean"]))
        self.assertEqual(wide.loc["b", "present_T7"], 0.)
        self.assertFalse(any("qc__" in c for c in select_columns(wide, "combined_ridge")))


if __name__ == "__main__":
    unittest.main()
