"""Leakage boundary and objective-weight tests; no image/GPU use."""
import unittest
import numpy as np
import pandas as pd
from bmd5b.density import fit_density


class DensityTests(unittest.TestCase):
    def setUp(self):
        self.settings = {'minimum_bandwidth': .03, 'inverse_power': .5,
                         'minimum_weight': .5, 'maximum_weight': 2.}
        labels = np.r_[np.linspace(.9, 1.1, 190), np.linspace(.45, .7, 10), np.linspace(1.5, 2., 11)]
        self.training = pd.DataFrame({'patient_id': [f'{i:010d}' for i in range(211)], 'target': labels})

    def test_bounds_mean_and_patient_ids(self):
        state = fit_density(self.training, self.settings)
        weights = np.array(list(state['patient_weights'].values()))
        self.assertEqual(set(state['patient_weights']), set(self.training.patient_id))
        self.assertLess(abs(weights.mean()-1), 1e-12)
        self.assertTrue((weights >= .5).all() and (weights <= 2.).all())

    def test_inverse_density_order(self):
        state = fit_density(self.training, self.settings)
        ids = sorted(state['patient_weights'], key=state['training_densities'].get)
        ordered = np.array([state['patient_weights'][pid] for pid in ids])
        self.assertTrue((np.diff(ordered) <= 1e-12).all())

    def test_weight_fitting_preserves_numpy_rng(self):
        np.random.seed(2081)
        before = np.random.get_state()
        state = fit_density(self.training, self.settings)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(before[2:], after[2:])
        self.assertFalse(state['inner_validation_or_outer_labels_used'])

    def test_duplicate_patients_rejected(self):
        duplicate = pd.concat([self.training, self.training.iloc[:1]])
        with self.assertRaises(AssertionError):
            fit_density(duplicate, self.settings)


if __name__ == '__main__':
    unittest.main()
