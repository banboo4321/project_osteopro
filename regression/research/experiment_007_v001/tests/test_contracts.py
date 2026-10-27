"""Tests for mechanisms that could silently invalidate a patient-level comparison."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from common import views, patient_weights, RadiomicTable


class ContractTests(unittest.TestCase):
    def test_subsets_and_patient_weights(self):
        rows = []
        for pid, levels in [('three', [6, 9, 12]), ('five', [6, 7, 9, 10, 12]), ('seven', list(range(6, 13)))]:
            a = views(pid, levels, 20261019)
            self.assertEqual(a, views(pid, levels, 20261019))
            self.assertEqual(len({r['mask_bits'] for r in a}), len(a))
            for r in a:
                kept = {i+6 for i, b in enumerate(r['mask_bits']) if b == '1'}
                self.assertTrue(kept.issubset(levels)); self.assertGreaterEqual(len(kept), 3)
            rows += a
        idx = pd.DataFrame(rows); w = patient_weights(idx)
        sums = pd.DataFrame({'pid': idx.patient_id, 'w': w}).groupby('pid').w.sum()
        np.testing.assert_allclose(sums, 1, atol=1e-15, rtol=0)
        self.assertEqual(len(idx[idx.patient_id.eq('three')]), 1)
        self.assertEqual(w[0], 1.)

    def test_summary_uses_actual_level_and_ignores_removed_values(self):
        table = RadiomicTable.__new__(RadiomicTable); table.columns = ['a', 'b']
        levels = np.array([6, 7, 9, 12])
        table.values = {'p': pd.DataFrame(np.c_[2*levels+3, -levels+4], index=levels, columns=table.columns)}
        index = pd.DataFrame([dict(patient_id='p', mask_bits='1001001')])  # T6,T9,T12
        values, _ = table.transform(index, 'set')
        np.testing.assert_allclose(values[0, :2], [21, -5])
        np.testing.assert_allclose(values[0, 4:6], [2, -1])
        table.values['p'].loc[7] = [1e9, -1e9]
        replay, _ = table.transform(index, 'set')
        np.testing.assert_array_equal(values, replay)
        wide, columns = table.transform(index, 'wide')
        self.assertTrue(np.isnan(wide[0, columns.index('T7::a')]))


if __name__ == '__main__':
    unittest.main()
