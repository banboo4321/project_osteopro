"""Upload contract tests: no HU changes and no silent mixed-space images."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('upload_export', Path(__file__).resolve().parents[1] / 'scripts' / 'export_upload_npy.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class UploadContractTests(unittest.TestCase):
    def setUp(self):
        self.hu = np.array([-3024, -1000, -200, 0, 1200, 2000, 3071, 0.125], dtype=np.float32).reshape(2, 2, 2)
        self.settings = {'shape_dhw': [2, 2, 2], 'spacing_xyz_mm': [1, 1, 1]}
        self.row = {'case_id': 'case_test', 'vertebra': 'T1', 'status': 'valid', 'validity': True, 'issues': []}
        self.metadata = dict(self.row, run_fingerprint='test', axis_order='DHW', grid={'size_xyz': [2, 2, 2], 'spacing_xyz_mm': [1, 1, 1], 'direction_lps': np.diag([-1., -1., 1.]).tolist()})

    def test_exact_hu_and_leading_zero_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / '0000139061_T1_patch.npy'
            exporter.save_verified(file, self.hu)
            actual = np.load(file, allow_pickle=False)
            np.testing.assert_array_equal(actual, self.hu)
            self.assertEqual(actual.dtype, np.dtype('float32'))
            with self.assertRaises(FileExistsError):
                exporter.save_verified(file, self.hu)

    def test_grid_hu_contract(self):
        exporter.validate_hu(self.hu, self.metadata, self.row, self.settings, 'test')
        self.metadata['grid']['direction_lps'] = np.eye(3).tolist()
        with self.assertRaisesRegex(ValueError, 'NOT_RAS'):
            exporter.validate_hu(self.hu, self.metadata, self.row, self.settings, 'test')

    def test_qc_and_source_version_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'VERSION'):
            exporter.validate_hu(self.hu, self.metadata, self.row, self.settings, 'changed')
        self.row['issues'] = ['scan_boundary_intersection']
        with self.assertRaisesRegex(ValueError, 'QC_ISSUES'):
            exporter.validate_hu(self.hu, self.metadata, self.row, self.settings, 'test')

    def test_cannot_escape_output_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'OUTSIDE'):
                exporter.checked_child(Path(folder), '../other.npy')


if __name__ == '__main__':
    unittest.main()
