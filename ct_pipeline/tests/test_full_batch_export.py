"""Full batch uses the same image contract and separates failed/partial ROIs."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

spec = importlib.util.spec_from_file_location('full_batch', Path(__file__).resolve().parents[1] / 'scripts' / 'full_batch.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class FullExportTests(unittest.TestCase):
    def test_preflight_accepts_discover_return_without_ignored_count(self):
        # discover writes the ignored count to disk but omits it in its return value.
        # This previously stopped the full batch after a successful long inventory.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'configs').mkdir()
            template = json.loads((batch.ROOT/'configs'/'full.template.json').read_text(encoding='utf-8-sig'))
            (root/'configs'/'full.template.json').write_text(json.dumps(template),encoding='utf-8')
            inventory = {'cases':['case_synthetic'],'selection':{'case_synthetic':'series_synthetic'},
                         'series':[{'series_id':'series_synthetic'}],'issues':[]}
            sources = {'series_synthetic':{'files':['0000123/example.dcm'],
                                          'file_stats':[['0000123/example.dcm',123,456]]}}
            with mock.patch.object(batch,'ROOT',root), mock.patch.object(batch,'discover',return_value=(inventory,sources)):
                batch.preflight(root/'configs'/'full.authorized.json')
            pointer = json.loads((root/'reports'/'full_preflight_current.json').read_text(encoding='utf-8'))
            ready = json.loads((Path(pointer['directory'])/'preflight_ready.json').read_text(encoding='utf-8'))
            self.assertEqual(ready['selected'],1)
            self.assertEqual(ready['ignored_non_DICOM_files'],'unknown')

    def test_quality_separation_missing_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = 'case_synthetic'
            roi = root/'run'/'cases'/case/'roi'
            roi.mkdir(parents=True)
            settings = {'version':'test','shape_dhw':[2,2,2], 'spacing_xyz_mm':[1,1,1],
                        'upload_folder':'upload','review_folder':'review',
                        'filename_template':'{id}_{vertebra}_patch.npy','upload_limit_decimal_gb':180}
            for name in ['upload','review','本地质控与空间信息']:
                (root/name).mkdir()
            rows = []
            hu = np.arange(8, dtype=np.float32).reshape(2,2,2)-3024
            for v, status in [('T1','valid'),('L1','partial_truncation')]:
                row = {'case_id':case,'vertebra':v,'status':status,'validity':status=='valid',
                       'issues':[] if status=='valid' else ['scan_boundary_intersection'], 'roi_file':v+'.npz'}
                rows.append(row)
                metadata = dict(row, run_fingerprint='test',axis_order='DHW',
                                grid={'size_xyz':[2,2,2],'spacing_xyz_mm':[1,1,1],
                                      'direction_lps':np.diag([-1.,-1.,1.]).tolist()})
                np.savez_compressed(roi/(v+'.npz'),hu=hu,metadata_json=np.array(json.dumps(metadata)))
            rows.append({'case_id':case,'vertebra':'L2','status':'missing_unknown','roi_file':''})
            (roi/'vertebrae.json').write_text(json.dumps(rows),encoding='utf-8')
            cfg = SimpleNamespace(run=root/'run',data={'npy_export':settings},fingerprint='test')
            source = {'files':['0000123/example.dcm'],'input_fingerprint':'synthetic'}
            first = batch.export_case(cfg,case,source,root)
            self.assertEqual(first['counts'],{'upload':1,'local_review_only':1,'skipped_no_reliable_roi':1})
            self.assertEqual(len(list((root/'upload').iterdir())),1)
            np.testing.assert_array_equal(np.load(root/'upload'/'0000123_T1_patch.npy'),hu)
            second = batch.export_case(cfg,case,source,root)
            self.assertEqual(first['counts'],second['counts'])
            np.save(root/'upload'/'0000123_T1_patch.npy',np.zeros_like(hu))
            with self.assertRaisesRegex(ValueError,'DIFFERS'):
                batch.export_case(cfg,case,source,root)


if __name__ == '__main__':
    unittest.main()
