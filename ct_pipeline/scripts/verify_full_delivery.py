"""Independent final audit of the NPY-only delivery; never modifies originals."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from full_delivery_context import batches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ctpipeline.common import atomic_json, stamp


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def verify():
    contexts = batches()
    state = contexts[-1]['state']
    config = contexts[-1]['config']
    delivery = Path(config['npy_export']['delivery_dir']).resolve()
    final_targets=[f'T{i}' for i in range(6,13)] if len(contexts)>1 else None
    preview = read_json(ROOT/'reports/全量图像检查记录.json')
    fingerprints = {c['state']['run_fingerprint'] for c in contexts}
    assert preview['run_fingerprint'] in fingerprints
    visually_checked = {c['case_id'] for c in preview['cases']}
    decisions = read_json(ROOT/'reports/delivery_review_decisions.json')
    assert decisions['run_fingerprint'] in fingerprints
    expected = set()
    cases = []
    status_counts = Counter()
    reasons = []
    completed = [(c,r) for c in contexts for r in c.get('resolved_results',c['state']['results'])]
    assert len({r['case_id'] for c,r in completed})==len(completed)
    for context, result in completed:
        intermediate = context['root']
        case = result['case_id']
        if result['state'] != 'verified_and_exported':
            reasons.append(result)
            continue
        manifest = read_json(intermediate/'本地质控与空间信息'/(case+'_npy.json'))
        if case in decisions['excluded_cases']:
            assert manifest.get('delivery_review_version') == decisions['version']
            assert not any(r['export_state']=='upload' for r in manifest['vertebrae'])
        check = read_json(intermediate/'本地质控与空间信息'/(case+'_verification.json'))
        assert check['pass'] and check['input_file_stats_unchanged']
        assert manifest['run_fingerprint'] == context['state']['run_fingerprint']
        assert manifest['hu_roundtrip_exact']
        uploaded = []
        for row in manifest['vertebrae']:
            if final_targets is None or row['vertebra'] in final_targets:
                status_counts[row['status']] += 1
            if row['export_state'] != 'upload':
                continue
            if final_targets is not None:
                assert row['vertebra'] in final_targets, 'NON_TARGET_VERTEBRA_IN_DELIVERY'
            assert row['status'] == 'valid' and row['validity'] and not row['issues']
            path = Path(row['export_file']).resolve()
            assert path.parent == delivery and path not in expected
            assert re.fullmatch(r'[0-9]+_(T(?:[1-9]|1[0-2])|L[1-5])_patch\.npy',path.name)
            assert path.name == f"{row['original_folder_id']}_{row['vertebra']}_patch.npy"
            assert path.is_file() and path.stat().st_size == row['bytes']
            assert sha256(path) == row['sha256']
            array = np.load(path,mmap_mode='r',allow_pickle=False)
            assert array.shape == (96,128,128) and array.dtype == np.float32
            assert np.isfinite(array).all()
            assert row['metadata']['axis_order'] == 'DHW'
            assert row['metadata']['grid']['spacing_xyz_mm'] == [1.,1.,1.]
            uploaded.append({'file':path.name,'vertebra':row['vertebra'],'HU_min':float(array.min()),'HU_max':float(array.max())})
            del array
            expected.add(path)
        cases.append({'case_id':case,'original_folder_id':manifest['vertebrae'][0]['original_folder_id'],
                      'uploaded_count':len(uploaded),'uploaded':uploaded,'counts':manifest['counts'],
                      'intermediate_root':str(intermediate),'run_directory':context['state']['run_directory'],
                      'run_fingerprint':manifest['run_fingerprint'],
                      'requested_vertebrae':context['config'].get('target_vertebrae',[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)])})
        print(case,'DELIVERY_VERIFIED',len(uploaded),flush=True)
    actual = set(delivery.iterdir())
    assert actual == expected, 'DELIVERY_HAS_UNEXPECTED_OR_MISSING_CONTENT'
    total = sum(path.stat().st_size for path in actual)
    assert total <= 180 * 10**9
    report = {'completed_utc':stamp(),'run_fingerprint':state['run_fingerprint'],
              'delivery_directory':str(delivery),'batch_cases':state['total_cases'],
              'successful_cases':len(cases),'failed_cases':reasons,
              'cases_with_uploaded_npy':sum(c['uploaded_count']>0 for c in cases),
              'cases_without_valid_roi':[c['case_id'] for c in cases if not c['uploaded_count']],
              'unselected_cases':state['total_cases']-len(completed),
              'only_npy_files':True,'npy_count':len(actual),'bytes':total,
              'GB':total/1e9,'GiB':total/2**30,'shape_dhw':[96,128,128],
              'dtype':'float32','spacing_xyz_mm':[1,1,1],
              'HU_exact_source_roundtrip_confirmed_by_each_case':True,
              'all_delivery_hashes_verified':True,'status_counts':dict(status_counts),
              'medical_numbering_verified':False,'cases':cases}
    report['visual_review_excluded_cases'] = decisions['excluded_cases']
    report['delivery_review_version'] = decisions['version']
    report['preview_reviewed_cases'] = sorted(visually_checked)
    report['all_completed_case_previews_checked'] = len(visually_checked) == len(cases)
    report['configuration_versions'] = sorted(fingerprints)
    report['scope_change_explicitly_recorded'] = len(contexts)>1
    report['final_delivery_targets'] = final_targets
    report['thoracic_npy_count'] = sum(r['vertebra'].startswith('T') for c in cases for r in c['uploaded'])
    report['lumbar_npy_count'] = sum(r['vertebra'].startswith('L') for c in cases for r in c['uploaded'])
    atomic_json(ROOT/'reports'/'full_delivery_verification.json',report)
    print(json.dumps({k:report[k] for k in ['successful_cases','npy_count','GB','GiB','status_counts','failed_cases']},ensure_ascii=False),flush=True)
    return report


if __name__ == '__main__':
    verify()
