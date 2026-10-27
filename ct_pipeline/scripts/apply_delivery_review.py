"""Quarantine explicitly reviewed exports; original DICOM/core artifacts stay intact."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from ctpipeline.common import atomic_json, file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def apply():
    cfg = read(ROOT/'configs/full.authorized.json')
    root = (ROOT/'configs'/cfg['output_dir']).resolve()
    delivery = Path(cfg['npy_export']['delivery_dir']).resolve()
    review = (root/cfg['npy_export']['review_folder']).resolve()
    assert review.is_relative_to(root)
    state = read(root/'批处理状态.json')
    decisions = read(ROOT/'reports/delivery_review_decisions.json')
    assert decisions['run_fingerprint'] == state['run_fingerprint']
    completed = {r['case_id']: r for r in state['results'] if r['state']=='verified_and_exported'}
    for case, decision in decisions['excluded_cases'].items():
        assert case in completed, 'REVIEW_ONLY_COMPLETED_CASES'
        path = root/'本地质控与空间信息'/(case+'_npy.json')
        manifest = read(path)
        backup = path.with_name(case+'_automatic_export_before_visual_review.json')
        if not backup.exists():
            atomic_json(backup, manifest)
        for row in manifest['vertebrae']:
            if row['export_state'] != 'upload':
                continue
            source = Path(row['export_file']).resolve()
            assert source.parent == delivery and source.suffix=='.npy'
            target = (review/source.name).resolve()
            assert target.parent == review
            if source.exists():
                assert file_hash(source)==row['sha256']
            if target.exists():
                assert file_hash(target)==row['sha256']
            else:
                assert source.exists(), 'REVIEW_SOURCE_MISSING'
                temp = target.with_name('.'+target.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
                shutil.copyfile(source, temp)
                assert file_hash(temp)==row['sha256']
                temp.rename(target)
            if source.exists():
                source.unlink()
            row['automatic_status']=row['status']
            row['automatic_issues']=row['issues']
            row['status']='review_required'
            row['validity']=False
            row['issues']=list(row['issues'])+[decision['reason']]
            row['export_state']='local_review_only'
            row['export_file']=str(target.relative_to(root))
            row['delivery_review_version']=decisions['version']
        manifest['counts']=dict(Counter(r['export_state'] for r in manifest['vertebrae']))
        manifest['delivery_review']=decision
        manifest['delivery_review_version']=decisions['version']
        atomic_json(path, manifest)
        completed[case]['counts']=manifest['counts']
        print(case, 'VISUAL_REVIEW_QUARANTINED', manifest['counts'], flush=True)
    # The live runner owns status while active; do not race its atomic publisher.
    if state['state']=='completed_with_review_items':
        state['upload_npy_count']=len(list(delivery.glob('*.npy')))
        state['upload_bytes']=sum(p.stat().st_size for p in delivery.glob('*.npy'))
        state['delivery_review_version']=decisions['version']
        state['visual_review_excluded_cases']=list(decisions['excluded_cases'])
        atomic_json(root/'批处理状态.json',state)
    atomic_json(ROOT/'reports/delivery_review_applied.json', decisions)


if __name__=='__main__':
    apply()
