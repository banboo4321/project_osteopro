"""Authorized full CPU batch using existing pipeline and isolated environment."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ct_pipeline  # Set project-local caches and install the Unicode NIfTI bridge.
from ctpipeline.common import Config, atomic_json, stamp, file_hash
from ctpipeline.inventory import discover


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exporter = load_module('npy_export', 'export_upload_npy.py')
verifier = load_module('real_verifier', 'verify_outputs.py')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def preflight(config_path, input_dir_override=None, base_config_path=None):
    """Inventory to the writable project first; no writes to E during preflight."""
    base_config_path = base_config_path or (ROOT / 'configs' / 'full.template.json')
    template = read_json(base_config_path)
    input_dir = Path(input_dir_override or template['input_dir']).resolve()
    template.update(enabled=True, scope='full_authorized_T6-T12_' + input_dir.name,
                    input_dir=str(input_dir), expected_cases=0,
                    output_dir='../全量处理中间结果_' + input_dir.name,
                    information_sheet='用户于2026-10-03授权处理指定目录；仅T6-T12；不需要临床标签')
    # A new batch starts with no cases carried over from the previous delivery.
    template.pop('case_include', None)
    template.pop('previously_completed_cases', None)
    template['segmentation'].update(threads=4, case_parallelism=1,
                                    resample_threads=1, save_threads=1,
                                    fast=False, fastest=False, device='cpu')
    template['conversion'] = {
        'GDCM_force_orthogonal_direction': False,
        'reason': 'use each case DICOM-derived physical direction and verify against slice positions'
    }
    settings = template.setdefault('npy_export', {})
    settings.update(version='full-npy-v2-flat-delivery',
                    upload_statuses=['valid'], upload_folder='云端上传_仅合格NPY',
                    review_folder='本地待复核_请勿上传',
                    delivery_dir=str(input_dir.parent / (input_dir.name + '_处理结果')),
                    shape_dhw=[96,128,128], spacing_xyz_mm=[1,1,1], dtype='float32',
                    filename_template='{id}_{vertebra}_patch.npy',
                    upload_limit_decimal_gb=180, planning_case_count=500)
    local = ROOT / 'reports' / ('full_preflight_' + uuid.uuid4().hex[:12])
    class PreflightConfig:
        data = template
        input = Path(template['input_dir'])
        run = local
        def snapshot(self):
            self.run.mkdir(parents=True, exist_ok=True)
    print('DICOM_HEADER_INVENTORY_START', flush=True)
    inv, sources = discover(PreflightConfig())
    inv['issues'] = [i for i in inv['issues'] if i['reason'] != 'unexpected_case_count']
    template['expected_cases'] = len(inv['cases'])
    if not inv['cases']:
        raise ValueError('NO_DICOM_CASES_FOUND')
    template['npy_export']['planning_case_count'] = max(500, len(inv['cases']))
    config_path = config_path.resolve()
    if config_path.exists():
        raise ValueError('CONFIG_ALREADY_EXISTS_USE_EXISTING_CONFIGURATION')
    atomic_json(config_path, template)
    cfg = Config(config_path)
    # The header inventory is independent of expected-case count and output location.
    # Save it locally for the authorized runner to publish under the final version.
    atomic_json(local / 'inventory.json', inv)
    atomic_json(local / 'preflight_ready.json', {
        'config_path': str(config_path), 'fingerprint': cfg.fingerprint,
        'cases': len(inv['cases']), 'selected': len(inv['selection']),
        'series': len(inv['series']), 'issues': inv['issues'],
        'input_files': sum(len(s['files']) for s in sources.values()),
        'source_bytes': sum(sum(t[1] for t in s['file_stats']) for s in sources.values()),
        'ignored_non_DICOM_files': inv.get('ignored_non_DICOM_files', 'unknown')})
    atomic_json(ROOT / 'reports' / 'full_preflight_current.json', {'directory': str(local), 'fingerprint': cfg.fingerprint, 'config_path': str(config_path)})
    print(json.dumps(read_json(local/'preflight_ready.json'), ensure_ascii=False), flush=True)


def export_case(cfg, case, source, root):
    settings = cfg.data['npy_export']
    decision_path = ROOT / 'reports' / 'delivery_review_decisions.json'
    review_decision, review_version = None, None
    if decision_path.exists():
        decisions = read_json(decision_path)
        if decisions['run_fingerprint'] == cfg.fingerprint:
            review_decision = decisions['excluded_cases'].get(case)
            review_version = decisions['version']
    ids = {PurePosixPath(p.replace('\\','/')).parts[0] for p in source['files']}
    if len(ids) != 1 or not next(iter(ids)).isdigit():
        raise ValueError('AMBIGUOUS_NUMERIC_FOLDER_ID_REQUIRES_REVIEW')
    original_id = next(iter(ids))
    rows = read_json(cfg.run / 'cases' / case / 'roi' / 'vertebrae.json')
    records = []
    for row in rows:
        result = dict(row)
        result['original_folder_id'] = original_id
        if not row['roi_file']:
            result['export_state'] = 'skipped_no_reliable_roi'
            records.append(result)
            continue
        if row['status'] == 'valid' and not review_decision:
            folder, state = settings.get('delivery_dir', settings['upload_folder']), 'upload'
        elif row['status'] in ['partial_truncation', 'review_required'] or review_decision:
            folder, state = settings['review_folder'], 'local_review_only'
        else:
            raise ValueError('UNEXPECTED_IMAGE_STATUS')
        import numpy as np
        roi = cfg.run / 'cases' / case / 'roi' / row['roi_file']
        with np.load(roi, allow_pickle=False) as bundle:
            hu = bundle['hu']
            metadata = json.loads(bundle['metadata_json'].item())
        exporter.validate_hu(hu, metadata, row, settings, cfg.fingerprint)
        if review_decision and row['status'] == 'valid':
            result.update(automatic_status=row['status'], automatic_issues=row['issues'],
                          status='review_required', validity=False,
                          issues=list(row['issues'])+[review_decision['reason']],
                          delivery_review_version=review_version)
        filename = settings['filename_template'].format(id=original_id, vertebra=row['vertebra'])
        target = root / folder / filename
        if target.exists():
            actual = np.load(target, mmap_mode='r', allow_pickle=False)
            if actual.shape != hu.shape or actual.dtype != hu.dtype or not np.array_equal(actual, hu):
                raise ValueError('EXISTING_NPY_DIFFERS_FROM_CURRENT_SOURCE')
            del actual
            info = {'sha256': file_hash(target), 'bytes': target.stat().st_size}
        else:
            if state == 'upload':
                current_bytes = sum(p.stat().st_size for p in (root / folder).glob('*.npy'))
                if current_bytes + hu.nbytes + 512 > settings['upload_limit_decimal_gb'] * 1e9:
                    raise ValueError('UPLOAD_STORAGE_LIMIT_REACHED')
            # Keep the atomic temporary NPY on the same drive as the final file.
            work = target.parent / ('.' + filename + '.' + uuid.uuid4().hex[:8] + '.tmp')
            info = exporter.save_verified(work, hu)
            work.rename(target)
        result.update(info, export_state=state, export_file=str(target.relative_to(root)) if target.is_relative_to(root) else str(target), metadata=metadata)
        records.append(result)
    result = {'case_id': case, 'source_input_fingerprint': source['input_fingerprint'],
              'run_fingerprint': cfg.fingerprint, 'export_version': settings['version'],
              'hu_roundtrip_exact': True, 'medical_numbering_verified': False,
              'counts': dict(Counter(r['export_state'] for r in records)), 'vertebrae': records}
    if review_decision:
        result.update(delivery_review=review_decision, delivery_review_version=review_version)
    atomic_json(root / '本地质控与空间信息' / (case + '_npy.json'), result)
    return result


def run_batch(config_path):
    started = time.perf_counter()
    cfg = Config(config_path)
    entrypoint = ROOT / cfg.data.get('pipeline_entrypoint', 'ct_pipeline.py')
    if cfg.data.get('pipeline_entrypoint_sha256') and file_hash(entrypoint) != cfg.data['pipeline_entrypoint_sha256']:
        raise ValueError('PIPELINE_ENTRYPOINT_VERSION_CHANGED')
    root = cfg.output
    settings = cfg.data['npy_export']
    upload_dir = Path(settings.get('delivery_dir', root / settings['upload_folder']))
    marker = root / 'BATCH_CONFIGURATION.json'
    if marker.exists():
        if read_json(marker)['fingerprint'] != cfg.fingerprint:
            raise ValueError('OUTPUT_ROOT_ALREADY_USES_DIFFERENT_CONFIGURATION')
    elif root.exists() and any(root.iterdir()):
        raise ValueError('NONEMPTY_OUTPUT_ROOT_WITHOUT_CONFIGURATION')
    root.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        atomic_json(marker, {'fingerprint': cfg.fingerprint, 'configuration': cfg.data,
                            'script_sha256': file_hash(__file__), 'created_utc': stamp()})
    lock = root / 'BATCH_LOCK.json'
    import psutil
    if lock.exists():
        old = read_json(lock)
        if psutil.pid_exists(old['pid']):
            raise ValueError('BATCH_ALREADY_RUNNING')
        lock.rename(root / ('BATCH_LOCK.stale_' + uuid.uuid4().hex[:8] + '.json'))
    atomic_json(lock, {'pid': os.getpid(), 'fingerprint': cfg.fingerprint})
    for folder in [settings['upload_folder'], settings['review_folder'], '本地质控与空间信息', '批处理日志']:
        (root / folder).mkdir(exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    cfg.snapshot()
    if not (cfg.run / 'inventory.json').exists():
        pre = read_json(ROOT / 'reports' / 'full_preflight_current.json')
        if pre['fingerprint'] != cfg.fingerprint:
            raise ValueError('PREFLIGHT_VERSION_CHANGED')
        local = Path(pre['directory'])
        for filename in ['inventory.json','source_manifest.private.json','case_table.csv','study_table.csv','series_table.csv']:
            shutil.copyfile(local/filename, cfg.run/filename)
    inv = read_json(cfg.run / 'inventory.json')
    sources = read_json(cfg.run / 'source_manifest.private.json')['series']
    if len(inv['cases']) != cfg.data['expected_cases']:
        raise ValueError('CASE_COUNT_CHANGED')
    # The flat upload naming scheme requires one unique numeric folder ID per case.
    owners, blocked = {}, set()
    for case, series in inv['selection'].items():
        ids = {PurePosixPath(p.replace('\\','/')).parts[0] for p in sources[series]['files']}
        if len(ids) != 1 or not next(iter(ids)).isdigit():
            blocked.add(case)
        else:
            original_id = next(iter(ids))
            if original_id in owners:
                blocked.update([case, owners[original_id]])
            owners[original_id] = case
    runtime_issues = inv['issues'] + [{'case_id':c,'reason':'ambiguous_ID_for_flat_NPY_naming'} for c in sorted(blocked)]
    selected = {c:s for c,s in inv['selection'].items() if c not in blocked}
    if cfg.data.get('case_include') is not None:
        included = set(cfg.data['case_include'])
        if not included.issubset(selected):
            raise ValueError('REQUESTED_CASE_SELECTION_CHANGED')
        selected = {c:s for c,s in selected.items() if c in included}
    report = {'state': 'running', 'pid': os.getpid(), 'started_utc': stamp(),
              'run_fingerprint': cfg.fingerprint, 'run_directory': str(cfg.run),
              'total_cases': len(inv['cases']), 'selected_cases': len(selected),
              'inventory_issues': runtime_issues, 'results': [], 'full_data_scanned': True,
              'training_performed': False, 'medical_review_required': True}
    report['previously_completed_cases'] = cfg.data.get('previously_completed_cases', [])
    status_path = root / '批处理状态.json'
    def publish():
        report.update(updated_utc=stamp(), wall_seconds_this_launch=time.perf_counter()-started,
                      delivery_directory=str(upload_dir),
                      upload_npy_count=len(list(upload_dir.glob('*.npy'))),
                      upload_bytes=sum(p.stat().st_size for p in upload_dir.glob('*.npy')))
        atomic_json(status_path, report)
    publish()
    try:
        for case_index, (case, series) in enumerate(selected.items(), start=1):
            report['current_case'] = case
            report['current_stage'] = 'pipeline'
            publish()
            print('CASE_START', f'{case_index}/{len(selected)}', case, flush=True)
            if psutil.virtual_memory().available < 9 * 2**30:
                report.update(state='waiting_for_available_memory', current_stage='memory_check')
                publish()
                while psutil.virtual_memory().available < 9 * 2**30:
                    time.sleep(10)
                report['state'] = 'running'
                report['current_stage'] = 'pipeline'
                publish()
            if shutil.disk_usage(root).free < 20 * 2**30:
                raise ValueError('OUTPUT_DISK_FREE_SPACE_TOO_LOW')
            log = root/'批处理日志'/(case+'.log')
            with log.open('a', encoding='utf-8') as handle:
                child = subprocess.run([sys.executable,str(entrypoint),'resume','--config',str(config_path),'--case',case], cwd=ROOT, stdout=handle, stderr=handle)
            try:
                case_status = read_json(cfg.run/'cases'/case/'case_status.json')
                if child.returncode or case_status['status'] != 'processing_complete_pending_medical_review':
                    raise ValueError(case_status.get('error_code','PIPELINE_NOT_COMPLETE'))
                report['current_stage'] = 'independent_geometry_verification'
                publish()
                verified = verifier.verify_case(cfg, case, sources[series])
                atomic_json(root/'本地质控与空间信息'/(case+'_verification.json'), verified)
                exported = export_case(cfg, case, sources[series], root)
                result = {'case_id':case,'state':'verified_and_exported','counts':exported['counts']}
                print(case, 'VERIFIED_EXPORTED', json.dumps(exported['counts']), flush=True)
            except Exception as exc:
                result = {'case_id':case,'state':'failed_requires_review','error_type':type(exc).__name__,
                          'error_code': str(exc) if str(exc).replace('_','').isalnum() else 'SEE_LOCAL_CASE_LOG'}
                print(case, 'FAILED_REQUIRES_REVIEW', result['error_code'], flush=True)
            report['results'].append(result)
            publish()
        report.update(state='completed_with_review_items', current_case=None, current_stage=None,
                      succeeded_cases=sum(r['state']=='verified_and_exported' for r in report['results']),
                      failed_cases=sum(r['state']!='verified_and_exported' for r in report['results']),
                      unselected_cases=len(inv['cases'])-len(selected))
        publish()
        atomic_json(root/'CURRENT_RUN.json', {'current_run':cfg.run.name,'run_fingerprint':cfg.fingerprint,
                                            'medical_review_pending':True})
        # Correct the legacy test-only summary flag in the full batch report copy.
        if not (cfg.run/'summary.json').exists():
            from ctpipeline.cli import summarize
            summarize(cfg)
        summary = read_json(cfg.run/'summary.json')
        summary['full_data_scanned'] = True
        atomic_json(root/'全量处理汇总.json', summary)
        print('BATCH_FINISHED', report['succeeded_cases'], report['failed_cases'], flush=True)
    except BaseException:
        report.update(state='interrupted_or_environment_failure')
        publish()
        raise
    finally:
        # Remove only this task's own tiny process lock, never user data.
        if lock.exists() and read_json(lock)['pid'] == os.getpid():
            lock.unlink()


def supervise(config_path, preflight_pid):
    """Wait for the active inventory, then continue autonomously in this process."""
    import psutil
    supervisor_status = ROOT / 'reports' / 'full_supervisor_status.json'
    pointer = ROOT / 'reports' / 'full_preflight_current.json'
    atomic_json(supervisor_status, {'state':'waiting_for_inventory','pid':os.getpid(),
                                   'preflight_pid':preflight_pid,'updated_utc':stamp()})
    while not pointer.exists():
        if not psutil.pid_exists(preflight_pid):
            atomic_json(supervisor_status, {'state':'preflight_failed','pid':os.getpid(),'updated_utc':stamp()})
            raise ValueError('PREFLIGHT_STOPPED_WITHOUT_COMPLETED_INVENTORY')
        time.sleep(10)
    if Path(read_json(pointer)['config_path']).resolve() != config_path.resolve():
        raise ValueError('PREFLIGHT_CONFIG_PATH_MISMATCH')
    atomic_json(supervisor_status, {'state':'batch_running','pid':os.getpid(),'updated_utc':stamp()})
    try:
        run_batch(config_path.resolve())
    except BaseException:
        atomic_json(supervisor_status, {'state':'batch_failed','pid':os.getpid(),'updated_utc':stamp()})
        raise
    atomic_json(supervisor_status, {'state':'batch_finished','pid':os.getpid(),'updated_utc':stamp()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight','run','supervise'])
    parser.add_argument('--config', type=Path, default=ROOT/'configs'/'full.authorized.json')
    parser.add_argument('--input-dir', type=Path,
                        help='explicit DICOM input directory for a new preflight')
    parser.add_argument('--base-config', type=Path, default=ROOT/'configs'/'full.template.json',
                        help='configuration template; use an authorized target-scope template')
    parser.add_argument('--preflight-pid', type=int)
    args = parser.parse_args()
    if args.command == 'preflight':
        preflight(args.config, args.input_dir, args.base_config)
    elif args.command == 'run':
        run_batch(args.config.resolve())
    else:
        if not args.preflight_pid:
            raise ValueError('PREFLIGHT_PROCESS_ID_REQUIRED')
        supervise(args.config, args.preflight_pid)
