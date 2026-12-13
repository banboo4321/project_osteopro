import argparse
import json
import re
import sys
from pathlib import Path
from .common import ROOT, TARGETS, target_names, Config, atomic_json, digest, stage, stage_valid, write_csv, stamp

STAGES = ['convert', 'segment', 'roi', 'qc']

def inventory_load(cfg, refresh=False):
    inventory = cfg.run / 'inventory.json'
    private = cfg.run / 'source_manifest.private.json'
    if refresh or not inventory.exists() or not private.exists():
        from .inventory import discover
        return discover(cfg)
    return json.loads(inventory.read_text(encoding='utf-8')), json.loads(private.read_text(encoding='utf-8'))['series']

def case_key(cfg, source, stage_name):
    return digest([cfg.fingerprint, source['input_fingerprint'], stage_name])

def check_input_stats(cfg, source):
    for relative, size, modified in source['file_stats']:
        p = cfg.input / relative
        if not p.is_file() or p.stat().st_size != size or p.stat().st_mtime_ns != modified:
            raise ValueError('SOURCE_CHANGED_RERUN_INVENTORY')

def process(cfg, until='qc', only_case=None, retry_only=False, progress=None):
    from .environment import ResourceMonitor
    from .convert import convert_series
    from .segment import segment_case
    from .roi import export_rois
    from .qc import generate_qc, conversion_preview
    inventory, private = inventory_load(cfg)
    if any(i.get('reason') == 'unexpected_case_count' for i in inventory['issues']):
        raise ValueError('CASE_COUNT_REQUIRES_REVIEW')
    for case, series in inventory['selection'].items():
        if only_case and case != only_case:
            continue
        directory = cfg.run / 'cases' / case
        status_path = directory / 'case_status.json'
        if retry_only and status_path.exists() and json.loads(status_path.read_text(encoding='utf-8')).get('status') not in ['failed', 'incomplete']:
            continue
        source = private[series]
        check_input_stats(cfg, source)
        cfg.snapshot()
        case_status = {'case_id': case, 'series_id': series, 'run_fingerprint': cfg.fingerprint, 'status': 'incomplete', 'stages': {}, 'updated_utc': stamp()}
        for name in STAGES[:STAGES.index(until) + 1]:
            if progress:
                progress(case, name, 'running')
            path = directory / name
            key = case_key(cfg, source, name)
            if stage_valid(path, key):
                case_status['stages'][name] = 'skipped_verified_complete'
                print(case, name, 'SKIP', flush=True)
                if progress:
                    progress(case, name, 'complete')
                continue
            print(case, name, 'START', flush=True)
            try:
                with ResourceMonitor() as monitor:
                    with stage(path, key) as work:
                        if work is not None:
                            if name == 'convert':
                                convert_series(cfg, source, work)
                                conversion_preview(case, work/'ct_original.nii.gz', work)
                            elif name == 'segment':
                                segment_case(cfg, directory/'convert'/'ct_original.nii.gz', work)
                            elif name == 'roi':
                                export_rois(cfg, case, directory/'convert'/'ct_original.nii.gz', directory/'segment', work)
                            else:
                                generate_qc(case, directory/'convert'/'ct_original.nii.gz', directory/'segment', directory/'roi', work)
                            atomic_json(work/'resources.json', monitor.result())
                case_status['stages'][name] = 'complete'
                print(case, name, 'COMPLETE', flush=True)
                if progress:
                    progress(case, name, 'complete')
            except Exception as exc:
                message = str(exc)
                code = message if re.fullmatch(r'[A-Z_]+', message) else type(exc).__name__
                case_status.update(status='failed', failed_stage=name, error_code=code)
                case_status['stages'][name] = 'failed'
                atomic_json(status_path, case_status)
                print(case, name, 'FAILED', code, flush=True)
                break
            atomic_json(status_path, case_status)
        else:
            case_status['status'] = 'processing_complete_pending_medical_review' if until == 'qc' else 'incomplete'
            atomic_json(status_path, case_status)
    summarize(cfg)

def summarize(cfg):
    inv, private = inventory_load(cfg)
    case_rows, vertebra_rows, issue_rows = [], [], []
    for case in inv['cases']:
        directory = cfg.run/'cases'/case
        p = directory/'case_status.json'
        status = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'case_id':case, 'status':'review_required' if case not in inv['selection'] else 'not_started'}
        bytes_used = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()) if directory.exists() else 0
        timings, memory = {}, {}
        for name in STAGES:
            rp = directory/name/'resources.json'
            if rp.exists():
                resources = json.loads(rp.read_text(encoding='utf-8'))
                timings[name] = resources['wall_seconds']
                memory[name] = resources['sampled_peak_process_tree_RSS_GiB']
        vp = directory/'roi'/'vertebrae.json'
        rows = json.loads(vp.read_text(encoding='utf-8')) if vp.exists() else [{'case_id':case,'vertebra':v,'status':'segmentation_failed' if status.get('failed_stage')=='segment' else 'missing_unknown','issues':['pipeline_not_completed'],'whole_voxels':0,'body_voxels':0,'roi_file':'','validity':False} for v in target_names(cfg)]
        vertebra_rows.extend(rows)
        issue_rows.extend(r for r in rows if r['status'] != 'valid')
        case_rows.append({'case_id':case,'selected_series':inv['selection'].get(case,'unknown'),'completion_status':status['status'],'failed_stage':status.get('failed_stage',''),'error_code':status.get('error_code',''),'stage_seconds':timings,'stage_peak_RSS_GiB':memory,'output_GiB':bytes_used/2**30,'visible_whole_vertebrae':[r['vertebra'] for r in rows if r['whole_voxels'] > 0],'ROI_present':[r['vertebra'] for r in rows if r['roi_file']],'valid_ROIs':[r['vertebra'] for r in rows if r['status']=='valid'],'medical_numbering_review':'required'})
    write_csv(cfg.run/'case_table.csv', case_rows)
    write_csv(cfg.run/'vertebra_table.csv', vertebra_rows)
    write_csv(cfg.run/'review_table.csv', issue_rows)
    atomic_json(cfg.run/'summary.json', {'run_fingerprint':cfg.fingerprint,'case_results':case_rows,'inventory_issues':inv['issues'],'review_count':len(issue_rows),'full_data_scanned':False,'training_performed':False})
    print('Run:',cfg.run.name, 'cases:',len(case_rows),flush=True)

def main():
    p = argparse.ArgumentParser(description='CPU CT preprocessing only; no clinical label files or training')
    p.add_argument('command', choices=['check','inventory','convert','segment','roi','qc','run','resume','retry','summary','weights','audit','test'])
    p.add_argument('--config', default=str(ROOT/'configs'/'test.json'))
    p.add_argument('--case')
    args = p.parse_args()
    if args.command == 'check':
        from .environment import inspect_environment
        r = inspect_environment()
        print(json.dumps({k:r[k] for k in ['CPU','logical_processors','RAM_total_GiB','RAM_available_GiB','disk_space','torch','execution_device','CPU_tensor_test_pass']},ensure_ascii=False,indent=2))
        return
    if args.command == 'audit':
        from .segment import task_audit
        r = task_audit()
        atomic_json(ROOT/'reports'/'official_task_audit.json',r)
        print(json.dumps(r,ensure_ascii=False,indent=2))
        return
    if args.command == 'weights':
        from .segment import download_weights
        download_weights()
        return
    if args.command == 'test':
        import pytest
        sys.exit(pytest.main([str(ROOT/'tests'), '-q', '--basetemp', str(ROOT/'cache'/'pytest'), '--junitxml', str(ROOT/'reports'/'synthetic_tests.xml')]))
    cfg = Config(args.config)
    if args.command == 'inventory':
        inv, _ = inventory_load(cfg, refresh=True)
        print(json.dumps({'cases':inv['cases'],'selection':inv['selection'],'issues':inv['issues']},ensure_ascii=False,indent=2))
    elif args.command == 'summary':
        summarize(cfg)
    else:
        process(cfg, until=args.command if args.command in STAGES else 'qc', only_case=args.case, retry_only=args.command=='retry')
