"""Finite, separately registered ten-fit loss-transfer supplement."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
import yaml
from bmd5b.reference.common import sha256, json_write, utc_now, event, seed_all, environment
from bmd5b.data import read_inputs, fold_frames, fit_scalers
from bmd5b.density import fit_density
from bmd5b.runner import integrity


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def settings():
    return yaml.safe_load((ROOT/'configs/transfer.yaml').read_text())


def inventory():
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and p.suffix in ['.py', '.yaml', '.md', '.json'] and '__pycache__' not in p.parts}


def scientific_config(transfer):
    config = yaml.safe_load((ROOT/'configs/study_reference.yaml').read_text())
    config['study']['name'] = Path(transfer['output_group']).name
    config['study']['primary_methods'] = transfer['methods']
    config['study']['repeat_seeds'] = []
    config['study']['repeat_methods'] = []
    config['study']['planned_fits'] = transfer['fits']
    config['training']['label_density_weighting'] = copy.deepcopy(transfer['density'])
    return config


def runtime_config(group, config, fold):
    result = copy.deepcopy(config)
    path = group/'folds'/f'fold{fold}'/'density_state.json'
    result['training']['density_state_path'] = str(path)
    result['training']['density_state_sha256'] = sha256(path)
    return result


def run_path(group, fold, method):
    return group/'folds'/f'fold{fold}'/'seed42'/'runs'/method


def verify(group):
    registration = J(group/'registration.json')
    assert inventory() == registration['source_inventory'], 'Frozen supplemental source changed'
    assert sha256(group/'config.yaml') == registration['config_sha256']
    assert sha256(group/'partitions.csv') == registration['partition_sha256']
    for fold, expected in registration['density_state_sha256'].items():
        assert sha256(group/'folds'/f'fold{fold}'/'density_state.json') == expected
    return registration


def register(transfer):
    group, primary = Path(transfer['output_group']), Path(transfer['primary_group'])
    assert not group.exists()
    assert J(primary/'recovery_registration.json')['valid_final_fits'] == 50
    config = scientific_config(transfer)
    frame, stats, holdout = read_inputs(config)
    parts = pd.read_csv(primary/'partitions.csv', dtype={'patient_id': str})
    assert len(frame) == 330 and len(holdout) == 59 and not set(frame.patient_id)&set(holdout)
    group.mkdir()
    (group/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    shutil.copyfile(primary/'partitions.csv', group/'partitions.csv')
    frame.to_csv(group/'development_manifest.csv', index=False)
    stats.to_csv(group/'patch_statistics.csv', index=False)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'src')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'), '-v'],
                           cwd=ROOT, env=env, capture_output=True, text=True)
    (group/'unit_tests.log').write_text(tests.stdout+'\n'+tests.stderr, encoding='utf-8')
    assert tests.returncode == 0, 'Density mechanism checks failed'
    density_hashes, controls = {}, []
    for fold in transfer['folds']:
        frames = fold_frames(frame, parts, fold)
        fold_dir = group/'folds'/f'fold{fold}'
        fold_dir.mkdir(parents=True)
        state = fit_density(frames['train'], transfer['density'])
        assert set(state['training_ids']) == set(frames['train'].patient_id)
        assert not set(state['training_ids'])&(set(frames['inner_val'].patient_id)|set(frames['outer'].patient_id))
        json_write(fold_dir/'density_state.json', state)
        density_hashes[str(fold)] = sha256(fold_dir/'density_state.json')
        pd.DataFrame([{'patient_id': pid, 'target': state['training_targets'][pid],
                       'density': state['training_densities'][pid], 'weight': state['patient_weights'][pid]}
                      for pid in state['training_ids']]).to_csv(fold_dir/'training_density_weights.csv', index=False)
        reference = run_path(group, fold, 'mean')
        reference.parent.mkdir(parents=True)
        reference.symlink_to(run_path(primary, fold, 'mean'), target_is_directory=True)
        for method in transfer['methods']:
            original = run_path(primary, fold, method)
            status = J(original/'status.json')
            assert status['status'] == 'completed' and status['seed'] == 42
            assert sha256(original/'checkpoints/best.pt') == status['best_checkpoint_sha256']
            controls.append({'fold': fold, 'method': method, 'run': str(original),
                             'best_checkpoint_sha256': status['best_checkpoint_sha256'],
                             'outer_predictions_sha256': sha256(original/'outer_predictions.csv')})
    schedule = [{'fold': f, 'seed': 42, 'method': m} for f in transfer['folds'] for m in transfer['methods']]
    assert len(schedule) == transfer['fits'] == 10
    json_write(group/'schedule.json', schedule)
    inv = inventory()
    for name in inv:
        target = group/'source_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    helper = Path(transfer['recovery_source'])/'audit.py'
    json_write(group/'registration.json', {'utc': utc_now(), 'source_inventory': inv,
               'config_sha256': sha256(group/'config.yaml'), 'partition_sha256': sha256(group/'partitions.csv'),
               'density_state_sha256': density_hashes, 'planned_fits': 10,
               'controls': controls, 'independent_audit_helper_sha256': sha256(helper),
               'same_primary_patient_partitions': True, 'exploratory_after_primary_development': True,
               'outer_scores_not_used_to_tune_weight_parameters': True,
               'holdout_images_read': False, 'seed': 42, 'all_models_from_scratch': True})
    integrity(stats, group, 'before')
    json_write(group/'group_status.json', {'status': 'registered_waiting_for_primary', 'completed_fits': 0,
                                          'planned_fits': 10, 'holdout_evaluated': False})
    print(json.dumps({'registered': str(group), 'fits': 10, 'unit_tests_passed': True}), flush=True)


def gpu_preflight(group, config, frame, stats, parts):
    from bmd5b.models import build_model
    from bmd5b.engine import loader, epoch_train
    frames = fold_frames(frame, parts, 0)
    config = runtime_config(group, config, 0)
    scalers = fit_scalers(frames['train'], stats)
    selected = frames['train'][frames['train'].n_levels.eq(7)].head(2)
    records = []
    for method in ['transformer', 'transformer_aux']:
        seed_all(42, True)
        model = build_model(config, scalers, method).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['warmup_learning_rate'])
        dl = loader(selected, config, stats, True, torch.Generator().manual_seed(99), batch_size=2)
        result = epoch_train(model, dl, optimizer, config, scalers, method, warmup=False)
        assert np.isfinite(list(result.values())).all()
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
        records.append({'method': method, 'actual_patients': 2, 'inner_training_only': True, **result})
        del optimizer, model, dl
        torch.cuda.empty_cache()
    json_write(group/'gpu_preflight.json', {'status': 'passed', 'discarded_models': True, 'checks': records,
                                           'holdout_images_read': False})


def execute(transfer):
    group, primary = Path(transfer['output_group']), Path(transfer['primary_group'])
    assert J(group/'group_status.json')['status'] == 'registered_waiting_for_primary', 'No automatic restart'
    while True:
        state = J(primary/'group_status.json')
        pid = J(primary/'launcher.json')['pid']
        proc = Path('/proc', str(pid), 'stat')
        try:
            alive = proc.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        except FileNotFoundError:
            alive = False
        if state['status'] == 'failed' or (not alive and state['status'] != 'completed'):
            json_write(group/'group_status.json', {'status': 'blocked_primary_failure', 'primary_state': state,
                                                   'completed_fits': 0, 'planned_fits': 10})
            raise RuntimeError('Primary batch did not finish; supplemental fits not started')
        if state['status'] == 'completed' and (primary/'final_delivery.json').exists() and not alive:
            break
        if state['status'] == 'completed' and not alive and not (primary/'final_delivery.json').exists():
            raise RuntimeError('Primary final export incomplete; supplemental fits not started')
        time.sleep(30)
    original = Path(J(primary/'recovery_registration.json')['original_group'])
    sys.path.insert(0, transfer['recovery_source'])
    from audit import audit_run
    from bmd5b.engine import run_training
    from bmd5b.postprocess import analyze_missingness
    from density_report import write_report, export_bundle
    config = yaml.safe_load((group/'config.yaml').read_text())
    frame, stats, _ = read_inputs(config)
    parts = pd.read_csv(group/'partitions.csv', dtype={'patient_id': str})
    registration = verify(group)
    assert sha256(Path(transfer['recovery_source'])/'audit.py') == registration['independent_audit_helper_sha256']
    completed, current = 0, None
    with (original/'execution.lock').open('rb') as old_lock, (group/'execution.lock').open('a') as lock:
        fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            torch.set_num_threads(4)
            json_write(group/'environment.json', environment())
            gpu_preflight(group, config, frame, stats, parts)
            for item in J(group/'schedule.json'):
                if shutil.disk_usage(group).free < config['study']['minimum_free_disk_gb']*2**30:
                    raise RuntimeError('Disk below registered floor; no cleanup')
                verify(group)
                fold, method = item['fold'], item['method']
                current = run_path(group, fold, method)
                assert not current.exists()
                json_write(group/'group_status.json', {'status': 'running', 'utc': utc_now(),
                           'completed_fits': completed, 'planned_fits': 10, **item, 'holdout_evaluated': False})
                frames = fold_frames(frame, parts, fold)
                scalers = fit_scalers(frames['train'], stats)
                runtime = runtime_config(group, config, fold)
                model, outer, status = run_training(current, group, runtime, frames, stats, scalers,
                                                    method, 42, fold, registration['source_inventory'])
                analyze_missingness(model, current, frames['outer'], stats, scalers, runtime, method, outer)
                del model
                torch.cuda.empty_cache()
                status.update(status='completed', postprocessing_complete=True)
                json_write(current/'status.json', status)
                audit = audit_run(current, group, runtime, frame, stats, parts)
                state = J(group/'folds'/f'fold{fold}'/'density_state.json')
                expected = fit_density(frames['train'], transfer['density'])
                assert expected == state
                audit.update(density_training_only=True, density_state_sha256=runtime['training']['density_state_sha256'])
                json_write(current/'independent_cpu_audit.json', audit)
                completed += 1
                event(group/'events.jsonl', 'supplement_fit_completed', **item, completed_fits=completed)
                write_report(group, primary, config, parts, complete=False)
            assert completed == 10
            verify(group)
            integrity(stats, group, 'after')
            final = write_report(group, primary, config, parts, complete=True)
            json_write(group/'group_status.json', {'status': 'completed', 'utc': utc_now(), 'completed_fits': 10,
                                                  'planned_fits': 10, 'holdout_evaluated': False})
            export_bundle(group, final)
        except BaseException as error:
            json_write(group/'group_status.json', {'status': 'failed', 'utc': utc_now(), 'completed_fits': completed,
                       'planned_fits': 10, 'current_run': str(current), 'error': repr(error), 'holdout_evaluated': False})
            (group/'failure_trace.txt').write_text(traceback.format_exc(), encoding='utf-8')
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'execute'])
    action = parser.parse_args().action
    transfer = settings()
    if action == 'register':
        register(transfer)
    else:
        execute(transfer)


if __name__ == '__main__':
    main()
