"""Authorized finite recovery using the unmodified experiment005 v002 engine."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def own_inventory():
    import hashlib
    names = ['recover.py', 'recovery.yaml', 'PROTOCOL.md', 'audit.py', 'supplement.py']
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def configure(settings):
    cfg = yaml.safe_load(Path(settings).read_text(encoding='utf-8'))
    sys.path.insert(0, str(Path(cfg['original_source'])/'src'))
    return cfg


def run_path(group, item):
    return Path(group)/'folds'/f"fold{item['fold']}"/f"seed{item['seed']}"/'runs'/item['method']


def key(item):
    return item['fold'], item['seed'], item['method']


def files_inventory(folder):
    from bmd5.reference.common import sha256
    return {str(p.relative_to(folder)): sha256(p) for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def inspect(cfg):
    from bmd5.runner import verify_sources
    from bmd5.reference.common import sha256
    old = Path(cfg['original_group'])
    verify_sources(old)
    schedule = read_json(old/'schedule.json')
    assert len(schedule) == 50 and len({key(x) for x in schedule}) == 50
    completed = []
    for item in schedule:
        path = run_path(old, item)
        if not (path/'status.json').exists():
            continue
        st = read_json(path/'status.json')
        if st['status'] == 'completed':
            assert st['epoch'] == 50 and st['inner_replay_exact'] and st['postprocessing_complete']
            assert sha256(path/'checkpoints/best.pt') == st['best_checkpoint_sha256']
            completed.append(item)
    assert len(completed) == cfg['expected_completed'] == 35
    assert completed == schedule[:35], 'Completed fits must be the original ordered prefix'
    assert len(schedule[35:]) == cfg['expected_remaining'] == 15
    interrupted = cfg['interrupted_fit']
    assert key(schedule[35]) == key(interrupted)
    partial = run_path(old, interrupted)
    assert read_json(partial/'status.json')['epoch'] == interrupted['completed_epochs'] == 6
    assert not (partial/'outer_predictions.csv').exists()
    return schedule, completed, schedule[35:]


def register(cfg):
    from bmd5.reference.common import json_write, sha256, utc_now
    from bmd5.data import read_inputs, make_partitions
    from bmd5.runner import integrity
    old, group = Path(cfg['original_group']), Path(cfg['recovery_group'])
    with (old/'execution.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule, completed, remaining = inspect(cfg)
        assert not group.exists(), 'Recovery output must be new'
        group.mkdir()
        for name in ['config.yaml', 'partitions.csv', 'development_manifest.csv',
                     'patch_statistics.csv', 'registration.json', 'schedule.json', 'preflight.json']:
            shutil.copyfile(old/name, group/name)
        (group/'source_snapshot').symlink_to(old/'source_snapshot', target_is_directory=True)
        for item in completed:
            dest = run_path(group, item)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(run_path(old, item), target_is_directory=True)
        for fold in range(5):
            dest = group/'folds'/f'fold{fold}'/'cheap_baselines'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(old/'folds'/f'fold{fold}'/'cheap_baselines', target_is_directory=True)
        scientific = yaml.safe_load((group/'config.yaml').read_text())
        frame, stats, held = read_inputs(scientific)
        parts = pd.read_csv(group/'partitions.csv', dtype={'patient_id': str})
        assert parts.equals(make_partitions(frame, scientific['study']))
        assert len(held) == 59 and not set(held) & set(frame.patient_id)
        integrity(stats, group, 'before_recovery')
        saved = []
        for item in completed:
            path = run_path(old, item)
            saved.append({**item, 'source_run': str(path), 'files': files_inventory(path)})
        partial = run_path(old, cfg['interrupted_fit'])
        registration = {
            'utc': utc_now(), 'status': 'explicitly_authorized_recovery',
            'original_group': str(old), 'recovery_group': str(group),
            'scientific_source_inventory': read_json(old/'registration.json')['source_inventory'],
            'recovery_source_inventory': own_inventory(),
            'copied_metadata_sha256': {n: sha256(group/n) for n in
                                      ['config.yaml', 'partitions.csv', 'development_manifest.csv',
                                       'patch_statistics.csv', 'registration.json', 'schedule.json']},
            'preserved_completed_runs': saved,
            'preserved_interrupted_attempt': {'path': str(partial), 'files': files_inventory(partial)},
            'original_group_status_snapshot': read_json(old/'group_status.json'),
            'remaining_schedule': remaining, 'completed_inherited': 35, 'new_fits_planned': 15,
            'valid_final_fits': 50, 'interrupted_epoch_prefix': 6,
            'restart_interrupted_fit_from_scratch': True, 'load_old_weights_for_training': False,
            'holdout_images_read': False,
            'center_ids_available': False, 'multicenter_source_is_collaborator_report': True,
        }
        json_write(group/'recovery_registration.json', registration)
        snapshot = group/'recovery_source_snapshot'
        snapshot.mkdir()
        for name in own_inventory():
            shutil.copyfile(ROOT/name, snapshot/name)
        json_write(group/'group_status.json', {'status': 'recovery_registered', 'completed_fits': 35,
                                              'planned_fits': 50, 'new_fits_completed': 0,
                                              'holdout_evaluated': False})
        (group/'step_log.md').write_text('# Experiment005 authorized recovery\n\n'
            + utc_now() + ': Preserved 35 completed conditions and the interrupted six-epoch attempt; '
            'registered exactly 15 fresh 50-epoch fits in an independent execution group.\n', encoding='utf-8')
    print(json.dumps({'group': str(group), 'completed_inherited': 35, 'new_fits': 15}), flush=True)


def verify_recovery(cfg, group, registration):
    from bmd5.runner import verify_sources
    from bmd5.reference.common import sha256
    assert own_inventory() == registration['recovery_source_inventory'], 'Recovery source changed'
    inv = verify_sources(group)
    assert inv == registration['scientific_source_inventory']
    for name, expected in registration['copied_metadata_sha256'].items():
        assert sha256(group/name) == expected, name
    return inv


def execute(cfg):
    from bmd5.reference.common import json_write, sha256, event, environment, utc_now
    from bmd5.data import read_inputs, fold_frames, fit_scalers
    from bmd5.engine import run_training
    from bmd5.postprocess import analyze_missingness
    from bmd5.analysis import report
    from bmd5.runner import integrity
    from audit import audit_run, audit_study, export_artifacts
    from supplement import write_supplement
    old, group = Path(cfg['original_group']), Path(cfg['recovery_group'])
    with (old/'execution.lock').open('rb') as original_lock, (group/'execution.lock').open('a') as lock:
        fcntl.flock(original_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert read_json(group/'group_status.json')['status'] == 'recovery_registered', 'No automatic restart'
        registration = read_json(group/'recovery_registration.json')
        inv = verify_recovery(cfg, group, registration)
        scientific = yaml.safe_load((group/'config.yaml').read_text())
        frame, stats, _ = read_inputs(scientific)
        parts = pd.read_csv(group/'partitions.csv', dtype={'patient_id': str})
        torch.set_num_threads(4)
        json_write(group/'environment_recovery.json', environment())
        completed, current = 35, None
        try:
            for item in registration['remaining_schedule']:
                if shutil.disk_usage(group).free < scientific['study']['minimum_free_disk_gb'] * 2**30:
                    raise RuntimeError('Disk below registered floor; no cleanup')
                verify_recovery(cfg, group, registration)
                current = run_path(group, item)
                assert not current.exists(), 'Never overwrite any attempt'
                state = {'status': 'running', 'utc': utc_now(), 'completed_fits': completed,
                         'planned_fits': 50, 'new_fits_completed': completed-35, **item,
                         'holdout_evaluated': False}
                json_write(group/'group_status.json', state)
                event(group/'events.jsonl', 'recovery_fit_started', **item)
                frames = fold_frames(frame, parts, item['fold'])
                scalers = fit_scalers(frames['train'], stats)
                model, outer, run_state = run_training(current, group, scientific, frames, stats, scalers,
                                                      item['method'], item['seed'], item['fold'], inv)
                analyze_missingness(model, current, frames['outer'], stats, scalers, scientific, item['method'], outer)
                if key(item) == key(cfg['interrupted_fit']):
                    original = pd.read_csv(run_path(old, item)/'history.csv', float_precision='round_trip')
                    actual = pd.read_csv(current/'history.csv', float_precision='round_trip').head(6)
                    columns = ['train_loss', 'train_global_loss', 'train_aux_loss', 'val_loss', 'val_mae', 'val_rmse', 'val_r2']
                    assert np.array_equal(original[columns].to_numpy(), actual[columns].to_numpy()), 'Original six-epoch prefix mismatch'
                    json_write(current/'interrupted_prefix_check.json', {'epochs': 6, 'exact': True,
                               'original_history_sha256': sha256(run_path(old, item)/'history.csv'),
                               'old_checkpoint_loaded': False})
                del model
                torch.cuda.empty_cache()
                run_state.update(status='completed', postprocessing_complete=True)
                json_write(current/'status.json', run_state)
                result = audit_run(current, group, scientific, frame, stats, parts)
                json_write(current/'independent_cpu_audit.json', result)
                completed += 1
                state.update(completed_fits=completed, new_fits_completed=completed-35)
                json_write(group/'group_status.json', state)
                event(group/'events.jsonl', 'recovery_fit_completed', **item, completed_fits=completed)
                report(group)
            assert completed == 50
            verify_recovery(cfg, group, registration)
            integrity(stats, group, 'after')
            audit = audit_study(group, scientific, frame, stats, parts, registration)
            json_write(group/'final_independent_audit.json', audit)
            final_report = report(group)
            write_supplement(group, final_report, scientific, frame, parts)
            json_write(group/'group_status.json', {'status': 'completed', 'utc': utc_now(),
                       'completed_fits': 50, 'planned_fits': 50, 'new_fits_completed': 15,
                       'final_report': str(final_report), 'holdout_evaluated': False})
            export_artifacts(group, final_report, registration)
            event(group/'events.jsonl', 'recovery_batch_completed', valid_fits=50, preserved=35, new=15)
        except BaseException as error:
            json_write(group/'group_status.json', {'status': 'failed', 'utc': utc_now(),
                       'completed_fits': completed, 'planned_fits': 50, 'current_run': str(current),
                       'error': repr(error), 'holdout_evaluated': False})
            (group/'failure_trace.txt').write_text(traceback.format_exc(), encoding='utf-8')
            event(group/'events.jsonl', 'recovery_failed', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inspect', 'register', 'execute'])
    parser.add_argument('--settings', default=str(ROOT/'recovery.yaml'))
    args = parser.parse_args()
    cfg = configure(args.settings)
    if args.action == 'inspect':
        schedule, completed, remaining = inspect(cfg)
        print(json.dumps({'completed': len(completed), 'remaining': remaining, 'planned': len(schedule)}))
    elif args.action == 'register':
        register(cfg)
    else:
        execute(cfg)


if __name__ == '__main__':
    main()
