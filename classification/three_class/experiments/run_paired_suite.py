"""Run paired label-scope trials serially and evaluate one validation-selected model.

No patient CSV is included in the inference release. The frozen test set is never
used to select an arm, seed, epoch, threshold, or checkpoint.
"""
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import uuid
import zipfile

ARMS = ('clean', 'all_train')
METRICS = ('accuracy', 'balanced_accuracy', 'macro_f1', 'auc_macro_ovr')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    temporary = Path(path).with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def confirmed_holdouts(config):
    fields = ['patient_id', 'label', 'class_name', 'split', 'T10', 'T11', 'T12',
              'T10_sha256', 'T11_sha256', 'T12_sha256']
    manifest = Path(config['manifest'])
    metadata = read(manifest.with_suffix('.json'))
    if digest(manifest) != metadata['manifest_sha256'] or digest(config['labels_file']) != metadata['labels_sha256']:
        raise ValueError('Frozen cohort hashes changed.')
    result = [tuple(row[field] for field in fields) for row in rows(manifest) if row['split'] in ('val', 'test')]
    return sorted(result)


def arm_statistics(records, seeds):
    groups = {}
    for arm in ARMS:
        group = [row for row in records if row['arm'] == arm]
        if {row['seed'] for row in group} != set(seeds) or len(group) != len(seeds):
            raise ValueError('Both arms need one completed run for every paired seed.')
        groups[arm] = {metric: {'mean': statistics.mean(row[metric] for row in group),
                                'std': statistics.stdev(row[metric] for row in group) if len(group) > 1 else 0.}
                       for metric in METRICS}
    gain = groups['all_train']['balanced_accuracy']['mean'] - groups['clean']['balanced_accuracy']['mean']
    f1_gain = groups['all_train']['macro_f1']['mean'] - groups['clean']['macro_f1']['mean']
    selected_arm = 'all_train' if gain >= .03 - 1e-12 and f1_gain >= -1e-12 else 'clean'
    eligible = [row for row in records if row['arm'] == selected_arm]
    selected = sorted(eligible, key=lambda row: (-row['balanced_accuracy'], row['val_loss'], row['seed']))[0]
    by_key = {(row['arm'], row['seed']): row for row in records}
    paired_gains = [by_key['all_train', seed]['balanced_accuracy'] - by_key['clean', seed]['balanced_accuracy'] for seed in seeds]
    return {'arm_validation_statistics': groups, 'all_minus_clean_balanced_accuracy': gain,
            'all_minus_clean_macro_f1': f1_gain, 'paired_balanced_accuracy_gains': paired_gains,
            'selection_rule': 'Choose all_train only if mean validation balanced accuracy improves >= 0.03 and mean macro F1 does not decrease; otherwise keep clean. Within arm choose highest validation balanced accuracy, then lower validation CE, then lower seed.',
            'selected': selected}


def completed_run(directory, arm, seed):
    required = ['training_summary.json', 'best_validation_metrics.json', 'best_cls_model.pth', 'history.csv']
    if not all((directory / name).is_file() for name in required):
        return None
    summary = read(directory / 'training_summary.json')
    metrics = read(directory / 'best_validation_metrics.json')
    matches = [row for row in rows(directory / 'history.csv') if int(row['epoch']) == summary['best_epoch']]
    if len(matches) != 1:
        raise ValueError('Selected epoch is not represented once in history.')
    record = {'arm': arm, 'seed': seed, 'best_epoch': int(summary['best_epoch']),
              'completed_epochs': int(summary['completed_epochs']), 'val_loss': float(matches[0]['val_loss']),
              **{key: float(metrics[key]) for key in METRICS},
              'checkpoint': str(directory / 'best_cls_model.pth'),
              'checkpoint_sha256': digest(directory / 'best_cls_model.pth')}
    if not all(math.isfinite(record[key]) for key in (*METRICS, 'val_loss')):
        raise ValueError('Non-finite completed validation result.')
    return record


def stop_owned(process):
    if process.poll() is not None:
        return
    if os.name == 'posix':
        try:
            group = os.getpgid(process.pid)
        except ProcessLookupError:
            return
        if group != process.pid:
            raise RuntimeError('Child process group no longer matches the owned group.')
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=10)


def run_owned(command, project, output, stage, log, timeout):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    started = time.monotonic()
    with Path(log).open('a', encoding='utf-8') as stream:
        stream.write('\nSUITE_ATTEMPT ' + now() + '\n')
        stream.flush()
        process = subprocess.Popen(command, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=(os.name == 'posix'))
        owned = {'pid': process.pid, 'pgid': process.pid if os.name == 'posix' else None,
                 'stage': stage, 'command': list(map(str, command)), 'started': now(), 'state': 'running'}
        save(output / 'owned_child.json', owned)
        try:
            while True:
                elapsed = time.monotonic() - started
                save(output / 'suite_status.json', {'state': 'running', 'stage': stage, 'child_pid': process.pid,
                                                   'elapsed_seconds': round(elapsed, 1), 'log': str(log), 'updated': now()})
                try:
                    returncode = process.wait(timeout=min(15., max(.1, timeout - elapsed)))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - started >= timeout:
                        raise TimeoutError(f'{stage} exceeded {timeout} seconds; preserved checkpoints and log.')
            if returncode:
                raise RuntimeError(f'{stage} exited with code {returncode}; inspect {log}')
            owned.update(state='completed', returncode=returncode, finished=now())
            save(output / 'owned_child.json', owned)
        except BaseException as error:
            stop_owned(process)
            owned.update(state='interrupted' if isinstance(error, (KeyboardInterrupt, InterruptedError)) else 'failed',
                         finished=now(), error_type=type(error).__name__, error=str(error))
            save(output / 'owned_child.json', owned)
            raise


def preserve_partial(path, output):
    path = Path(path).resolve()
    if not path.is_relative_to(output.resolve()) or path == output.resolve():
        raise ValueError('Partial-output preservation escaped this suite directory.')
    destination = path.with_name(path.name + '.preserved_' + uuid.uuid4().hex[:8])
    os.replace(path, destination)
    return destination


def suite(args):
    project, cohorts, output = map(lambda p: Path(p).resolve(), [args.project, args.cohorts, args.output])
    output.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('seeds must be distinct nonnegative integers.')
    if min(args.batch_size, args.accumulation_steps, args.max_run_seconds) <= 0 or args.workers < 0:
        raise ValueError('Invalid batch, accumulation, worker, or timeout setting.')
    # Linux advisory lock is released automatically after process exit, even on interruption.
    import fcntl
    lock = (output / '.suite.lock').open('a+')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another controller owns this suite output directory.')
    configs = {arm: read(cohorts / arm / 'config.json') for arm in ARMS}
    if configs['clean']['classes'] != configs['all_train']['classes'] or configs['clean']['input'] != configs['all_train']['input']:
        raise ValueError('Paired classes and preprocessing must be identical.')
    if confirmed_holdouts(configs['clean']) != confirmed_holdouts(configs['all_train']):
        raise ValueError('Clean validation/test patients or inputs differ between arms.')
    comparable = {}
    for arm, config in configs.items():
        comparable[arm] = deepcopy(config)
        for field in ('manifest', 'labels_file', 'seed'):
            comparable[arm].pop(field, None)
    if comparable['clean'] != comparable['all_train']:
        raise ValueError('Model and training settings must be paired, apart from cohort paths and initialization seed.')
    protocol = {'version': 1, 'project': str(project), 'cohorts': str(cohorts), 'seeds': seeds,
                'batch_size': args.batch_size, 'accumulation_steps': args.accumulation_steps, 'workers': args.workers,
                'max_run_seconds': args.max_run_seconds, 'minimum_balanced_accuracy_gain': .03,
                'cohort_config_sha256': {arm: digest(cohorts / arm / 'config.json') for arm in ARMS},
                'code_sha256': {p.relative_to(project).as_posix(): digest(p)
                                for p in sorted([*project.glob('*.py'), *(project / 'osteocls').glob('*.py')])}}
    protocol_path = output / 'suite_protocol.json'
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError('Existing suite protocol differs; preserve this experiment and use a new output directory.')
    save(protocol_path, protocol)
    completed = output / 'suite_completed.json'
    if completed.exists():
        result = read(completed)
        if not Path(result['release_archive']).is_file():
            raise FileNotFoundError('Suite is complete but release archive is missing; restore it without recomputing test results.')
        if digest(result['release_archive']) != result['release_sha256']:
            raise ValueError('Completed release archive changed; restore it without recomputing test results.')
        print(json.dumps({'state': 'already_completed', **result}, ensure_ascii=False), flush=True)
        return result
    (output / 'configs').mkdir(exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    suite_id = re.sub(r'[^A-Za-z0-9_-]', '_', output.name)[:30] + '_' + hashlib.sha256(str(output).encode()).hexdigest()[:8]
    records = []
    try:
        for seed in seeds:
            for arm in ARMS:
                config = deepcopy(configs[arm])
                config['seed'] = seed
                config['training'].update(batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
                                          num_workers=args.workers)
                name = f'paired_{suite_id}_{arm}_seed{seed}'
                config_path = output / 'configs' / (arm + '_seed' + str(seed) + '.json')
                if config_path.exists() and read(config_path) != config:
                    raise ValueError('Saved run configuration differs from the requested paired trial.')
                save(config_path, config)
                directory = project / 'runs' / name
                record = completed_run(directory, arm, seed)
                if record is None:
                    command = [sys.executable, '-u', str(project / 'train.py'), '--config', str(config_path), '--device', 'cuda']
                    checkpoint = directory / 'last_checkpoint.pth'
                    if checkpoint.is_file():
                        command += ['--resume', str(checkpoint)]
                    elif directory.exists():
                        raise RuntimeError('Incomplete run has no resume checkpoint: ' + str(directory))
                    else:
                        command += ['--run-name', name]
                    run_owned(command, project, output, f'{arm}_seed{seed}', output / 'logs' / (name + '.log'), args.max_run_seconds)
                    record = completed_run(directory, arm, seed)
                    if record is None:
                        raise RuntimeError('Training exited without complete validation artifacts.')
                records.append(record)
                write_csv(output / 'validation_runs.csv', records)
                save(output / 'validation_runs.json', records)
                print('RUN_COMPLETE ' + json.dumps(record, ensure_ascii=False), flush=True)
        decision = arm_statistics(records, seeds)
        selection = output / 'selection.json'
        if selection.exists() and read(selection) != decision:
            raise ValueError('Previously frozen checkpoint selection changed.')
        save(selection, decision)
        validation_result = {'state': 'validation_complete', 'finished': now(), 'protocol': protocol,
                             'validation_runs': records, **decision, 'test_evaluated': False}
        save(output / 'validation_summary.json', validation_result)
        if args.defer_test:
            save(output / 'suite_validation_completed.json', validation_result)
            save(output / 'suite_status.json', validation_result)
            print('VALIDATION_SUITE_COMPLETE ' + json.dumps(validation_result, ensure_ascii=False), flush=True)
            return validation_result
        chosen = Path(decision['selected']['checkpoint'])
        test_directory = output / 'selected_test'
        test_metrics = test_directory / 'metrics.json'
        if not test_metrics.exists():
            if test_directory.exists():
                preserve_partial(test_directory, output)
            command = [sys.executable, '-u', str(project / 'evaluate.py'), '--checkpoint', str(chosen),
                       '--split', 'test', '--device', 'cuda', '--output', str(test_directory)]
            run_owned(command, project, output, 'selected_test_evaluation', output / 'logs/test.log', args.max_run_seconds)
        test = read(test_metrics)
        if test['checkpoint_sha256'] != digest(chosen) or test['split'] != 'test':
            raise ValueError('Existing test metrics do not belong to the frozen selected checkpoint.')
        if not all((test_directory / name).is_file() for name in ['confusion_matrix.png', 'roc_ovr.png']):
            predictions = test_directory / 'predictions.private.csv'
            if not predictions.is_file():
                raise RuntimeError('Existing test metrics have no prediction table to restore missing plots; inspect partial outputs.')
            repair = (
                'import json,pandas as pd;from pathlib import Path;from osteocls.metrics import plot_evaluation;'
                'root=Path(__import__("sys").argv[1]);'
                'frame=pd.read_csv(root/"predictions.private.csv");'
                'metrics=json.loads((root/"metrics.json").read_text(encoding="utf-8"));'
                'plot_evaluation(root,frame.true_label.tolist(),frame[["prob_0","prob_1","prob_2"]].values,metrics)')
            run_owned([sys.executable, '-c', repair, str(test_directory)], project, output,
                      'restore_existing_test_plots', output / 'logs/test_plots.log', args.max_run_seconds)
        release = output / 'selected_release'
        ready_release = all((release / name).is_file() for name in ['best_cls_model.pth', 'model_spec.json', 'validation_metrics.json'])
        if not ready_release:
            if release.exists():
                preserve_partial(release, output)
            command = [sys.executable, str(project / 'scripts/package_release.py'), '--checkpoint', str(chosen), '--output', str(release)]
            run_owned(command, project, output, 'package_selected_release', output / 'logs/package.log', args.max_run_seconds)
        if digest(release / 'best_cls_model.pth') != digest(chosen):
            raise ValueError('Release weight does not match the frozen selection.')
        if read(release / 'model_spec.json')['checkpoint_sha256'] != digest(chosen):
            raise ValueError('Release model specification belongs to a different checkpoint.')
        summary = {'protocol': protocol, 'validation_runs': records, **decision, 'selected_test_metrics': test,
                   'test_policy': 'Only the validation-selected checkpoint evaluated; test did not participate in selection.'}
        save(output / 'suite_summary.json', summary)
        save(release / 'suite_summary.json', summary)
        save(release / 'test_metrics.json', test)
        whitelist = ['best_cls_model.pth', 'model_spec.json', 'validation_metrics.json', 'test_metrics.json', 'suite_summary.json']
        for filename in ['confusion_matrix.png', 'roc_ovr.png']:
            source = test_directory / filename
            if source.is_file():
                target = release / ('test_' + filename)
                if not target.exists():
                    target.write_bytes(source.read_bytes())
                whitelist.append(target.name)
        archive = output / 'release_assets.zip'
        temporary = archive.with_name(archive.name + '.tmp')
        if archive.exists():
            with zipfile.ZipFile(archive) as bundle:
                if set(bundle.namelist()) != set(whitelist) or any(hashlib.sha256(bundle.read(name)).hexdigest() != digest(release / name) for name in whitelist):
                    raise ValueError('Existing release archive differs; preserve it for inspection.')
        else:
            with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
                for name in whitelist:
                    bundle.write(release / name, name)
            os.replace(temporary, archive)
        result = {'state': 'complete', 'finished': now(), 'selected_arm': decision['selected']['arm'],
                  'selected_seed': decision['selected']['seed'], 'checkpoint': str(chosen),
                  'release_archive': str(archive), 'release_sha256': digest(archive),
                  'summary': str(output / 'suite_summary.json')}
        save(completed, result)
        save(output / 'suite_status.json', result)
        print('SUITE_COMPLETE ' + json.dumps(result, ensure_ascii=False), flush=True)
        return result
    except BaseException as error:
        save(output / 'suite_status.json', {'state': 'interrupted' if isinstance(error, (KeyboardInterrupt, InterruptedError)) else 'failed',
                                           'updated': now(), 'error_type': type(error).__name__, 'error': str(error),
                                           'completed_runs': len(records)})
        raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--cohorts', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', default='42,2026,3407')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--accumulation-steps', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-run-seconds', type=int, default=7200)
    parser.add_argument('--defer-test', action='store_true', help='Complete validation comparisons only; rerun without this flag to finalize the selected test evaluation and release.')
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise InterruptedError('Controller interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    suite(args)


if __name__ == '__main__':
    main()
