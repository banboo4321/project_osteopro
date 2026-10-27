"""Independent CPU checks and explicit exports, including referenced old runs."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def table(path):
    return pd.read_csv(path, dtype={'patient_id': str, 'mask_bits': str},
                       keep_default_na=False, float_precision='round_trip')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def calculate(frame):
    y, pred = frame.y_true.to_numpy(float), frame.y_pred.to_numpy(float)
    assert np.isfinite(y).all() and np.isfinite(pred).all()
    return {'n': len(y), 'mae': float(np.abs(y-pred).mean()),
            'rmse': float(np.sqrt(np.mean((y-pred)**2))),
            'r2': float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2))}


def audit_run(run, group, config, frame, stats, partitions):
    run, group = Path(run), Path(group)
    status = read_json(run/'status.json')
    method, seed, fold = status['method'], status['seed'], status['fold']
    assert status['status'] == 'completed' and status['epoch'] == 50
    assert status['inner_replay_exact'] and status['postprocessing_complete']
    assert status['holdout_evaluated'] is False
    history = table(run/'history.csv')
    assert history.epoch.tolist() == list(range(1, 51))
    assert np.isfinite(history.drop(columns='phase').to_numpy()).all()
    selected = int(history[history.epoch.gt(10)].sort_values(['val_mae', 'epoch']).iloc[0].epoch)
    assert selected == status['best_epoch']
    weight_hash = sha(run/'checkpoints/best.pt')
    assert weight_hash == status['best_checkpoint_sha256']
    checkpoint = torch.load(run/'checkpoints/best.pt', map_location='cpu', weights_only=False)
    assert checkpoint['role'] == 'best_inner_validation_model'
    assert (checkpoint['method'], checkpoint['seed'], checkpoint['fold'], checkpoint['epoch']) == (method, seed, fold, selected)
    assert all(bool(torch.isfinite(v).all()) for v in checkpoint['model'].values())
    provenance, scalers = read_json(run/'provenance.json'), read_json(run/'scalers.json')
    assert checkpoint['provenance'] == provenance and checkpoint['scalers'] == scalers
    assert checkpoint['config'] == config == yaml.safe_load((run/'config.resolved.yaml').read_text())
    registration = read_json(group/'registration.json')
    assert provenance['source_inventory'] == registration['source_inventory']
    assert provenance['partition_sha256'] == registration['partition_sha256']
    assert provenance['data_manifest_sha256'] == config['study']['manifest_sha256']
    assert provenance['pretrained_weights_loaded'] is False and provenance['holdout_images_read'] is False
    partition = partitions[partitions.fold.eq(fold)]
    for role, key in [('train', 'inner_training_ids'), ('inner_val', 'inner_validation_ids'), ('outer', 'outer_ids')]:
        assert sorted(partition[partition.role.eq(role)].patient_id) == provenance[key]
    ids = set(provenance['inner_training_ids'])
    assert scalers['training_ids'] == sorted(ids) and scalers['n_train'] == 211
    y = frame[frame.patient_id.isin(ids)].target.to_numpy(float)
    x = stats[stats.patient_id.isin(ids)][['mean', 'std']].to_numpy(float)
    for key, value in [('target_mean', y.mean()), ('target_std', y.std()),
                       ('raw_statistics_mean', x.mean(0)), ('raw_statistics_std', np.maximum(x.std(0), 1e-6))]:
        assert np.allclose(value, scalers[key], atol=1e-12, rtol=1e-12), key
    results = {}
    for role, predictions, metric_file in [('train', 'training_predictions.csv', 'training_metrics.json'),
                                            ('inner_val', 'inner_predictions.csv', 'inner_metrics.json'),
                                            ('outer', 'outer_predictions.csv', 'outer_metrics.json')]:
        data, expected = table(run/predictions), read_json(run/metric_file)
        assert data.patient_id.is_unique
        assert sorted(data.patient_id) == sorted(partition[partition.role.eq(role)].patient_id)
        truth = frame.set_index('patient_id').loc[data.patient_id]
        assert np.array_equal(data.y_true.to_numpy(), truth.target.to_numpy())
        assert np.array_equal(data.n_levels.to_numpy(), truth.n_levels.to_numpy())
        results[role] = calculate(data)
        for key, value in results[role].items():
            assert abs(value-expected[key]) < 1e-12, (key, value, expected[key])
    outer = table(run/'outer_predictions.csv').set_index('patient_id')
    assert read_json(run/'outer_metrics.json')['used_for_selection'] is False
    assert read_json(run/'outer_metrics.json')['checkpoint_sha256'] == weight_hash
    replay = read_json(run/'inner_replay.json')
    assert replay['exact'] is True and replay['checkpoint_sha256'] == weight_hash
    initialization = read_json(run/'initialization_audit.json')
    warmup_result = 'distinct architecture from scratch'
    if method != 'legacy_stats':
        assert initialization['all_common_tensors_identical'] is True
        warmup = read_json(run/'warmup_check.json')
        if 'reference' in warmup:
            reference = table(run.parent/warmup['reference']/'history.csv')
            columns = ['train_loss', 'val_loss', 'val_mae', 'val_rmse', 'val_r2']
            assert warmup['all_exact'] is True and warmup['epochs'] == 10
            assert np.array_equal(history.head(10)[columns].to_numpy(), reference.head(10)[columns].to_numpy())
            warmup_result = 'ten epochs exact versus '+warmup['reference']
        else:
            assert warmup['reference_role'] is True
            warmup_result = 'same-seed reference history retained'
    mask_dir = run/'missingness_outer'
    scope = read_json(mask_dir/'scope.json')
    masks = table(mask_dir/'all_mask_predictions.csv')
    complete_ids = set(outer[outer.n_levels.eq(7)].index)
    n_complete = len(complete_ids)
    assert scope['n_patients'] == n_complete and scope['checkpoint_sha256'] == weight_hash
    assert scope['patient_is_sampling_unit'] is True and scope['holdout_evaluated'] is False
    assert set(masks.patient_id) == complete_ids and len(masks) == 25*n_complete
    assert masks.groupby('patient_id').size().eq(25).all()
    assert not masks.duplicated(['patient_id', 'pattern', 'n_retained', 'repeat']).any()
    reference_masks = table(group/f'folds/fold{fold}/seed42/runs/mean/missingness_outer/all_mask_predictions.csv')
    mask_keys = ['patient_id', 'pattern', 'n_retained', 'repeat', 'mask_bits']
    assert masks[mask_keys].equals(reference_masks[mask_keys])
    assert masks.mask_bits.str.len().eq(7).all()
    assert np.array_equal(masks.mask_bits.str.count('1').to_numpy(), masks.n_retained.to_numpy())
    assert np.array_equal(masks.y_true.to_numpy(), outer.loc[masks.patient_id].y_true.to_numpy())
    assert np.allclose(abs(masks.y_true-masks.y_pred), masks.absolute_error, atol=1e-14, rtol=0)
    full = masks[masks.n_retained.eq(7)].set_index('patient_id')
    full_difference = float(abs(full.y_pred-outer.loc[full.index].y_pred).max())
    assert full_difference < 2e-6
    grouped = masks.groupby(['patient_id', 'pattern', 'n_retained'], as_index=False).absolute_error.mean()
    baseline = grouped[grouped.n_retained.eq(7)].set_index('patient_id').absolute_error
    grouped['degradation'] = grouped.absolute_error-grouped.patient_id.map(baseline)
    saved = table(mask_dir/'patient_averaged_errors.csv')
    group_keys = ['patient_id', 'pattern', 'n_retained']
    assert len(saved) == 13*n_complete and saved[group_keys].equals(grouped[group_keys])
    assert np.allclose(saved[['absolute_error', 'degradation']], grouped[['absolute_error', 'degradation']], atol=1e-14, rtol=0)
    summary = grouped.groupby(['pattern', 'n_retained'], as_index=False)[['absolute_error', 'degradation']].mean()
    saved_summary = table(mask_dir/'summary.csv')
    assert saved_summary[['pattern', 'n_retained']].equals(summary[['pattern', 'n_retained']])
    assert np.allclose(saved_summary[['absolute_error', 'degradation']], summary[['absolute_error', 'degradation']], atol=1e-14, rtol=0)
    if method == 'transformer_aux':
        proxies = table(run/'local_patient_BMD_proxies.csv')
        assert len(proxies) == 7*n_complete and set(proxies.patient_id) == complete_ids
        assert not proxies.duplicated(['patient_id', 'level']).any()
        assert all(sorted(p.level) == list(range(6, 13)) for _, p in proxies.groupby('patient_id'))
        assert np.isfinite(proxies.patient_BMD_proxy).all()
        assert np.array_equal(proxies.patient_report_BMD.to_numpy(), outer.loc[proxies.patient_id].y_true.to_numpy())
        assert history.head(10).train_aux_loss.eq(0).all() and history.iloc[10:].train_aux_loss.gt(0).all()
    for name in ['validation_regression.png', 'validation_regression.pdf', 'training_curves.png', 'training_curves.pdf']:
        assert (run/'figures'/name).stat().st_size > 0
    return {'status': 'passed', 'fold': fold, 'seed': seed, 'method': method,
            'checkpoint_sha256': weight_hash, 'selected_epoch': selected, 'history_epochs': 50,
            'inner_replay_record_exact': True, 'scalers_recomputed_inner_train_only': True,
            'provenance_verified': True, 'warmup_audit': warmup_result,
            'metrics_recomputed': results, 'mask_patients': n_complete,
            'mask_predictions': len(masks), 'patient_mask_groups': len(grouped),
            'maximum_full_mask_difference': full_difference,
            'holdout_images_read_by_audit': False, 'new_inference_performed_by_audit': False}


def audit_study(group, config, frame, stats, partitions, registration):
    from recover import run_path, files_inventory
    assert len(frame) == 330 and len(stats) == 2103 and len(partitions) == 1650
    schedule = read_json(group/'schedule.json')
    assert len(schedule) == 50
    results = [audit_run(run_path(group, item), group, config, frame, stats, partitions) for item in schedule]
    for saved in registration['preserved_completed_runs']:
        assert files_inventory(Path(saved['source_run'])) == saved['files'], saved['source_run']
    partial = registration['preserved_interrupted_attempt']
    assert files_inventory(Path(partial['path'])) == partial['files']
    before = read_json(group/'input_integrity_before_recovery.json')
    after = read_json(group/'input_integrity_after.json')
    assert before['n_development_patches'] == after['n_development_patches'] == 2103
    assert before['all_unchanged'] is True and after['all_unchanged'] is True
    assert after['holdout_images_read'] is False
    prefix = read_json(group/'folds/fold2/seed2026/runs/transformer_aux/interrupted_prefix_check.json')
    assert prefix['exact'] is True and prefix['epochs'] == 6 and prefix['old_checkpoint_loaded'] is False
    return {'status': 'passed', 'valid_fits': 50, 'completed_original_fits_unchanged': 35,
            'new_completed_fits': 15, 'interrupted_attempt_preserved': True,
            'interrupted_history_prefix_exact': True, 'development_patches_unchanged': 2103,
            'independent_patients': 330, 'holdout_images_read': False,
            'auxiliary_outputs_are_patient_overall_BMD_proxies': True, 'runs': results}


def export_artifacts(group, report, registration):
    from recover import run_path
    from bmd5.reference.common import json_write
    entries = {}
    def add(path, name):
        path = Path(path)
        assert path.is_file()
        assert name not in entries
        entries[name] = path
    for path in sorted(group.iterdir()):
        if path.is_file() and path.suffix in ['.json', '.csv', '.yaml', '.md', '.log', '.jsonl', '.txt']:
            add(path, path.name)
    for relative in registration['scientific_source_inventory']:
        add(group/'source_snapshot'/relative, 'source_snapshot/'+relative)
    for relative in registration['recovery_source_inventory']:
        add(group/'recovery_source_snapshot'/relative, 'recovery_source_snapshot/'+relative)
    for item in read_json(group/'schedule.json'):
        run = run_path(group, item)
        for path in sorted(run.resolve().rglob('*')):
            if path.is_file() and path.name not in ['last.pt', 'last.pt.tmp']:
                add(path, str(run.relative_to(group)/path.relative_to(run.resolve())))
    for fold in range(5):
        root = group/'folds'/f'fold{fold}'/'cheap_baselines'
        for path in sorted(root.resolve().rglob('*')):
            if path.is_file():
                add(path, str(root.relative_to(group)/path.relative_to(root.resolve())))
    for root, prefix in [(Path(report), 'final_report'), (group/'supplement', 'supplement'),
                          (group/'research_notes', 'research_notes')]:
        if root.exists():
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    add(path, str(Path(prefix)/path.relative_to(root)))
    manifest = pd.DataFrame([{'archive_path': name, 'bytes': path.stat().st_size,
                              'sha256': sha(path)} for name, path in sorted(entries.items())])
    manifest.to_csv(group/'artifact_manifest.csv', index=False)
    add(group/'artifact_manifest.csv', 'artifact_manifest.csv')
    archive = group/'final_artifacts.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as out:
        for name, path in sorted(entries.items()):
            out.write(path, name)
    with zipfile.ZipFile(archive) as check:
        assert check.testzip() is None
        assert len(check.namelist()) == len(entries) == len(set(check.namelist()))
        assert sum(name.endswith('/checkpoints/best.pt') for name in check.namelist()) == 50
    json_write(group/'final_delivery.json', {'archive': str(archive), 'bytes': archive.stat().st_size,
               'sha256': sha(archive), 'entries': len(entries), 'best_weights': 50,
               'fits': 50, 'report': str(report), 'zip_crc_verified': True,
               'referenced_original_runs_explicitly_exported': 35, 'holdout_evaluated': False})
