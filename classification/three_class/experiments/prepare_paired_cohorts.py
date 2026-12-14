"""Prepare matched clean/all-training cohorts with identical confirmed holdouts.

Run on the server after extracting the existing standalone osteocls upload package.
Only new experiment files are written. Source labels, arrays and package code stay intact.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import re
import sys

import numpy as np
import pandas as pd

CLASSES = ['正常', '骨量减少', '骨质疏松']
HASH_COLUMNS = [v + '_sha256' for v in ['T10', 'T11', 'T12']]
INPUT_COLUMNS = ['patient_id', 'label', 'class_name', 'T10', 'T11', 'T12', *HASH_COLUMNS]


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def class_counts(frame):
    counts = Counter(frame.class_name)
    return {name: int(counts[name]) for name in CLASSES}


def holdout_hash(frame):
    rows = frame.loc[frame.split.isin(['val', 'test']), ['split', *INPUT_COLUMNS]].sort_values(['split', 'patient_id'])
    content = rows.to_json(orient='records', force_ascii=False, double_precision=15)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def candidate_labels(clean, review, normalize_id):
    clean = clean.copy()
    clean.patient_id = clean.patient_id.map(normalize_id)
    if clean.patient_id.duplicated().any() or clean.patient_id.eq('').any():
        raise ValueError('Resolve duplicate or blank IDs in clean labels first.')
    for row in clean.itertuples():
        if not re.fullmatch(r'[0-9]+', row.patient_id) or row.class_name not in CLASSES or int(row.label) != CLASSES.index(row.class_name):
            raise ValueError('Unexpected clean patient ID or class encoding.')
    clean = clean[['patient_id', 'label', 'class_name']].copy()
    clean.label = clean.label.astype(int)
    clean['label_source'] = 'confirmed'
    records, excluded = [], []
    review = review.copy()
    review.patient_id = review.patient_id.map(normalize_id)
    clean_ids = set(clean.patient_id)
    for pid, rows in review.groupby('patient_id', sort=True, dropna=False):
        # Empty cells never supply a class. A unique existing nonempty class may be provisional.
        names = {str(value).strip() for value in rows.class_name if str(value).strip()}
        if not re.fullmatch(r'[0-9]+', str(pid)):
            reason = 'unresolved_patient_id'
        elif pid in clean_ids:
            reason = 'already_in_clean'
        elif not names:
            reason = 'no_existing_class'
        elif len(names) != 1:
            reason = 'conflicting_nonempty_classes'
        elif next(iter(names)) not in CLASSES:
            reason = 'unknown_class'
        else:
            name = next(iter(names))
            records.append({'patient_id': pid, 'label': CLASSES.index(name), 'class_name': name,
                            'label_source': 'provisional_existing_class'})
            continue
        excluded.append({'patient_id': pid, 'reason': reason, 'source_rows': len(rows),
                         'existing_classes': '|'.join(sorted(names))})
    candidates = pd.DataFrame(records, columns=['patient_id', 'label', 'class_name', 'label_source'])
    return clean, candidates, excluded


def validation_baselines(frame, summarize):
    train = frame[frame.split.eq('train')]
    val = frame[frame.split.eq('val')]
    counts = np.bincount(train.label.astype(int), minlength=3)
    majority = int(counts.argmax())  # Chosen from training labels only.
    probabilities = np.zeros((len(val), 3), dtype=float)
    probabilities[:, majority] = 1.
    report = summarize(val.label.astype(int).tolist(), probabilities, CLASSES)
    support = np.bincount(val.label.astype(int), minlength=3).astype(float)
    expected = np.repeat((support / 3)[:, None], 3, axis=1)
    expected_f1 = np.mean([2 * expected[i, i] / (support[i] + len(val) / 3) for i in range(3)])
    return {'split': 'val', 'training_class_counts': counts.tolist(),
            'majority_class_from_train': majority, 'majority_class_name': CLASSES[majority],
            'majority_constant_classifier': report,
            'uniform_random_expected': {'accuracy': 1 / 3, 'balanced_accuracy': 1 / 3,
                'macro_f1_from_expected_confusion': float(expected_f1),
                'expected_confusion_matrix': expected.tolist(), 'constant_score_auc_macro_ovr': .5,
                'definition': 'Analytic expected counts for uniform random class predictions; no test model evaluation.'}}


def prepare_pair(project, data_dir, output):
    project, data_dir, output = map(lambda p: Path(p).resolve(), [project, data_dir, output])
    if not (project / 'osteocls/prepare.py').is_file() or not data_dir.is_dir():
        raise ValueError('Expected an osteocls project and an existing extracted array directory.')
    if output.exists():
        raise FileExistsError('Use a new output directory; existing experiments are preserved.')
    if output == project or project.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError('Use a separate experiment output directory.')
    sys.path.insert(0, str(project))
    prep = importlib.import_module('osteocls.prepare')
    common = importlib.import_module('osteocls.common')
    metrics = importlib.import_module('osteocls.metrics')
    if Path(prep.__file__).resolve().parents[1] != project:
        raise ValueError('A different osteocls package is already imported in this process.')
    config = common.load_config(project / 'configs/train_3080ti.json')
    config['input']['normalization'] = 'hu_window'
    config['input']['hu_window'] = [-1000., 2000.]
    config['seed'] = 42
    config['split'] = {'train': .70, 'val': .15, 'test': .15}
    config['training'].update(epochs=80, batch_size=2, accumulation_steps=4, amp=True)
    clean_file, review_file = project / 'labels/labels_clean.csv', project / 'labels/labels_review.csv'
    clean = pd.read_csv(clean_file, dtype={'patient_id': str}, keep_default_na=False)
    review = pd.read_csv(review_file, dtype=str, keep_default_na=False)
    clean, candidates, label_exclusions = candidate_labels(clean, review, common.normalize_id)
    output.mkdir(parents=True, exist_ok=False)
    audit_dir = output / 'audit'
    audit_dir.mkdir()
    write_csv(audit_dir / 'review_label_exclusions.private.csv', label_exclusions,
              ['patient_id', 'reason', 'source_rows', 'existing_classes'])

    # SHA cache also checks that no source file changes between duplicate checks and prepare.
    cache = {}
    def checked_sha(path):
        path = Path(path).resolve()
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        if path in cache:
            old_signature, value = cache[path]
            if signature != old_signature:
                raise ValueError('INPUT_CHANGED_DURING_PREPARATION')
            return value
        value = common.sha256(path)
        if (path.stat().st_size, path.stat().st_mtime_ns) != signature:
            raise ValueError('INPUT_CHANGED_DURING_PREPARATION')
        cache[path] = (signature, value)
        return value

    known_ids = set(clean.patient_id) | set(candidates.patient_id)
    entries = prep.index_arrays(data_dir)
    duplicate_rows, resolution = [], dict(entries)
    for (pid, vertebra), choices in sorted(entries.items()):
        if pid not in known_ids or len(choices) <= 1:
            continue
        choices = sorted(choices, key=lambda p: p.relative_to(data_dir).as_posix())
        safe = all(path.resolve().is_relative_to(data_dir) for path in choices)
        hashes = [checked_sha(path) for path in choices] if safe else ['outside_root'] * len(choices)
        identical = safe and len(set(hashes)) == 1
        decision = 'identical_same_id_collapsed' if identical else 'different_same_id_excluded_by_prepare'
        if identical:
            resolution[(pid, vertebra)] = [choices[0]]
        for path, digest in zip(choices, hashes):
            duplicate_rows.append({'patient_id': pid, 'vertebra': vertebra, 'decision': decision,
                                   'path': path.relative_to(data_dir).as_posix(), 'sha256': digest})
    write_csv(audit_dir / 'duplicate_images.private.csv', duplicate_rows,
              ['patient_id', 'vertebra', 'decision', 'path', 'sha256'])

    # The first extracted-directory level is the preserved archive/year bundle.
    # Never assemble a complete patient from complementary incomplete bundles.
    def source_bundle(path):
        parts = path.relative_to(data_dir).parts
        return parts[0] if len(parts) > 1 else '.'
    mixed_bundle_ids, bundle_rows = set(), []
    for pid in sorted(known_ids):
        selected = [resolution.get((pid, vertebra), []) for vertebra in ['T10', 'T11', 'T12']]
        if any(len(paths) != 1 for paths in selected):
            continue  # Missing or differing candidates are handled by original prepare.
        available = defaultdict(set)
        for vertebra in ['T10', 'T11', 'T12']:
            for path in entries.get((pid, vertebra), []):
                available[source_bundle(path)].add(vertebra)
        complete_bundles = sorted(bundle for bundle, names in available.items() if names == {'T10', 'T11', 'T12'})
        if not complete_bundles:
            mixed_bundle_ids.add(pid)
            bundle_rows.append({'patient_id': pid, 'decision': 'incomplete_source_bundles_excluded',
                                'bundle': '|'.join(sorted(available))})
        else:
            chosen = complete_bundles[0]
            for vertebra in ['T10', 'T11', 'T12']:
                paths = [path for path in entries[(pid, vertebra)] if source_bundle(path) == chosen]
                resolution[(pid, vertebra)] = [min(paths, key=lambda p: p.relative_to(data_dir).as_posix())]
            bundle_rows.append({'patient_id': pid, 'decision': 'complete_source_bundle_selected', 'bundle': chosen})
    write_csv(audit_dir / 'source_bundle_choices.private.csv', bundle_rows, ['patient_id', 'decision', 'bundle'])

    # Detect aliases across IDs before invoking the original prepare once.
    triplets = defaultdict(list)
    clean_ids = set(clean.patient_id)
    for pid in sorted(known_ids):
        if pid in mixed_bundle_ids:
            continue
        paths = [resolution.get((pid, vertebra), []) for vertebra in ['T10', 'T11', 'T12']]
        if any(len(choice) != 1 or not choice[0].resolve().is_relative_to(data_dir) for choice in paths):
            continue
        fingerprint = tuple(checked_sha(choice[0]) for choice in paths)
        triplets[fingerprint].append(pid)
    quarantine, alias_rows = set(), []
    for fingerprints, ids in triplets.items():
        if len(ids) < 2:
            continue
        confirmed = set(ids) & clean_ids
        excluded = set(ids) - confirmed if len(confirmed) == 1 else set(ids)
        reason = 'provisional_duplicates_clean' if len(confirmed) == 1 else 'cross_id_duplicate_triplet_requires_review'
        quarantine.update(excluded)
        for pid in ids:
            alias_rows.append({'patient_id': pid, 'decision': 'excluded' if pid in excluded else 'retained_confirmed',
                               'reason': reason, 'triplet_digest': hashlib.sha256('|'.join(fingerprints).encode()).hexdigest()})
    write_csv(audit_dir / 'cross_id_aliases.private.csv', alias_rows,
              ['patient_id', 'decision', 'reason', 'triplet_digest'])
    alias_quarantine_count = len(quarantine)
    quarantine.update(mixed_bundle_ids)
    source_clean_count, source_candidate_count = len(clean), len(candidates)
    clean = clean[~clean.patient_id.isin(quarantine)].copy()
    candidates = candidates[~candidates.patient_id.isin(quarantine)].copy()
    pooled_labels = pd.concat([clean, candidates], ignore_index=True).sort_values('patient_id')
    pooled_file = audit_dir / 'pooled_label_candidates.private.csv'
    write_csv(pooled_file, pooled_labels)
    audit_config = deepcopy(config)
    audit_config['labels_file'] = str(pooled_file)
    audit_config['manifest'] = str(audit_dir / 'matched_pool.private.csv')
    common.write_json(audit_dir / 'matching_config.json', audit_config)

    original_index, original_sha = prep.index_arrays, prep.sha256
    try:
        prep.index_arrays = lambda root: resolution
        prep.sha256 = checked_sha
        audit_metadata = prep.prepare(audit_config, data_dir)
    finally:
        prep.index_arrays, prep.sha256 = original_index, original_sha
    matched = pd.read_csv(audit_config['manifest'], dtype={'patient_id': str}, keep_default_na=False)
    matched = matched.drop(columns=['split'])
    matched['label_source'] = matched.patient_id.map(pooled_labels.set_index('patient_id').label_source)
    clean_matches = matched[matched.patient_id.isin(set(clean.patient_id))].copy()
    extras = matched[matched.patient_id.isin(set(candidates.patient_id))].copy()
    clean_manifest = prep.freeze_splits(clean_matches.sort_values('patient_id').reset_index(drop=True), config['split'], 42)
    extras['split'] = 'train'
    all_manifest = pd.concat([clean_manifest, extras], ignore_index=True).sort_values(['split', 'patient_id']).reset_index(drop=True)
    if all_manifest.patient_id.duplicated().any():
        raise AssertionError('A patient occurs more than once in the expanded cohort.')
    clean_triplets = {tuple(row[column] for column in HASH_COLUMNS) for row in clean_manifest.to_dict('records')}
    if any(tuple(row[column] for column in HASH_COLUMNS) in clean_triplets for row in extras.to_dict('records')):
        raise AssertionError('An appended patient duplicates a confirmed input.')
    for split in ['val', 'test']:
        left = clean_manifest.loc[clean_manifest.split.eq(split), INPUT_COLUMNS].sort_values('patient_id').reset_index(drop=True)
        right = all_manifest.loc[all_manifest.split.eq(split), INPUT_COLUMNS].sort_values('patient_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
    paired_hash = holdout_hash(clean_manifest)
    if holdout_hash(all_manifest) != paired_hash:
        raise AssertionError('Holdout fingerprints differ.')

    arms, baselines = {}, {}
    for arm, frame in [('clean', clean_manifest), ('all_train', all_manifest)]:
        directory = output / arm
        directory.mkdir()
        labels_path, manifest_path = directory / 'labels.private.csv', directory / 'split.private.csv'
        labels = frame[['patient_id', 'label', 'class_name', 'label_source']].sort_values('patient_id')
        write_csv(labels_path, labels)
        write_csv(manifest_path, frame)
        arm_config = deepcopy(config)
        arm_config.update(labels_file=str(labels_path), manifest=str(manifest_path))
        common.write_json(directory / 'config.json', arm_config)
        metadata = deepcopy(audit_metadata)
        metadata.update(manifest_sha256=common.sha256(manifest_path), labels_sha256=common.sha256(labels_path),
                        patients=len(frame), seed=42, split_fractions=config['split'],
                        excluded_patients=(source_clean_count if arm == 'clean' else source_clean_count + source_candidate_count) - len(frame),
                        split_class_counts={split: class_counts(rows) for split, rows in frame.groupby('split')},
                        cohort=arm, paired_holdout_sha256=paired_hash,
                        split_policy='Confirmed patient split fixed once; provisional patients added only to training.',
                        value_summary_scope='Original matching pool audit; not a separate per-arm intensity estimate.',
                        appended_training_patients=len(extras) if arm == 'all_train' else 0)
        common.write_json(manifest_path.with_suffix('.json'), metadata)
        prep.verify_manifest(manifest_path, CLASSES, verify_files=False)
        arms[arm] = {'config': str(directory / 'config.json'), 'manifest': str(manifest_path),
                     'patients': len(frame), 'split_class_counts': metadata['split_class_counts']}
        baselines[arm] = validation_baselines(frame, metrics.summarize)
    common.write_json(output / 'validation_baselines.json', baselines)
    summary = {'protocol': 'paired_label_scope_v1', 'classes': CLASSES, 'input': config['input'], 'split_seed': 42,
               'source_clean_patients': source_clean_count, 'source_review_candidates': source_candidate_count,
               'clean_matched_patients': len(clean_manifest), 'appended_training_patients': len(extras),
               'review_label_exclusion_counts': dict(Counter(row['reason'] for row in label_exclusions)),
               'same_id_duplicate_file_decisions': dict(Counter(row['decision'] for row in duplicate_rows)),
               'cross_id_quarantined_patients': alias_quarantine_count,
               'mixed_incomplete_source_bundle_patients': len(mixed_bundle_ids), 'paired_holdout_sha256': paired_hash,
               'source_labels_sha256': {'clean': common.sha256(clean_file), 'review': common.sha256(review_file)},
               'matching_audit': str(audit_dir), 'arms': arms,
               'test_model_results_computed': False,
               'note': 'Input SHA audit and original package preparation performed once. Baselines use validation labels only.'}
    common.write_json(output / 'paired_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    existed_before = Path(args.output).exists()
    try:
        print(json.dumps(prepare_pair(args.project, args.data_dir, args.output), ensure_ascii=False, indent=2))
    except Exception as exc:
        output = Path(args.output).resolve()
        if not existed_before and output.is_dir() and not (output / 'paired_summary.json').exists():
            # Record failure in this new experiment only; never remove partial audit evidence.
            (output / 'preparation_failed.json').write_text(json.dumps({'error_type': type(exc).__name__,
                'message': str(exc)}, ensure_ascii=False, indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
