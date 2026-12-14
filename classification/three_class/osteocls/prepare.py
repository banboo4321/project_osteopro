from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .common import load_config, normalize_id, project_path, read_json, sha256, write_json
from .data import raw_array

TOKEN = re.compile(r'(?:^|[_\-.])(T10|T11|T12)(?=[_\-.]|$)', re.I)
SKIP_FOLDERS = {'review', 'local_review', '待复核', '待人工复核', '__pycache__', '.git', '.venv'}


def index_arrays(root):
    entries = defaultdict(list)
    for current, directories, files in os.walk(root):
        directories[:] = sorted(d for d in directories if d not in SKIP_FOLDERS and not d.startswith('.'))
        for filename in sorted(files):
            path = Path(current) / filename
            if path.suffix.lower() not in ('.npy', '.npz'):
                continue
            matches = list(TOKEN.finditer(path.stem))
            if len(matches) != 1:
                continue
            match = matches[0]
            vertebra = match.group(1).upper()
            prefix = path.stem[:match.start(1)].rstrip('_-.')
            pid = normalize_id(prefix or path.parent.name)
            entries[(pid, vertebra)].append(path)
    return entries


def freeze_splits(frame, ratios, seed):
    if frame.label.value_counts().min() < 3:
        raise ValueError('Each class needs >= 3 distinct patients for train/val/test.')
    try:
        development, test = train_test_split(frame.index.to_numpy(), test_size=ratios['test'],
                                             random_state=seed, stratify=frame.label)
        train, val = train_test_split(development, test_size=ratios['val'] / (1 - ratios['test']),
                                     random_state=seed + 1, stratify=frame.loc[development, 'label'])
    except ValueError as exc:
        raise ValueError('Class counts are too small for the requested stratified split.') from exc
    result = frame.copy()
    for name, indexes in [('train', train), ('val', val), ('test', test)]:
        result.loc[indexes, 'split'] = name
        if set(result.loc[indexes, 'label']) != {0, 1, 2}:
            raise ValueError('Each split needs all three classes; adjust data or split fractions.')
    return result.sort_values(['split', 'patient_id']).reset_index(drop=True)


def prepare(config, data_dir, output=None):
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise ValueError('Processed data directory does not exist.')
    manifest_path = Path(output or project_path(config['manifest'])).resolve()
    metadata_path = manifest_path.with_suffix('.json')
    labels_path = project_path(config['labels_file'])
    frame = pd.read_csv(labels_path, dtype={'patient_id': str}, keep_default_na=False)
    if not {'patient_id', 'label', 'class_name'}.issubset(frame.columns):
        raise ValueError('Labels need patient_id, label, class_name columns.')
    frame.patient_id = frame.patient_id.map(normalize_id)
    if frame.patient_id.duplicated().any() or frame.patient_id.eq('').any():
        raise ValueError('Resolve duplicate or blank patient IDs before preparing a split.')
    for row in frame.itertuples():
        if int(row.label) not in range(3) or config['classes'][int(row.label)] != row.class_name:
            raise ValueError('Unexpected class in the label CSV.')
    if manifest_path.exists() or metadata_path.exists():
        raise FileExistsError('A frozen split already exists. Keep it; choose a new manifest path for a new experiment.')
    entries = index_arrays(root)
    matched, rejected = [], []
    shape_counts = Counter()
    intensity = []
    for row in frame.itertuples():
        item = {'patient_id': row.patient_id, 'label': int(row.label), 'class_name': row.class_name}
        reasons = []
        for vertebra in config['input']['vertebrae']:
            choices = entries.get((row.patient_id, vertebra), [])
            if len(choices) != 1:
                reasons.append(vertebra + ('_missing' if not choices else '_duplicate_files'))
                continue
            path = choices[0]
            try:
                if not path.resolve().is_relative_to(root):
                    raise ValueError('File points outside the data directory.')
                image = raw_array(path, config['input'].get('npz_key', 'hu'))
                shape_counts['x'.join(map(str, image.shape))] += 1
                intensity.append([float(image.min()), float(image.max()), float(image.mean()), float(image.std())])
                item[vertebra] = path.relative_to(root).as_posix()
                item[vertebra + '_sha256'] = sha256(path)
            except (ValueError, OSError, EOFError, KeyError) as exc:
                reasons.append(vertebra + '_invalid_' + type(exc).__name__)
        if reasons:
            rejected.append({'patient_id': row.patient_id, 'class_name': row.class_name, 'reason': ';'.join(reasons)})
        else:
            matched.append(item)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected, columns=['patient_id', 'class_name', 'reason']).to_csv(manifest_path.parent / 'unmatched_or_invalid.csv', index=False, encoding='utf-8-sig')
    if not matched or set(item['label'] for item in matched) != {0, 1, 2}:
        raise ValueError('Matched input does not contain all three classes. Check the unmatched report and exact patient IDs.')
    matched_frame = pd.DataFrame(matched).sort_values('patient_id').reset_index(drop=True)
    duplicate_inputs = matched_frame.duplicated(['T10_sha256', 'T11_sha256', 'T12_sha256'], keep=False)
    if duplicate_inputs.any():
        matched_frame.loc[duplicate_inputs].to_csv(manifest_path.parent / 'duplicate_inputs.private.csv', index=False, encoding='utf-8-sig')
        raise ValueError('Identical three-vertebra inputs occur under different patient IDs; resolve them before splitting.')
    result = freeze_splits(matched_frame, config['split'], config['seed'])
    result.to_csv(manifest_path, index=False, encoding='utf-8-sig')
    summary = {'data_root': str(root), 'manifest_sha256': sha256(manifest_path),
               'labels_sha256': sha256(labels_path), 'input': config['input'], 'classes': config['classes'],
               'seed': config['seed'], 'split_fractions': config['split'], 'patients': len(result),
               'excluded_patients': len(rejected), 'shape_counts': dict(shape_counts),
               'split_class_counts': {name: dict(Counter(rows.class_name)) for name, rows in result.groupby('split')},
               'value_summary': {'minimum': min(x[0] for x in intensity), 'maximum': max(x[1] for x in intensity),
                                 'median_array_mean': float(np.median([x[2] for x in intensity])),
                                 'median_array_std': float(np.median([x[3] for x in intensity]))}}
    write_json(metadata_path, summary)
    return summary


def verify_manifest(path, classes, verify_files=True):
    from .data import read_manifest
    path = Path(path)
    metadata = read_json(path.with_suffix('.json'))
    if sha256(path) != metadata['manifest_sha256'] or metadata['classes'] != classes:
        raise ValueError('Frozen manifest or class order has changed.')
    frame = read_manifest(path, classes)
    if verify_files:
        root = Path(metadata['data_root']).resolve()
        for row in frame.to_dict('records'):
            for vertebra in ['T10', 'T11', 'T12']:
                file = (root / row[vertebra]).resolve()
                if not file.is_relative_to(root) or sha256(file) != row[vertebra + '_sha256']:
                    raise ValueError('Processed array changed after splitting; preserve or rebuild the experiment explicitly.')
    return frame, metadata


def main():
    parser = argparse.ArgumentParser(description='Match complete T10-T12 inputs and freeze patient-level splits.')
    parser.add_argument('--config', default='configs/train_3080ti.json')
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    print(json.dumps(prepare(load_config(args.config), args.data_dir, args.output), ensure_ascii=False, indent=2))
