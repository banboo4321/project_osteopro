from pathlib import Path
import hashlib
import json
import math
import os
import re
import uuid

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_id(value):
    # Preserve leading zeroes and length. Numeric Excel cells may be integral floats.
    if value is None:
        return ''
    if isinstance(value, float):
        if not math.isfinite(value):
            return ''
        if not value.is_integer():
            return str(value)
        value = int(value)
    text = str(value).strip()
    return re.sub(r'^(\d+)\.0$', r'\1', text)


def load_config(path):
    config = read_json(path)
    if config['classes'] != ['正常', '骨量减少', '骨质疏松']:
        raise ValueError('Keep the explicit class order: normal / osteopenia / osteoporosis.')
    if config['input']['vertebrae'] != ['T10', 'T11', 'T12']:
        raise ValueError('Input order must be T10, T11, T12.')
    if config['input']['normalization'] not in ('per_patch_zscore', 'hu_window'):
        raise ValueError('Choose per_patch_zscore or hu_window explicitly.')
    shape = config['input']['shape_dhw']
    if len(shape) != 3 or any(not isinstance(v, int) or v < 8 for v in shape):
        raise ValueError('shape_dhw must contain three integer sizes >= 8.')
    ratios = config['split']
    if set(ratios) != {'train', 'val', 'test'} or any(v <= 0 for v in ratios.values()) or abs(sum(ratios.values()) - 1) > 1e-8:
        raise ValueError('Three positive split fractions must sum to one.')
    training = config['training']
    for field in ('batch_size', 'accumulation_steps', 'num_workers', 'epochs', 'patience'):
        if not isinstance(training[field], int) or training[field] < (0 if field == 'num_workers' else 1):
            raise ValueError('Invalid training option: ' + field)
    return config


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
