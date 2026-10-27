"""Read per-case data independently of any clinical/training labels."""
from pathlib import Path
import json
import numpy as np
from .common import TARGETS

def select_positions(spec):
    if isinstance(spec, (list, tuple)):
        result = list(spec)
    elif '-' in spec:
        a, b = spec.split('-', 1)
        result = TARGETS[TARGETS.index(a):TARGETS.index(b) + 1]
    else:
        result = [spec]
    if not result or any(x not in TARGETS for x in result):
        raise ValueError('INVALID_VERTEBRA_RANGE')
    return result

def read_case(case_dir, positions='T1-L5', window_hu=(-1000., 2000.), normalize=True, allow_partial=False):
    directory = Path(case_dir) / 'roi'
    manifest = json.loads((directory / 'vertebrae.json').read_text(encoding='utf-8'))
    index = {row['vertebra']: row for row in manifest}
    image, masks, names, valid, present, statuses, metadata = [], [], [], [], [], [], []
    lo, hi = map(float, window_hu)
    if hi <= lo:
        raise ValueError('INVALID_FIXED_HU_WINDOW')
    for name in select_positions(positions):
        row = index.get(name, {'status':'not_requested','roi_file':''})
        names.append(name)
        statuses.append(row['status'])
        valid.append(row['status'] == 'valid' or (allow_partial and row['status'] == 'partial_truncation'))
        exists = bool(row['roi_file'])
        present.append(exists)
        if not exists:
            # None explicitly indicates missing data: never imitate a neighboring ROI.
            image.append(None)
            masks.append(None)
            metadata.append({'status': row['status']})
            continue
        with np.load(directory / row['roi_file'], allow_pickle=False) as b:
            hu = b['hu'].astype(np.float32)
            image.append(((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32) if normalize else hu)
            masks.append({k: b[k].copy() for k in ['whole_mask', 'body_mask', 'internal_proxy_mask']})
            metadata.append(json.loads(str(b['metadata_json'])))
    return {'images': image, 'masks': masks, 'positions': names, 'validity': np.array(valid, dtype=bool), 'present': np.array(present, dtype=bool), 'statuses': statuses, 'metadata': metadata}
