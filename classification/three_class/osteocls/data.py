from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .common import normalize_id
from .preprocessing import validate_array, transform_array


def raw_array(path, key='hu'):
    path = Path(path)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as bundle:
            if key not in bundle:
                raise ValueError('NPZ missing configured array key: ' + key)
            image = bundle[key].copy()
            if 'metadata_json' in bundle:
                metadata = json.loads(str(bundle['metadata_json'].item()))
                if metadata.get('status', 'valid') != 'valid':
                    raise ValueError('ROI metadata requires review.')
    elif path.suffix.lower() == '.npy':
        image = np.load(path, allow_pickle=False)
    else:
        raise ValueError('Expected NPY or NPZ input.')
    return validate_array(image)


def transform(path, spec):
    return transform_array(raw_array(path, spec.get('npz_key', 'hu')), spec)


def read_manifest(path, classes):
    import pandas as pd
    frame = pd.read_csv(path, dtype={'patient_id': str}, keep_default_na=False)
    required = {'patient_id', 'label', 'class_name', 'split', 'T10', 'T11', 'T12'}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError('Manifest is empty or missing required columns.')
    frame['patient_id'] = frame.patient_id.map(normalize_id)
    if frame.patient_id.eq('').any() or frame.patient_id.duplicated().any():
        raise ValueError('Manifest must contain exactly one row per patient.')
    for row in frame.itertuples():
        label = int(row.label)
        if label not in range(len(classes)) or classes[label] != row.class_name:
            raise ValueError('Manifest class name and label do not agree.')
    if set(frame.split) != {'train', 'val', 'test'}:
        raise ValueError('Manifest needs frozen train/val/test sets.')
    return frame


class VertebraDataset(Dataset):
    def __init__(self, frame, data_root, spec, augment=False):
        self.rows = frame.to_dict('records')
        self.root, self.spec, self.augment = Path(data_root).resolve(), spec, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images = []
        for vertebra in self.spec['vertebrae']:
            path = (self.root / row[vertebra]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError('Input path outside the configured data root.')
            images.append(transform(path, self.spec))
        image = torch.stack(images, dim=0)
        if self.augment:
            if np.random.random() < .5:
                image = image.flip(-1)
            if np.random.random() < .2:
                image = image + torch.randn_like(image) * .015
        return image, int(row['label']), row['patient_id']
