"""Inner-training-only label density weights, bounded with population mean one."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def fit_density(training, settings):
    ids = training.patient_id.astype(str).tolist()
    y = training.target.to_numpy(dtype=np.float64)
    assert len(y) >= 2 and len(set(ids)) == len(ids) and np.isfinite(y).all()
    std = float(y.std(ddof=1))
    iqr_scale = float(np.subtract(*np.percentile(y, [75, 25]))/1.34)
    robust_scale = min(std, iqr_scale) if iqr_scale > 0 else std
    bandwidth = max(settings['minimum_bandwidth'], .9*robust_scale*len(y)**(-.2))
    distances = (y[:, None]-y[None, :])/bandwidth
    density = np.exp(-.5*distances**2).mean(axis=1)/(bandwidth*np.sqrt(2*np.pi))
    raw = (np.median(density)/np.maximum(density, 1e-12))**settings['inverse_power']
    lower, upper = settings['minimum_weight'], settings['maximum_weight']
    assert 0 < lower < 1 < upper
    a, b = 0., max(1., float(upper/raw.min()))
    for _ in range(100):
        middle = (a+b)/2
        if np.clip(middle*raw, lower, upper).mean() < 1:
            a = middle
        else:
            b = middle
    weights = np.clip((a+b)/2*raw, lower, upper)
    assert abs(float(weights.mean())-1) < 1e-12
    assert np.isfinite(weights).all() and weights.min() >= lower and weights.max() <= upper
    return {'training_ids': sorted(ids), 'n_training_patients': len(ids),
            'bandwidth_g_cm2': bandwidth, 'settings': dict(settings),
            'fitted_on': 'this fold inner-training target labels only',
            'patient_weights': {pid: float(w) for pid, w in zip(ids, weights)},
            'training_targets': {pid: float(v) for pid, v in zip(ids, y)},
            'training_densities': {pid: float(v) for pid, v in zip(ids, density)},
            'weight_mean': float(weights.mean()), 'weight_min': float(weights.min()),
            'weight_max': float(weights.max()), 'inner_validation_or_outer_labels_used': False}


@lru_cache(maxsize=10)
def load_state(path, expected_hash):
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected_hash, 'Density state changed'
    return json.loads(data)


def patient_weights(patient_ids, config, device):
    state = load_state(config['training']['density_state_path'],
                       config['training']['density_state_sha256'])
    values = [state['patient_weights'][pid] for pid in patient_ids]
    return torch.tensor(values, device=device, dtype=torch.float32)
