"""Patient-scoped features, deterministic views, and immutable input contracts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def read_csv(path):
    return pd.read_csv(path, dtype={'patient_id': str, 'mask_bits': str}, float_precision='round_trip')


def metric(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y, p = np.asarray(y, float), np.asarray(p, float)
    slope, intercept = np.polyfit(p, y, 1)
    return dict(n=len(y), mae=float(mean_absolute_error(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))), r2=float(r2_score(y, p)),
                bias=float(np.mean(p-y)), calibration_slope=float(slope), calibration_intercept=float(intercept))


def views(pid, levels, seed):
    levels = sorted(map(int, levels)); n = len(levels)
    assert 3 <= n <= 7
    rng = np.random.default_rng(seed + int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16))
    proposals = [levels]
    if n > 3:
        proposals += [sorted(rng.choice(levels, k, replace=False).tolist())
                      for k in (3, (n+3)//2, n-1)]
        proposals += [levels[:3], levels[-3:]]
    result, seen = [], set()
    for i, subset in enumerate(proposals):
        bits = ''.join('1' if k in subset else '0' for k in range(6, 13))
        if bits in seen:
            continue
        seen.add(bits)
        result.append(dict(patient_id=pid, view='natural' if i == 0 else 'subset',
                           mask_bits=bits, n_retained=len(subset)))
    assert result[0]['view'] == 'natural' and len(result) <= 6
    return result


def patient_weights(index):
    weights = np.empty(len(index), dtype=float)
    for _, indices in index.groupby('patient_id', sort=False).indices.items():
        rows = index.iloc[indices]
        natural = rows.view.eq('natural').to_numpy()
        assert natural.sum() == 1
        w = np.full(len(indices), .5/(len(indices)-1)) if len(indices) > 1 else np.ones(1)
        w[natural] = .5 if len(indices) > 1 else 1.
        weights[indices] = w
    sums = pd.DataFrame({'id': index.patient_id, 'weight': weights}).groupby('id').weight.sum()
    assert np.allclose(sums, 1., atol=1e-15, rtol=0.)
    return weights


class RadiomicTable:
    def __init__(self, path):
        f = read_csv(path)
        assert len(f) == 2103 and not f.duplicated(['patient_id', 'level']).any()
        self.columns = sorted(c for c in f if c.startswith(('body__original_', 'whole__original_', 'internal_hu__')))
        assert len(self.columns) == 222 and not any(c.startswith('qc__') for c in self.columns)
        self.values = {}
        for pid, group in f.groupby('patient_id', sort=True):
            x = group.set_index('level')[self.columns].sort_index()
            assert np.isfinite(x.to_numpy()).all()
            self.values[pid] = x
        assert len(self.values) == 330

    def index(self, pids, seed):
        return pd.DataFrame([r for pid in pids for r in views(pid, self.values[pid].index, seed)])

    def transform(self, index, family):
        records = []
        for r in index.itertuples(index=False):
            levels = [i+6 for i, b in enumerate(r.mask_bits) if b == '1']
            x = self.values[r.patient_id].loc[levels].to_numpy(dtype=float)
            assert len(levels) >= 3
            flags = np.array([float(i in levels) for i in range(6, 13)])
            if family == 'wide':
                slots = np.full((7, len(self.columns)), np.nan)
                slots[np.array(levels)-6] = x
                record = np.r_[slots.ravel(), flags]
            elif family == 'set':
                centered = np.asarray(levels, float) - np.mean(levels)
                slope = centered @ x / (centered @ centered)
                record = np.r_[x.mean(0), x.std(0), slope, flags, len(levels), np.mean(levels)]
            else:
                raise ValueError(family)
            records.append(record)
        if family == 'wide':
            columns = [f'T{k}::{c}' for k in range(6, 13) for c in self.columns]
        else:
            columns = [f'{stat}::{c}' for stat in ('mean', 'std', 'slope') for c in self.columns]
        columns += [f'present_T{k}' for k in range(6, 13)]
        if family == 'set':
            columns += ['n_available', 'mean_level']
        values = np.stack(records)
        assert values.shape == (len(index), len(columns))
        return values, columns


def source_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.yaml', '.md')}


def integrity(stats):
    rows = []
    for r in stats.itertuples(index=False):
        digest = sha(r.path)
        assert digest == r.sha256, (r.patient_id, r.level, 'image hash changed')
        rows.append({'patient_id': r.patient_id, 'level': r.level, 'sha256': digest})
    assert len(rows) == 2103
    return rows
