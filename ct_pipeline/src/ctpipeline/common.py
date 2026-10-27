from pathlib import Path
from datetime import datetime, timezone
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
TARGETS = [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 6)]
STATUSES = ['valid', 'partial_truncation', 'segmentation_failed', 'confirmed_not_covered', 'missing_unknown', 'review_required']

def target_names(cfg):
    names = cfg.data.get('target_vertebrae', TARGETS)
    if not isinstance(names, list) or not names or names != [n for n in TARGETS if n in names]:
        raise ValueError('INVALID_TARGET_VERTEBRAE')
    return names

def stamp():
    return datetime.now(timezone.utc).isoformat()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    os.replace(tmp, path)

def versions():
    result = {}
    for name in ['TotalSegmentator', 'torch', 'torchvision', 'nnunetv2', 'numpy', 'scipy', 'SimpleITK', 'pydicom', 'nibabel', 'matplotlib']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not_installed'
    return result

class Config:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text(encoding='utf-8-sig'))
        self.targets = target_names(self)
        if not self.data.get('enabled'):
            raise ValueError('CONFIG_DISABLED: full processing awaits the full-data information sheet')
        self.input = (self.path.parent / self.data['input_dir']).resolve()
        self.output = (self.path.parent / self.data['output_dir']).resolve()
        if self.output == self.input or self.input in self.output.parents:
            raise ValueError('OUTPUT_MUST_NOT_BE_INSIDE_INPUT')
        if self.data['scope'] == 'three_case_test' and self.input != ROOT / '测试数据':
            raise ValueError('TEST_SCOPE_INPUT_MISMATCH')
        if self.data['segmentation']['fast'] or self.data['segmentation']['fastest']:
            raise ValueError('LOW_RESOLUTION_SEGMENTATION_NOT_AUTHORIZED')
        if self.data['segmentation']['device'] != 'cpu' or self.data['segmentation']['case_parallelism'] != 1:
            raise ValueError('THIS_CONFIGURATION_REQUIRES_SEQUENTIAL_CPU')
        if self.data['roi']['orientation'] != 'RAS':
            raise ValueError('ROI_ORIENTATION_MUST_BE_RAS')
        self.config_hash = digest(self.data)
        code = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / 'src').rglob('*.py'))}
        self.fingerprint = digest({'config': self.data, 'code': code, 'versions': versions()})
        self.run = self.output / ('run_' + self.fingerprint[:16])

    def snapshot(self):
        self.run.mkdir(parents=True, exist_ok=True)
        atomic_json(self.run / 'configuration.json', {'config': self.data, 'config_hash': self.config_hash, 'run_fingerprint': self.fingerprint, 'versions': versions(), 'created_utc': stamp()})

def stage_valid(path, key):
    path = Path(path)
    marker = path / 'complete.json'
    if not marker.exists():
        return False
    try:
        m = json.loads(marker.read_text(encoding='utf-8'))
        return m['key'] == key and bool(m['artifacts']) and all((path / p).is_file() and file_hash(path / p) == h for p, h in m['artifacts'].items())
    except (OSError, ValueError, KeyError):
        return False

@contextlib.contextmanager
def stage(path, key):
    """Publish a whole stage atomically; preserve previous/incomplete results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if stage_valid(path, key):
        yield None
        return
    lock = path.parent / ('.' + path.name + '.lock')
    if lock.exists():
        import psutil
        try:
            pid = int(lock.read_text())
        except (ValueError,OSError):
            raise ValueError('INVALID_STAGE_LOCK_REQUIRES_REVIEW')
        if psutil.pid_exists(pid):
            raise ValueError('STAGE_ALREADY_RUNNING')
        # Preserve stale lock as an audit record before reclaiming a crashed stage.
        lock.rename(lock.with_name(lock.name + '.stale_' + uuid.uuid4().hex[:8]))
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    work = path.parent / ('.' + path.name + '.working_' + uuid.uuid4().hex)
    work.mkdir()
    start = time.monotonic()
    try:
        yield work
        artifacts = {str(p.relative_to(work)): file_hash(p) for p in work.rglob('*') if p.is_file()}
        atomic_json(work / 'complete.json', {'key': key, 'completed_utc': stamp(), 'seconds': time.monotonic() - start, 'artifacts': artifacts})
        if path.exists():
            path.rename(path.with_name(path.name + '.superseded_' + uuid.uuid4().hex[:8]))
        work.rename(path)
    except BaseException as exc:
        # Never include exception text: libraries may embed identifying input paths.
        atomic_json(work / 'failure.json', {'exception_type': type(exc).__name__, 'utc': stamp(), 'seconds': time.monotonic() - start})
        raise
    finally:
        lock.unlink(missing_ok=True)

def geometry(image):
    import numpy as np
    size = np.asarray(image.GetSize())
    spacing = np.asarray(image.GetSpacing())
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    origin = np.asarray(image.GetOrigin())
    lps = np.eye(4)
    lps[:3, :3] = direction @ np.diag(spacing)
    lps[:3, 3] = origin
    ras = np.diag([-1, -1, 1, 1]) @ lps
    corners = [image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in idx)) for idx in __import__('itertools').product(*[(-0.5, float(n)-0.5) for n in size])]
    return {'size_xyz': size.tolist(), 'spacing_xyz_mm': spacing.tolist(), 'origin_lps_mm': origin.tolist(), 'direction_lps': direction.tolist(), 'index_xyz_to_lps': lps.tolist(), 'index_xyz_to_ras': ras.tolist(), 'physical_corners_lps_mm': [list(x) for x in corners], 'extent_xyz_mm': (size * spacing).tolist()}

def same_grid(a, b, atol=1e-4):
    import numpy as np
    return a.GetSize() == b.GetSize() and all(np.allclose(x, y, atol=atol, rtol=0) for x, y in [(a.GetSpacing(), b.GetSpacing()), (a.GetOrigin(), b.GetOrigin()), (a.GetDirection(), b.GetDirection())])
