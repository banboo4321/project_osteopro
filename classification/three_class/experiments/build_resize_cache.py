"""Build an immutable float32 HU resize cache; no labels, clipping, or training.

The cache is numerically the resize already performed by osteocls.data.transform.
Source arrays and their archive/extraction provenance remain unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import uuid

import numpy as np
import torch
from torch.nn import functional as F

SOURCE_SHAPE = (96, 128, 128)
TARGET_SHAPE = (64, 96, 96)
DEFAULT_ROOT = Path('/root/autodl-tmp/classification_runs_20261214')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def inside(root, relative):
    relative = Path(relative)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError('Manifest path is outside its expected root.')
    return path


def build(root, project, expected_count=1484, cache_name='data_cache'):
    root, project = Path(root).resolve(), Path(project).resolve()
    source_root = root / 'data_extracted'
    extraction_path = root / 'extraction_manifest.json'
    extraction = json.loads(extraction_path.read_text(encoding='utf-8'))
    rows = extraction['files']
    if len(rows) != extraction['file_count'] or len(rows) != expected_count:
        raise ValueError('Unexpected extraction file count; confirm the input scope explicitly.')
    paths = [row['relative_path'] for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError('Repeated path in extraction manifest.')
    if Path(cache_name).name != cache_name or cache_name in ('.', '..'):
        raise ValueError('cache-name must be a directory name.')
    cache = root / cache_name
    marker = root / 'cache_manifest.json'
    if cache.exists() or marker.exists():
        raise FileExistsError('Existing cache or completion marker; preserve it and inspect before any new run.')
    required_bytes = len(rows) * int(np.prod(TARGET_SHAPE)) * 4
    if shutil.disk_usage(root).free < required_bytes + 2**30:
        raise RuntimeError('Insufficient disk for cache and one GiB reserve.')
    if not (project / 'osteocls' / 'data.py').is_file():
        raise FileNotFoundError('Expected project/osteocls/data.py for direct transform equivalence checks.')
    sys.path.insert(0, str(project))
    from osteocls.data import transform

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cache.mkdir(exist_ok=False)
    status_path = cache / '_cache_status.json'
    started = time.monotonic()
    record = []
    equivalence = []
    samples = {0, len(rows) // 2, len(rows) - 1}
    spec = {'shape_dhw': list(TARGET_SHAPE), 'normalization': 'hu_window',
            'hu_window': [-1000.0, 2000.0], 'npz_key': 'hu'}
    write_json(status_path, {'state': 'running', 'completed': 0, 'total': len(rows)})
    try:
        for index, item in enumerate(rows):
            source = inside(source_root, item['relative_path'])
            destination = inside(cache, item['relative_path'])
            if source.stat().st_size != item['bytes'] or sha256(source) != item['sha256']:
                raise ValueError('Source changed since extraction.')
            image = np.load(source, allow_pickle=False)
            if image.dtype != np.dtype('float32') or image.shape != SOURCE_SHAPE:
                raise ValueError('Expected original float32 96x128x128 HU arrays.')
            if not np.isfinite(image).all() or float(image.std()) < 1e-6:
                raise ValueError('Source is non-finite or constant.')
            with torch.no_grad():
                tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None]
                resized = F.interpolate(tensor, size=TARGET_SHAPE, mode='trilinear', align_corners=False)[0, 0]
                array = np.ascontiguousarray(resized.numpy(), dtype=np.float32)
            if array.shape != TARGET_SHAPE or not np.isfinite(array).all():
                raise ValueError('Invalid resized HU array.')
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.partial')
            with temporary.open('xb') as output:
                np.save(output, array, allow_pickle=False)
            os.replace(temporary, destination)
            target_hash = sha256(destination)
            record.append({'relative_path': item['relative_path'], 'source_sha256': item['sha256'],
                           'source_bytes': item['bytes'], 'source_shape_dhw': list(SOURCE_SHAPE),
                           'cache_sha256': target_hash, 'cache_bytes': destination.stat().st_size,
                           'cache_shape_dhw': list(TARGET_SHAPE), 'dtype': 'float32',
                           'source_value_summary': {'minimum': float(image.min()), 'maximum': float(image.max()),
                                                    'mean': float(image.mean()), 'std': float(image.std())}})
            if index in samples:
                raw_input = transform(source, spec)
                cached_input = transform(destination, spec)
                maximum_error = float((raw_input - cached_input).abs().max())
                exact = bool(torch.equal(raw_input, cached_input))
                if not torch.allclose(raw_input, cached_input, rtol=0, atol=1e-7):
                    raise ValueError('Cached transform differs from the original resize/normalization.')
                equivalence.append({'index': index, 'maximum_absolute_error': maximum_error,
                                    'exact_equal': exact, 'source_sha256': item['sha256']})
            if (index + 1) % 100 == 0 or index + 1 == len(rows):
                status = {'state': 'running', 'completed': index + 1, 'total': len(rows),
                          'seconds': round(time.monotonic() - started, 2)}
                write_json(status_path, status)
                print(json.dumps(status), flush=True)
            del image, array, tensor, resized
        manifest = {'format_version': 1, 'state': 'complete', 'extraction_manifest_sha256': sha256(extraction_path),
                    'source_root': str(source_root), 'cache_root': str(cache), 'file_count': len(record),
                    'source_shape_dhw': list(SOURCE_SHAPE), 'cache_shape_dhw': list(TARGET_SHAPE),
                    'dtype': 'float32', 'stored_values': 'HU, unchanged intensity scale; no clipping or normalization',
                    'resize': {'mode': 'trilinear', 'align_corners': False, 'torch_threads': 4},
                    'seconds': round(time.monotonic() - started, 2), 'equivalence_checks': equivalence,
                    'files': record}
        write_json(marker, manifest)
        write_json(status_path, {'state': 'complete', 'completed': len(record), 'manifest': str(marker)})
        print('CACHE_COMPLETE ' + json.dumps({'files': len(record), 'seconds': manifest['seconds'],
                                             'equivalence_checks': equivalence}), flush=True)
        return manifest
    except BaseException as error:
        write_json(status_path, {'state': 'failed', 'completed': len(record), 'total': len(rows),
                                 'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--project', type=Path, default=Path('/root/autodl-tmp/osteopro_cls3_server'))
    parser.add_argument('--expected-count', type=int, default=1484)
    parser.add_argument('--cache-name', default='data_cache')
    args = parser.parse_args()
    try:
        build(args.root, args.project, args.expected_count, args.cache_name)
    except BaseException:
        traceback.print_exc()
        raise SystemExit(1)
