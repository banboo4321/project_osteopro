"""Read completed test ROIs; publish an atomic NPY-only upload directory.

No DICOM scanning, segmentation, normalization or modification of source results.
The separate local manifest retains spatial metadata and all missing/QC states.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
import uuid

import numpy as np

TARGETS = [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 6)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked_child(parent, relative):
    result = (parent / relative).resolve()
    if not result.is_relative_to(parent.resolve()) or result == parent.resolve():
        raise ValueError('PATH_OUTSIDE_EXPECTED_DIRECTORY')
    return result


def validate_hu(hu, metadata, row, settings, fingerprint):
    if hu.dtype != np.dtype('float32') or hu.shape != tuple(settings['shape_dhw']):
        raise ValueError('ROI_DTYPE_OR_SHAPE_MISMATCH')
    if not np.isfinite(hu).all():
        raise ValueError('ROI_NONFINITE_HU')
    if metadata['run_fingerprint'] != fingerprint:
        raise ValueError('ROI_SOURCE_VERSION_MISMATCH')
    if metadata['status'] != row['status'] or metadata['vertebra'] != row['vertebra'] or metadata['case_id'] != row['case_id']:
        raise ValueError('ROI_METADATA_MISMATCH')
    grid = metadata['grid']
    if metadata['axis_order'] != 'DHW' or not np.allclose(grid['spacing_xyz_mm'], settings['spacing_xyz_mm']):
        raise ValueError('ROI_GRID_MISMATCH')
    if not np.allclose(grid['direction_lps'], np.diag([-1., -1., 1.])):
        raise ValueError('ROI_NOT_RAS')
    if grid['size_xyz'] != list(settings['shape_dhw'][::-1]):
        raise ValueError('ROI_GRID_SIZE_MISMATCH')
    if row['status'] == 'valid' and (not row['validity'] or row['issues']):
        raise ValueError('VALID_STATUS_HAS_QC_ISSUES')


def save_verified(path, hu):
    # An exclusive new file inside an unpublished staging folder; no overwrite.
    with Path(path).open('xb') as handle:
        np.save(handle, np.ascontiguousarray(hu), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    saved = np.load(path, mmap_mode='r', allow_pickle=False)
    if saved.dtype != hu.dtype or saved.shape != hu.shape or not np.array_equal(saved, hu):
        raise ValueError('NPY_ROUNDTRIP_CHANGED_HU')
    del saved
    return {'sha256': sha256(path), 'bytes': Path(path).stat().st_size}


def verified_resume(destination, export_key, sources):
    manifest = read_json(destination / '本地空间信息与质控.json')
    if manifest['export_key'] != export_key or manifest['source_hashes'] != sources:
        raise ValueError('EXISTING_EXPORT_VERSION_CHANGED_USE_A_NEW_OUTPUT_BUNDLE')
    expected = set()
    for row in manifest['vertebrae']:
        if row.get('export_file'):
            path = checked_child(destination, row['export_file'])
            if not path.is_file() or sha256(path) != row['sha256']:
                raise ValueError('EXISTING_EXPORT_DAMAGED_USE_A_NEW_OUTPUT_BUNDLE')
            expected.add(path)
    actual = set(destination.rglob('*.npy'))
    if actual != expected:
        raise ValueError('UNEXPECTED_NPY_IN_EXPORT_BUNDLE')
    for name in manifest['output_subdirectories']:
        if any(p.suffix != '.npy' or not p.is_file() for p in (destination / name).iterdir()):
            raise ValueError('UPLOAD_DIRECTORY_CONTAINS_EXTRA_CONTENT')
    return manifest


def export(config_path):
    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    settings = read_json(config_path)
    if settings['dtype'] != 'float32' or settings['filename_template'] != '{id}_{vertebra}_patch.npy':
        raise ValueError('UNSUPPORTED_EXPORT_FORMAT')
    if settings['upload_statuses'] != ['valid']:
        raise ValueError('ONLY_TECHNICALLY_VALID_ROIS_AUTHORIZED_FOR_UPLOAD')
    if set(settings['upload_statuses']) & set(settings['review_statuses']):
        raise ValueError('OVERLAPPING_EXPORT_STATUS_GROUPS')
    pointer_path = (config_path.parent / settings['source_pointer']).resolve()
    pointer = read_json(pointer_path)
    fingerprint = settings['required_run_fingerprint']
    if pointer['run_fingerprint'] != fingerprint:
        raise ValueError('CURRENT_RUN_CHANGED_REVIEW_EXPORT_CONFIGURATION')
    run = checked_child(pointer_path.parent, pointer['current_run'])
    inventory = read_json(run / 'inventory.json')
    private = read_json(run / 'source_manifest.private.json')
    destination = (config_path.parent / settings['output_bundle']).resolve()
    project = Path(__file__).resolve().parents[1]
    if not destination.is_relative_to(project) or destination == project or destination.is_relative_to(run) or destination == project / '测试数据' or (project / '测试数据') in destination.parents:
        raise ValueError('OUTPUT_MUST_BE_A_SEPARATE_PROJECT_SUBDIRECTORY')
    selection = inventory['selection']
    if len(selection) != settings['required_case_count']:
        raise ValueError('EXPECTED_TEST_CASE_COUNT_MISMATCH')
    sources = {str(p.relative_to(run)): sha256(p) for p in [run / 'inventory.json', run / 'source_manifest.private.json', run / 'configuration.json']}
    case_inputs = []
    used_ids = set()
    for case_id, series_id in selection.items():
        record = private['series'][series_id]
        if record['case_id'] != case_id:
            raise ValueError('SELECTED_SERIES_CASE_MISMATCH')
        ids = {PurePosixPath(p.replace('\\', '/')).parts[0] for p in record['files']}
        if len(ids) != 1:
            raise ValueError('AMBIGUOUS_ORIGINAL_FOLDER_ID')
        original_id = ids.pop()
        if not re.fullmatch(r'[0-9]+', original_id) or original_id in used_ids:
            raise ValueError('UNSAFE_OR_DUPLICATED_ORIGINAL_ID')
        used_ids.add(original_id)
        roi_dir = run / 'cases' / case_id / 'roi'
        marker = read_json(roi_dir / 'complete.json')
        if not marker.get('artifacts') or 'vertebrae.json' not in marker['artifacts']:
            raise ValueError('ROI_STAGE_NOT_CONFIRMED_COMPLETE')
        # Verify the previously confirmed completed ROI stage before using it.
        for relative, expected in marker['artifacts'].items():
            source = checked_child(roi_dir, relative)
            actual = sha256(source)
            if actual != expected:
                raise ValueError('COMPLETED_ROI_STAGE_CHANGED')
            sources[str(source.relative_to(run))] = actual
        sources[str((roi_dir / 'complete.json').relative_to(run))] = sha256(roi_dir / 'complete.json')
        rows = read_json(roi_dir / 'vertebrae.json')
        if [r['vertebra'] for r in rows] != TARGETS:
            raise ValueError('TARGET_STATUS_TABLE_MISMATCH')
        case_inputs.append((case_id, original_id, roi_dir, rows))
    export_key = hashlib.sha256(json.dumps({'settings': settings, 'script_hash': sha256(__file__), 'sources': sources}, sort_keys=True).encode()).hexdigest()
    if destination.exists():
        manifest = verified_resume(destination, export_key, sources)
        print(json.dumps({'state': 'verified_existing_export_skipped', 'summary': manifest['summary']}, ensure_ascii=False))
        return manifest
    staging = destination.with_name('.' + destination.name + '.working_' + uuid.uuid4().hex[:12])
    staging.mkdir(parents=True, exist_ok=False)
    upload = checked_child(staging, settings['upload_subdirectory'])
    review = checked_child(staging, settings['review_subdirectory'])
    if upload == review:
        raise ValueError('UPLOAD_AND_REVIEW_DIRECTORIES_MUST_DIFFER')
    upload.mkdir()
    review.mkdir()
    records = []
    case_counts = {}
    for case_id, original_id, roi_dir, rows in case_inputs:
        counts = Counter()
        for row in rows:
            result = dict(row, original_folder_id=original_id)
            if not row['roi_file']:
                result['export_state'] = 'skipped_no_reliable_body_center'
                records.append(result)
                counts['skipped'] += 1
                continue
            if row['status'] in settings['upload_statuses']:
                target, state = upload, 'upload'
            elif row['status'] in settings['review_statuses']:
                target, state = review, 'local_review_only'
            else:
                raise ValueError('UNEXPECTED_ROI_STATUS_WITH_IMAGE')
            source = checked_child(roi_dir, row['roi_file'])
            if str(source.relative_to(run)) not in sources:
                raise ValueError('ROI_NOT_IN_CONFIRMED_STAGE')
            with np.load(source, allow_pickle=False) as bundle:
                hu = bundle['hu']
                metadata = json.loads(bundle['metadata_json'].item())
            validate_hu(hu, metadata, row, settings, fingerprint)
            name = settings['filename_template'].format(id=original_id, vertebra=row['vertebra'])
            output = target / name
            information = save_verified(output, hu)
            result.update(information, export_state=state, export_file=str(output.relative_to(staging)), source_roi=str(source.relative_to(run)), metadata=metadata, hu_min=float(hu.min()), hu_max=float(hu.max()))
            records.append(result)
            counts[state] += 1
        case_counts[case_id] = dict(counts)
        print(json.dumps({'case': case_id, 'counts': dict(counts)}, ensure_ascii=False))
    # Calculate the exact NPY header for the configured full shape without a second image.
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'descr': np.dtype('float32').str, 'fortran_order': False, 'shape': tuple(settings['shape_dhw'])})
    per_file_bytes = header.tell() + int(np.prod(settings['shape_dhw'])) * 4
    planned = per_file_bytes * settings['planning_case_count'] * settings['planning_vertebrae_per_case']
    upload_bytes = sum(r.get('bytes', 0) for r in records if r['export_state'] == 'upload')
    if max(upload_bytes, planned) > settings['upload_limit_decimal_gb'] * 1e9:
        raise ValueError('UPLOAD_STORAGE_BUDGET_EXCEEDED')
    counts = Counter(r['export_state'] for r in records)
    summary = {'counts': dict(counts), 'upload_bytes': upload_bytes, 'upload_mib': upload_bytes / 2**20, 'per_file_bytes': per_file_bytes, 'planning_max_bytes': planned, 'planning_max_decimal_gb': planned / 1e9, 'planning_max_gib': planned / 2**30, 'limit_decimal_gb': settings['upload_limit_decimal_gb'], 'shape_dhw': settings['shape_dhw'], 'dtype': 'float32', 'spacing_xyz_mm': settings['spacing_xyz_mm'], 'hu_roundtrip_exact': True}
    manifest = {'export_key': export_key, 'completed_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.perf_counter() - started, 'source_run': str(run), 'source_run_fingerprint': fingerprint, 'source_hashes': sources, 'settings': settings, 'output_subdirectories': [settings['upload_subdirectory'], settings['review_subdirectory']], 'summary': summary, 'case_counts': case_counts, 'medical_numbering_verified': False, 'vertebrae': records}
    with (staging / '本地空间信息与质控.json').open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    # Windows rename refuses to replace an existing destination. Source results stay read-only.
    staging.rename(destination)
    print(json.dumps({'state': 'completed', 'summary': summary}, ensure_ascii=False))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'configs' / 'upload_export.json')
    args = parser.parse_args()
    export(args.config)
