from pathlib import Path
import json
import numpy as np
from scipy import ndimage
import SimpleITK as sitk
from .common import TARGETS, target_names, atomic_json, geometry, same_grid
from .imageio import read_nifti

def make_grid(image, body, settings):
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(body > 0, sitk.sitkUInt8))
    if not stats.HasLabel(1):
        raise ValueError('EMPTY_BODY_HAS_NO_ROI_CENTER')
    center = np.array(stats.GetCentroid(1))
    size = np.array(settings['shape_dhw'][::-1], dtype=int)
    spacing = np.array(settings['spacing_xyz_mm'], dtype=float)
    # Index xyz is R,A,S. SimpleITK physical coordinates are L,P,S.
    direction = np.diag([-1., -1., 1.])
    origin = center - direction @ ((size - 1) * spacing / 2)
    grid = sitk.Image([int(v) for v in size], sitk.sitkFloat32)
    grid.SetSpacing(tuple(spacing))
    grid.SetDirection(tuple(direction.ravel()))
    grid.SetOrigin(tuple(origin))
    return grid, center

def resample_roi(image, mask, grid, settings):
    ct = sitk.Resample(image, grid, sitk.Transform(), sitk.sitkLinear, float(settings['image_fill_hu']), sitk.sitkFloat32)
    m = sitk.Resample(mask, grid, sitk.Transform(), sitk.sitkNearestNeighbor, int(settings['mask_fill']), sitk.sitkUInt8)
    return sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(m)

def erode_physical(mask, spacing_xyz, millimeters):
    if millimeters < 0:
        raise ValueError('EROSION_DISTANCE_MUST_BE_NONNEGATIVE')
    # Explicit exterior background avoids scipy EDT's all-ones edge behavior.
    padded = np.pad(mask.astype(bool), 1, constant_values=False)
    distance = ndimage.distance_transform_edt(padded, sampling=tuple(spacing_xyz[::-1]))[1:-1, 1:-1, 1:-1]
    return (mask.astype(bool) & (distance > millimeters)).astype(np.uint8)

def component_stats(array):
    cc, n = ndimage.label(array > 0, ndimage.generate_binary_structure(3, 1))
    if n == 0:
        return {'components': 0, 'largest_component_fraction': 0.0}
    sizes = np.bincount(cc.ravel())[1:]
    return {'components': int(n), 'largest_component_fraction': float(sizes.max() / sizes.sum())}

def retained_fraction(mask, image, grid):
    zyx = np.argwhere(mask > 0)
    if not len(zyx):
        return 0.0
    xyz = zyx[:, ::-1]
    src = np.array(image.GetDirection()).reshape(3, 3)
    physical = np.array(image.GetOrigin()) + (xyz * image.GetSpacing()) @ src.T
    dst = np.array(grid.GetDirection()).reshape(3, 3)
    index = ((physical - grid.GetOrigin()) @ dst) / grid.GetSpacing()
    inside = np.all((index >= -0.5) & (index <= np.array(grid.GetSize()) - 0.5), axis=1)
    return float(inside.mean())

def absence_status(case_id, vertebra, cfg, failed=False):
    if failed:
        return 'segmentation_failed'
    confirmed = cfg.data.get('confirmed_not_covered', {}).get(case_id, [])
    if vertebra in confirmed and cfg.data.get('coverage_confirmation_source'):
        return 'confirmed_not_covered'
    return 'missing_unknown'

def export_rois(cfg, case_id, ct_path, seg_dir, output):
    ct = read_nifti(ct_path, sitk.sitkFloat32)
    whole_image = read_nifti(Path(seg_dir) / 'whole_17_original.nii.gz')
    body_image = read_nifti(Path(seg_dir) / 'body_17_original.nii.gz')
    if not same_grid(ct, whole_image) or not same_grid(ct, body_image):
        raise ValueError('SEGMENTATION_ROI_INPUT_GRID_MISMATCH')
    whole = sitk.GetArrayFromImage(whole_image)
    bodies = sitk.GetArrayFromImage(body_image)
    settings, qc = cfg.data['roi'], cfg.data['qc']
    rows = []
    for label, name in enumerate(TARGETS, 1):
        if name not in target_names(cfg):
            continue
        wa = (whole == label).astype(np.uint8)
        ba = (bodies == label).astype(np.uint8)
        row = {'case_id': case_id, 'vertebra': name, 'position_index': label - 1, 'whole_voxels': int(wa.sum()), 'body_voxels': int(ba.sum()), 'status': 'missing_unknown', 'issues': [], 'roi_file': '', 'validity': False}
        if not wa.any():
            row['status'] = absence_status(case_id, name, cfg)
            row['issues'] = ['empty_mask_does_not_establish_scan_noncoverage'] if row['status'] == 'missing_unknown' else []
            rows.append(row)
            continue
        if not ba.any():
            row['status'] = 'segmentation_failed'
            row['issues'] = ['visible_whole_vertebra_but_body_intersection_empty']
            rows.append(row)
            continue
        body = sitk.GetImageFromArray(ba)
        body.CopyInformation(ct)
        grid, center = make_grid(ct, body, settings)
        whole_mask = sitk.GetImageFromArray(wa)
        whole_mask.CopyInformation(ct)
        hu, b = resample_roi(ct, body, grid, settings)
        _, w = resample_roi(ct, whole_mask, grid, settings)
        inner = erode_physical(b, settings['spacing_xyz_mm'], settings['erosion_mm'])
        components = component_stats(ba)
        whole_components = component_stats(wa)
        volume = float(ba.sum() * np.prod(ct.GetSpacing()))
        retention = retained_fraction(ba, ct, grid)
        whole_retention = retained_fraction(wa, ct, grid)
        occupied = np.argwhere(wa > 0)
        low, high = occupied.min(0), occupied.max(0)
        margin = np.array(ct.GetSpacing())[::-1] * np.minimum(low, np.array(wa.shape) - 1 - high)
        truncated = bool(np.any(margin <= qc['boundary_margin_mm']))
        issues = []
        if retention < qc['min_roi_retention']:
            issues.append('ROI_body_clipped')
        if not qc['min_body_volume_mm3'] <= volume <= qc['max_body_volume_mm3']:
            issues.append('unusual_body_volume')
        if components['largest_component_fraction'] < qc['minimum_largest_component_fraction']:
            issues.append('body_fragmented')
        if whole_components['largest_component_fraction'] < qc['minimum_largest_component_fraction']:
            issues.append('whole_vertebra_fragmented')
        if not inner.any():
            issues.append('internal_proxy_empty')
        if np.any((b > 0) & (w == 0)):
            issues.append('body_not_inside_whole')
        if truncated:
            issues.append('scan_boundary_intersection')
        severe = [x for x in issues if x != 'scan_boundary_intersection']
        status = 'review_required' if severe else ('partial_truncation' if truncated else 'valid')
        g = geometry(grid)
        dhw_to_xyz = np.array([[0,0,1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]])
        metadata = {'case_id': case_id, 'vertebra': name, 'run_fingerprint': cfg.fingerprint, 'config_hash': cfg.config_hash, 'status': status, 'issues': issues, 'grid': g, 'center_lps_mm': center.tolist(), 'center_ras_mm': (center * [-1,-1,1]).tolist(), 'axis_order': 'DHW', 'axis_positive_directions': ['inferior_to_superior', 'posterior_to_anterior', 'left_to_right'], 'array_dhw_to_ras_mm': (np.array(g['index_xyz_to_ras']) @ dhw_to_xyz).tolist(), 'roi_index_xyz_to_original_continuous_index_xyz': (np.linalg.inv(np.array(geometry(ct)['index_xyz_to_lps'])) @ np.array(g['index_xyz_to_lps'])).tolist(), 'image_interpolation': 'linear', 'mask_interpolation': 'nearest', 'image_fill_hu': settings['image_fill_hu'], 'body_retained_fraction': retention, 'whole_retained_fraction': whole_retention, 'body_volume_mm3': volume, 'body_components': components, 'whole_components': whole_components, 'scan_boundary_margin_mm_zyx': margin.tolist(), 'body_bbox_original_index_zyx': [np.argwhere(ba > 0).min(0).tolist(), np.argwhere(ba > 0).max(0).tolist()], 'erosion_mm': settings['erosion_mm'], 'internal_region_definition': 'physical_EDT_erosion_proxy_NOT_validated_trabecular_bone', 'internal_proxy_voxels': int(inner.sum()), 'source_geometry': geometry(ct), 'medical_numbering_verified': False}
        roi_file = name + '.npz'
        np.savez_compressed(Path(output) / roi_file, hu=hu.astype(np.float32), whole_mask=w.astype(np.uint8), body_mask=b.astype(np.uint8), internal_proxy_mask=inner, metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)))
        atomic_json(Path(output) / (name + '.json'), metadata)
        row.update({'status': status, 'issues': issues, 'roi_file': roi_file, 'validity': status == 'valid', 'body_volume_mm3': volume, 'body_retained_fraction': retention, 'whole_retained_fraction': whole_retention, 'center_ras_mm': metadata['center_ras_mm'], 'body_components': components['components'], 'internal_proxy_voxels': int(inner.sum())})
        rows.append(row)
    present = [r for r in rows if r.get('center_ras_mm')]
    for superior, inferior in zip(present, present[1:]):
        if superior['center_ras_mm'][2] <= inferior['center_ras_mm'][2]:
            for row in [superior, inferior]:
                row['issues'].append('vertebral_superior_inferior_order_violation')
                row['status'], row['validity'] = 'review_required', False
                metadata_path = Path(output) / (row['vertebra'] + '.json')
                m = json.loads(metadata_path.read_text(encoding='utf-8'))
                m.update(status=row['status'], issues=row['issues'])
                atomic_json(metadata_path, m)
                # Keep npz and JSON statuses consistent.
                p = Path(output) / row['roi_file']
                with np.load(p, allow_pickle=False) as bundle:
                    values = {k: bundle[k] for k in bundle.files if k != 'metadata_json'}
                np.savez_compressed(p, **values, metadata_json=np.array(json.dumps(m, ensure_ascii=False)))
    atomic_json(Path(output) / 'vertebrae.json', rows)
    return rows
