"""Explicit independent whole-vertebra and body tasks; never train."""
from pathlib import Path
import contextlib
import inspect
import io
import json
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from .common import TARGETS, target_names, ROOT, atomic_json, versions, same_grid
from .imageio import read_nifti

def task_audit():
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator
    import totalsegmentator.python_api as api
    source = inspect.getsource(api)
    body_map = class_map.get('vertebrae_body', {})
    if not body_map or not any('body' in x for x in body_map.values()):
        raise ValueError('OFFICIAL_BODY_TASK_DEFINITION_UNAVAILABLE')
    for name in TARGETS:
        if 'vertebrae_' + name not in class_map['total'].values():
            raise ValueError('WHOLE_VERTEBRA_CLASS_UNAVAILABLE')
    signature = inspect.signature(totalsegmentator)
    for param in ['device', 'fast', 'task', 'roi_subset', 'ml']:
        if param not in signature.parameters:
            raise ValueError('OFFICIAL_API_PARAMETER_UNAVAILABLE')
    from totalsegmentator.map_tasks_config import TASK_CONFIGS, TASK_ID_WEIGHTS_CONFIGS
    if TASK_CONFIGS['vertebrae_body'].get('commercial'):
        raise ValueError('BODY_TASK_NOT_PUBLIC_IN_INSTALLED_VERSION')
    if TASK_CONFIGS['vertebrae_body']['task_id'] != 305 or TASK_CONFIGS['total']['sub_modes']['default']['resample'] != 1.5:
        raise ValueError('INSTALLED_OFFICIAL_TASK_CONFIGURATION_CHANGED')
    for task_id in [292, 298, 305]:
        if not TASK_ID_WEIGHTS_CONFIGS[task_id].get('version'):
            raise ValueError('WEIGHTS_NOT_PUBLIC')
    return {'versions': versions(), 'API_signature': str(signature), 'whole_task': 'total', 'whole_classes': {str(k): v for k, v in class_map['total'].items() if v in ['vertebrae_' + t for t in TARGETS]}, 'body_task': 'vertebrae_body', 'body_classes': {str(k): v for k, v in body_map.items()}, 'whole_definition': 'whole vertebra including posterior elements', 'body_definition': 'vertebral body excluding vertebral arch; intersects whole labels for T1-L5', 'fast': False, 'ml_definition': 'output packing only; not accuracy', 'API_source_path': str(Path('totalsegmentator') / Path(inspect.getfile(api)).name), 'license_task_checks': 'installed API must permit public vertebrae_body; no license bypass'}

def configure_official():
    from totalsegmentator.config import setup_totalseg, set_config_key
    setup_totalseg()
    set_config_key('send_usage_stats', False)
    set_config_key('statistics_disclaimer_shown', True)

def download_weights():
    task_audit()
    configure_official()
    from totalsegmentator.libs import download_pretrained_weights
    # Installed task configuration is audited before downloading public weights.
    # task IDs are audited against installed source before these are requested.
    for task_id in [291, 292, 293, 294, 295, 298, 305]:
        download_pretrained_weights(task_id)
    atomic_json(ROOT / 'reports' / 'weight_download.json', {'ids': [291, 292, 293, 294, 295, 298, 305], 'versions': versions(), 'cache': 'weights/totalsegmentator', 'status': 'downloaded', 'note': 'Official total API downloads all five parts before ROI subset selects vertebrae-only inference'})

def body_reference_crop(source, whole_array, selected_ids, margin_mm):
    indices = np.where(np.isin(whole_array, selected_ids))
    if not len(indices[0]):
        raise ValueError('EMPTY_TARGET_SEGMENTATION_REQUIRES_REVIEW')
    spacing = np.linalg.norm(source.affine[:3,:3], axis=0)
    margin = np.ceil(float(margin_mm)/spacing).astype(int)
    starts = [max(0,int(axis.min())-int(margin[i])) for i,axis in enumerate(indices)]
    stops = [min(source.shape[i],int(axis.max())+1+int(margin[i])) for i,axis in enumerate(indices)]
    slices = tuple(slice(a,b) for a,b in zip(starts,stops))
    return source.slicer[slices], slices, {'start_index_xyz':starts,'stop_index_xyz_exclusive':stops,'margin_mm':margin_mm}

def segment_case(cfg, ct_path, output):
    import torch
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    configure_official()
    settings = cfg.data['segmentation']
    names = target_names(cfg)
    torch.set_num_threads(settings['threads'])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(settings['threads'])
    output = Path(output)
    audit = task_audit()
    audit['requested_vertebrae'] = names
    atomic_json(output / 'official_task_audit.json', audit)
    source = nib.load(str(ct_path))
    common = dict(device='cpu', fast=False, fastest=False, ml=True, nr_thr_resamp=settings['resample_threads'], nr_thr_saving=settings['save_threads'], preview=False, statistics=False, radiomics=False, force_split=settings['force_split'], quiet=False)
    # Logs only reference pseudonymous output paths, never DICOM input paths.
    with (output / 'inference.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        whole = totalsegmentator(source, output / 'official_whole.nii.gz', task='total', roi_subset=['vertebrae_' + t for t in names] if settings['roi_subset'] else None, **common)
        log.flush()
        if isinstance(whole, tuple):
            whole = whole[0]
        body_source, body_slices = source, None
        if settings.get('body_crop_to_requested_targets'):
            inv = {v:k for k,v in class_map['total'].items()}
            body_source, body_slices, crop_info = body_reference_crop(source,np.asarray(whole.dataobj),[inv['vertebrae_'+n] for n in names],settings['body_crop_margin_mm'])
            atomic_json(output/'body_inference_crop.json', crop_info)
        body = totalsegmentator(body_source, output / ('official_body_crop.nii.gz' if body_slices else 'official_body.nii.gz'), task='vertebrae_body', **common)
        log.flush()
    if isinstance(whole, tuple):
        whole = whole[0]
    if isinstance(body, tuple):
        body = body[0]
    if body_slices:
        if body.shape != body_source.shape or not np.allclose(body.affine,body_source.affine,atol=1e-3):
            raise ValueError('BODY_CROP_OUTPUT_GRID_MISMATCH')
        restored = np.zeros(source.shape,dtype=np.uint8)
        restored[body_slices] = np.asarray(body.dataobj,dtype=np.uint8)
        body = nib.Nifti1Image(restored,source.affine)
        nib.save(body,output/'official_body.nii.gz')
    for mask in [whole, body]:
        if mask.shape != source.shape or not np.allclose(mask.affine, source.affine, atol=1e-3):
            raise ValueError('OFFICIAL_SEGMENTATION_NOT_IN_ORIGINAL_GRID')
    wa = np.asarray(whole.dataobj).astype(np.uint8)
    ba = np.asarray(body.dataobj).astype(np.uint8)
    body_ids = [k for k, v in class_map['vertebrae_body'].items() if v == 'vertebrae_body']
    if len(body_ids) != 1:
        raise ValueError('OFFICIAL_BODY_LABEL_MAPPING_AMBIGUOUS')
    body_union = ba == body_ids[0]
    whole17 = np.zeros(wa.shape, dtype=np.uint8)
    body17 = np.zeros(wa.shape, dtype=np.uint8)
    inv = {v: k for k, v in class_map['total'].items()}
    for label, name in enumerate(TARGETS, 1):
        if name not in names:
            continue
        mask = wa == inv['vertebrae_' + name]
        whole17[mask] = label
        body17[mask & body_union] = label
    for filename, data in [('whole_17_original.nii.gz', whole17), ('body_17_original.nii.gz', body17)]:
        header = source.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1, 0)
        result = nib.Nifti1Image(data, source.affine, header)
        result.set_qform(source.affine, int(source.header['qform_code']) or 1)
        result.set_sform(source.affine, int(source.header['sform_code']) or 1)
        nib.save(result, output / filename)
    original = read_nifti(ct_path)
    alignment = {p: same_grid(original, read_nifti(output / p)) for p in ['whole_17_original.nii.gz', 'body_17_original.nii.gz']}
    if not all(alignment.values()):
        raise ValueError('EXPORTED_SEGMENTATION_GRID_MISMATCH')
    atomic_json(output / 'segmentation_qc.json', {'alignment_pass': alignment, 'labels': {str(i): n for i, n in enumerate(TARGETS, 1) if n in names}, 'body_intersection_applied': True, 'whole_voxels': int((whole17 > 0).sum()), 'body_voxels': int((body17 > 0).sum()), 'medical_numbering_verified': False})
    if not whole17.any() or not body17.any():
        raise ValueError('EMPTY_TARGET_SEGMENTATION_REQUIRES_REVIEW')
