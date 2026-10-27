from pathlib import Path
import numpy as np
import nibabel as nib
import pydicom
import SimpleITK as sitk
from .common import atomic_json, geometry, same_grid
from .imageio import read_nifti, write_nifti

def convert_series(cfg, source, output):
    files = [str(cfg.input / p) for p in source['files']]
    # GDCM is the mature DICOM decoder/geometry/HU engine. It applies rescale once.
    parents = {Path(p).parent for p in files}
    ordering = 'physical_DICOM_plane_order_validated_before_GDCM_read'
    if len(parents) == 1:
        gdcm = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(next(iter(parents))), source['series_uid']))
        if len(gdcm) == len(files) and set(map(Path, gdcm)) == set(map(Path, files)):
            files = gdcm
            ordering = 'GDCM_series_order'
    reader = sitk.ImageSeriesReader()
    conversion_settings = cfg.data.get('conversion', {})
    force_orthogonal_direction = conversion_settings.get('GDCM_force_orthogonal_direction', True)
    reader.SetForceOrthogonalDirection(force_orthogonal_direction)
    reader.SetFileNames(files)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    image = reader.Execute()
    if image.GetDimension() != 3 or image.GetSize()[2] != len(files):
        raise ValueError('CONVERSION_SLICE_COUNT_MISMATCH')
    geom = geometry(image)
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError('NONORTHOGONAL_VOLUME_REQUIRES_REVIEW')
    array = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(array).all():
        raise ValueError('NONFINITE_HU')
    # Compare physical slice centers and an independent rescale spot check.
    ordered_headers = [pydicom.dcmread(p, stop_before_pixels=True, specific_tags=['ImagePositionPatient', 'ImageOrientationPatient']) for p in files]
    expected = np.array([d.ImagePositionPatient for d in ordered_headers], dtype=float)
    actual = np.array([image.TransformIndexToPhysicalPoint((0, 0, k)) for k in range(len(files))])
    max_origin_error = float(np.max(np.linalg.norm(actual - expected, axis=1)))
    if max_origin_error > 0.1:
        raise ValueError('DICOM_NIFTI_SLICE_POSITION_MISMATCH')
    spacing_row_col = source['pixel_spacing_row_col_mm']
    if not np.allclose(image.GetSpacing()[:2], spacing_row_col[::-1], atol=1e-5):
        raise ValueError('DICOM_PIXEL_SPACING_MISMATCH')
    if not np.allclose(direction[:, :2].T.reshape(-1), ordered_headers[0].ImageOrientationPatient, atol=1e-5):
        raise ValueError('DICOM_ORIENTATION_MISMATCH')
    spot_checks = []
    padding = []
    for k in sorted(set([0, len(files)//2, len(files)-1])):
        d = pydicom.dcmread(files[k])
        if hasattr(d, 'PixelPaddingValue'):
            padding.append({'slice_index': k, 'raw_value': float(d.PixelPaddingValue), 'rescaled_value_hu': float(d.PixelPaddingValue) * float(getattr(d,'RescaleSlope',1)) + float(getattr(d,'RescaleIntercept',0))})
        try:
            raw = d.pixel_array.astype(np.float32)
            hu = raw * float(getattr(d, 'RescaleSlope', 1)) + float(getattr(d, 'RescaleIntercept', 0))
            error = float(np.max(abs(array[k] - hu)))
            spot_checks.append({'slice_index': k, 'max_hu_error': error, 'verified': error < 0.01})
            if error >= 0.01:
                raise ValueError('HU_RESCALE_MISMATCH')
        except (RuntimeError, ImportError, NotImplementedError) as exc:
            spot_checks.append({'slice_index': k, 'verified': False, 'reason': 'independent_pixel_decoder_unavailable'})
    path = Path(output) / 'ct_original.nii.gz'
    write_nifti(image, path)
    reloaded = read_nifti(path, sitk.sitkFloat32)
    if not same_grid(image, reloaded) or not np.allclose(sitk.GetArrayViewFromImage(reloaded), array, atol=1e-4, rtol=0):
        raise ValueError('NIFTI_ROUNDTRIP_MISMATCH')
    ni = nib.load(path)
    if not np.allclose(ni.affine, geom['index_xyz_to_ras'], atol=1e-3):
        raise ValueError('NIFTI_RAS_AFFINE_MISMATCH')
    hu_stats = {'min': float(array.min()), 'max': float(array.max()), 'percentiles_0_1_50_99_100': np.percentile(array, [0, 1, 50, 99, 100]).tolist()}
    warnings = []
    hu_stats['dicom_pixel_padding'] = padding
    if hu_stats['min'] < -4096 or hu_stats['max'] > 20000:
        warnings.append('extreme_HU_requires_review_may_include_padding_or_metal')
    if not all(x['verified'] for x in spot_checks):
        warnings.append('HU_independent_check_incomplete')
    atomic_json(Path(output) / 'conversion_qc.json', {'geometry': geom, 'slice_ordering': ordering, 'slice_position_max_error_mm': max_origin_error, 'HU_spot_checks': spot_checks, 'HU': hu_stats, 'rescale_applied_by': 'SimpleITK_GDCM_once', 'GDCM_force_orthogonal_direction': force_orthogonal_direction, 'direction_source': 'DICOM_ImageOrientationPatient_and_ImagePositionPatient', 'warnings': warnings, 'geometry_pass': True, 'qform_code': int(ni.header['qform_code']), 'sform_code': int(ni.header['sform_code'])})
