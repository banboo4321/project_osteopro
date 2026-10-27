"""Header-only DICOM discovery, grouping and conservative CT selection."""
from collections import defaultdict
from pathlib import Path
import json
import re
import numpy as np
import pydicom
from .common import atomic_json, digest, write_csv

TAGS = ['PatientID', 'IssuerOfPatientID', 'StudyInstanceUID', 'SeriesInstanceUID', 'SOPInstanceUID', 'SOPClassUID', 'Modality', 'ImageType', 'SeriesDescription', 'ProtocolName', 'BodyPartExamined', 'Rows', 'Columns', 'NumberOfFrames', 'ImagePositionPatient', 'ImageOrientationPatient', 'PixelSpacing', 'SliceThickness', 'SpacingBetweenSlices', 'ConvolutionKernel', 'KVP', 'Manufacturer', 'ManufacturerModelName', 'ContrastBolusAgent', 'ContrastBolusVolume', 'RescaleSlope', 'RescaleIntercept', 'RescaleType', 'FrameOfReferenceUID', 'SeriesNumber']

def number(ds, name):
    try:
        value = float(getattr(ds, name))
        return value if np.isfinite(value) else 'unknown'
    except (AttributeError, ValueError, TypeError):
        return 'unknown'

def vector(ds, name, length):
    try:
        a = [float(x) for x in getattr(ds, name)]
        return a if len(a) == length and np.isfinite(a).all() else None
    except (AttributeError, ValueError, TypeError):
        return None

def discover(cfg):
    if not cfg.input.is_dir():
        raise ValueError('TEST_INPUT_NOT_FOUND')
    groups = defaultdict(list)
    ignored = 0
    paths = sorted(p for p in cfg.input.rglob('*') if p.is_file())
    # Only DICOM headers. Do not include PatientName, dates, IDs in public records.
    for path in paths:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
        except (pydicom.errors.InvalidDicomError, OSError, ValueError):
            ignored += 1
            continue
        if not getattr(ds, 'SOPInstanceUID', ''):
            ignored += 1
            continue
        pid = str(getattr(ds, 'PatientID', ''))
        fallback = path.relative_to(cfg.input).parts[0]
        case = 'case_' + digest([pid or fallback, str(getattr(ds, 'IssuerOfPatientID', ''))])[:12]
        study_uid = str(getattr(ds, 'StudyInstanceUID', ''))
        series_uid = str(getattr(ds, 'SeriesInstanceUID', ''))
        study = 'study_' + digest([case, study_uid])[:12]
        series = 'series_' + digest([study, series_uid])[:12]
        groups[(case, study, series, study_uid, series_uid)].append((path, ds))
    public, private, studies = [], {}, {}
    for (case, study, series, study_uid, series_uid), entries in groups.items():
        ds = entries[0][1]
        seen, unique, conflicts = {}, [], False
        for path, d in entries:
            sop = str(d.SOPInstanceUID)
            if sop in seen:
                # Duplicate SOPs cannot safely be discarded without content equality.
                from .common import file_hash
                if file_hash(path) != file_hash(seen[sop]):
                    conflicts = True
            else:
                seen[sop] = path
                unique.append((path, d))
        entries = unique
        reasons = []
        if str(getattr(ds, 'Modality', '')) != 'CT':
            reasons.append('non_CT')
        if not study_uid or not series_uid:
            reasons.append('missing_DICOM_group_identifiers')
        types = [str(x).upper() for x in getattr(ds, 'ImageType', [])]
        desc = str(getattr(ds, 'SeriesDescription', '')).upper()
        protocol = str(getattr(ds, 'ProtocolName', '')).upper()
        if any(x in types for x in ['LOCALIZER', 'SCOUT', 'PROJECTION']) or re.search(r'SCOUT|LOCALIZER|TOPOGRAM|定位', desc):
            reasons.append('localizer')
        derived = any(x in types for x in ['DERIVED', 'SECONDARY']) or bool(re.search(r'\b(MIP|MINIP|VRT|VR|MPR|3D)\b', desc))
        if derived and not cfg.data['selection']['allow_derived']:
            reasons.append('derived_series')
        if any(number(d, 'NumberOfFrames') not in ('unknown', 1.0) for _, d in entries):
            reasons.append('enhanced_multiframe_requires_review')
        if conflicts:
            reasons.append('conflicting_duplicate_SOP')
        orientation = vector(ds, 'ImageOrientationPatient', 6)
        spacing = vector(ds, 'PixelSpacing', 2)
        positions = [vector(d, 'ImagePositionPatient', 3) for _, d in entries]
        consistent = orientation is not None and spacing is not None and all(p is not None for p in positions)
        if consistent:
            consistent = all(vector(d, 'ImageOrientationPatient', 6) is not None and np.allclose(vector(d, 'ImageOrientationPatient', 6), orientation, atol=1e-5) and vector(d, 'PixelSpacing', 2) is not None and np.allclose(vector(d, 'PixelSpacing', 2), spacing, atol=1e-5) and getattr(d, 'Rows', None) == getattr(ds, 'Rows', None) and getattr(d, 'Columns', None) == getattr(ds, 'Columns', None) and str(getattr(d, 'FrameOfReferenceUID', '')) == str(getattr(ds, 'FrameOfReferenceUID', '')) for _, d in entries)
        span, step, coverage = 'unknown', 'unknown', 'unknown'
        spatial_order = list(range(len(entries)))
        if not consistent:
            reasons.append('missing_or_inconsistent_geometry')
        else:
            row, col = np.array(orientation[:3]), np.array(orientation[3:])
            normal = np.cross(row, col)
            if not np.isclose(np.linalg.norm(normal), 1, atol=1e-4) or not np.isclose(row @ col, 0, atol=1e-4):
                reasons.append('invalid_orientation')
            proj = np.array(positions) @ normal
            spatial_order = np.argsort(proj).tolist()
            differences = np.diff(np.sort(proj))
            if len(differences):
                step = float(np.median(differences))
                span = float(np.ptp(proj))
                coverage = span + step
                if step <= 0 or np.any(differences <= 1e-4):
                    reasons.append('duplicate_slice_planes')
                elif np.max(abs(differences - step)) > max(0.02, step * 0.02):
                    reasons.append('nonuniform_slice_spacing_or_gaps')
                # A regular 3D volume cannot faithfully encode slice-dependent lateral shifts.
                deltas = np.diff(np.array(positions)[spatial_order], axis=0)
                if np.max(np.linalg.norm(deltas - differences[:, None] * normal, axis=1)) > 0.05:
                    reasons.append('gantry_tilt_or_inplane_drift_requires_review')
                if step > cfg.data['selection']['max_slice_spacing_mm']:
                    reasons.append('slice_spacing_too_large')
            if abs(normal[2]) < 0.8:
                reasons.append('non_axial_reformat_or_orientation')
        if len(entries) < cfg.data['selection']['min_slices']:
            reasons.append('too_few_slices')
        kernel = str(getattr(ds, 'ConvolutionKernel', 'unknown'))
        # Explicit common vendor kernels; ambiguous kernels are not invented as soft.
        if re.search(r'SOFT|STANDARD|STND|B[1234][0-9]|BR[1234][0-9]|FC0[123456789]|FC1[012345]|UB', kernel, re.I):
            kernel_type = 'soft_tissue'
        elif re.search(r'BONE|LUNG|SHARP|B[6789][0-9]|BR[6789][0-9]|FC[358][0-9]|YA', kernel, re.I):
            kernel_type = 'sharp'
        else:
            kernel_type = 'unknown'
        documented = bool(str(getattr(ds, 'ContrastBolusAgent', '')).strip()) or (isinstance(number(ds, 'ContrastBolusVolume'), float) and number(ds, 'ContrastBolusVolume') > 0)
        row = {'case_id': case, 'study_id': study, 'series_id': series, 'slice_count': len(entries), 'modality': str(getattr(ds, 'Modality', 'unknown')), 'scan_extent_mm': coverage, 'slice_center_span_mm': span, 'pixel_spacing_row_col_mm': spacing or 'unknown', 'slice_spacing_mm': step, 'slice_thickness_mm': number(ds, 'SliceThickness'), 'kernel': kernel, 'kernel_type': kernel_type, 'kvp': number(ds, 'KVP'), 'manufacturer': str(getattr(ds, 'Manufacturer', 'unknown')), 'scanner_model': str(getattr(ds, 'ManufacturerModelName', 'unknown')), 'enhancement': 'documented_contrast' if documented else 'unknown', 'anatomical_coverage': 'unknown', 'eligible': not reasons, 'exclusion_reasons': reasons, 'selected': False, 'selection_reason': ''}
        public.append(row)
        selected_entries = [entries[i] for i in spatial_order]
        private[series] = {'case_id': case, 'study_id': study, 'study_uid': study_uid, 'series_uid': series_uid, 'files': [str(p.relative_to(cfg.input)) for p, _ in selected_entries], 'file_stats': [[str(p.relative_to(cfg.input)), p.stat().st_size, p.stat().st_mtime_ns] for p, _ in selected_entries], 'orientation_lps': orientation, 'pixel_spacing_row_col_mm': spacing, 'positions_lps_mm': [vector(d, 'ImagePositionPatient', 3) for _, d in selected_entries], 'rescale': [[number(d, 'RescaleSlope'), number(d, 'RescaleIntercept')] for _, d in selected_entries]}
        private[series]['input_fingerprint'] = digest(private[series])
        studies[study] = {'case_id': case, 'study_id': study, 'series_count': sum(k[1] == study for k in groups)}
    cases = sorted(set(row['case_id'] for row in public))
    selection, issues = {}, []
    for case in cases:
        candidates = [r for r in public if r['case_id'] == case and r['eligible']]
        override = cfg.data.get('series_overrides', {}).get(case)
        if override:
            candidates = [r for r in candidates if r['series_id'] == override]
        if not candidates:
            issues.append({'case_id': case, 'reason': 'no_eligible_CT_series'})
            continue
        if not override and len(set(r['study_id'] for r in candidates)) > 1:
            issues.append({'case_id': case, 'reason': 'multiple_eligible_studies_need_selection'})
            continue
        maximum = max(r['scan_extent_mm'] for r in candidates)
        candidates = [r for r in candidates if r['scan_extent_mm'] >= maximum - cfg.data['selection']['coverage_tolerance_mm']]
        rank = {'soft_tissue': 0, 'unknown': 1, 'sharp': 2}
        candidates.sort(key=lambda r: (rank[r['kernel_type']], r['slice_spacing_mm']))
        best = candidates[0]
        ties = [r for r in candidates if rank[r['kernel_type']] == rank[best['kernel_type']] and abs(r['slice_spacing_mm'] - best['slice_spacing_mm']) < 0.01]
        if len(ties) > 1 and not override:
            issues.append({'case_id': case, 'reason': 'equally_suitable_series_need_selection', 'series_ids': [r['series_id'] for r in ties]})
            continue
        best['selected'] = True
        best['selection_reason'] = 'explicit_override' if override else 'near_maximum_coverage_then_soft_tissue_kernel_then_thinner_spacing'
        selection[case] = best['series_id']
    if len(cases) != cfg.data['expected_cases']:
        issues.append({'reason': 'unexpected_case_count', 'expected': cfg.data['expected_cases'], 'found': len(cases)})
    cfg.snapshot()
    atomic_json(cfg.run / 'inventory.json', {'cases': cases, 'series': public, 'selection': selection, 'issues': issues, 'ignored_non_DICOM_files': ignored})
    atomic_json(cfg.run / 'source_manifest.private.json', {'input_root': str(cfg.input), 'series': private, 'warning': 'LOCAL_TRACEABILITY_ONLY_DO_NOT_SHARE'})
    write_csv(cfg.run / 'case_table.csv', [{'case_id': c, 'study_count': sum(s['case_id'] == c for s in studies.values()), 'selected_series': selection.get(c, 'unknown'), 'status': 'ready' if c in selection else 'review_required'} for c in cases])
    write_csv(cfg.run / 'study_table.csv', studies.values())
    write_csv(cfg.run / 'series_table.csv', public)
    return {'cases': cases, 'series': public, 'selection': selection, 'issues': issues}, private
