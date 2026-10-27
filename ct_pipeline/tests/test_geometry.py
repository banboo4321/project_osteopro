import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import SimpleITK as sitk
import pytest
from ctpipeline.common import ROOT, Config, digest, stage, stage_valid, geometry, same_grid
from ctpipeline.roi import make_grid, resample_roi, erode_physical, retained_fraction, absence_status, export_rois
from ctpipeline.reader import select_positions, read_case
from ctpipeline.imageio import read_nifti, write_nifti

SETTINGS = {'shape_dhw':[96,128,128], 'spacing_xyz_mm':[1.,1.,1.], 'orientation':'RAS', 'image_fill_hu':-1000., 'mask_fill':0, 'erosion_mm':3.}

def phantom():
    shape = (30,60,48)
    image = sitk.Image(shape[::-1], sitk.sitkFloat32)
    image.SetSpacing((.8,1.7,3.))
    image.SetOrigin((12.,-52.,-160.))
    a = np.deg2rad(25)
    direction = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    image.SetDirection(tuple(direction.ravel()))
    z,y,x = np.indices(shape)
    xyz = np.stack([x,y,z],axis=-1)
    p = np.array(image.GetOrigin()) + (xyz * image.GetSpacing()) @ direction.T
    hu = (2*p[...,0]+3*p[...,1]+5*p[...,2]).astype(np.float32)
    ct = sitk.GetImageFromArray(hu)
    ct.CopyInformation(image)
    mask = (((x-24)*.8)**2+((y-30)*1.7)**2+((z-15)*3)**2 < 12**2).astype(np.uint8)
    body = sitk.GetImageFromArray(mask)
    body.CopyInformation(ct)
    return ct, body

def test_oblique_anisotropic_origin_ras_hu_and_alignment():
    ct, body = phantom()
    grid, center = make_grid(ct,body,SETTINGS)
    hu, mask = resample_roi(ct,body,grid,SETTINGS)
    assert hu.dtype == np.float32 and hu.shape == (96,128,128)
    assert grid.GetSpacing() == (1.,1.,1.)
    assert np.allclose(grid.GetDirection(),np.diag([-1,-1,1]).ravel())
    assert np.allclose(grid.TransformContinuousIndexToPhysicalPoint((63.5,63.5,47.5)),center)
    # Linear interpolation exactly preserves a physical-coordinate linear HU field.
    for xyz in [(63,63,47),(60,60,45),(67,65,50)]:
        p = grid.TransformIndexToPhysicalPoint(xyz)
        expected = 2*p[0]+3*p[1]+5*p[2]
        assert abs(float(hu[xyz[2],xyz[1],xyz[0]])-expected) < 1e-3
        original_index = ct.TransformPhysicalPointToIndex(p)
        assert mask[xyz[2],xyz[1],xyz[0]] == body[original_index]
    assert hu[0,0,0] == -1000 and mask[0,0,0] == 0
    assert retained_fraction(sitk.GetArrayFromImage(body),ct,grid) == 1.
    ras = np.array(geometry(grid)['index_xyz_to_ras'])
    assert np.allclose(ras[:3,:3],np.eye(3))

def test_mask_nearest_no_fractional_labels():
    ct,body = phantom()
    grid,_ = make_grid(ct,body,SETTINGS)
    _,mask = resample_roi(ct,body,grid,SETTINGS)
    assert set(np.unique(mask)) == {0,1}

def test_physical_erosion_anisotropic_and_empty():
    mask = np.zeros((21,31,41),np.uint8)
    mask[2:19,2:29,2:39] = 1
    inner = erode_physical(mask,[.5,1.,2.],3.)
    assert np.all(inner <= mask)
    assert inner[10,15,7] == 0 and inner[10,15,8] == 1
    assert inner[3,15,20] == 1  # 4 mm from exterior along z
    assert inner[2,15,20] == 0
    assert erode_physical(np.ones((3,3,3),np.uint8),[1,1,1],3).sum() == 0

def test_clipping_detected_without_shape_stretch():
    ct,body = phantom()
    small = dict(SETTINGS, shape_dhw=[8,8,8])
    grid,_ = make_grid(ct,body,small)
    assert retained_fraction(sitk.GetArrayFromImage(body),ct,grid) < .9
    hu,mask = resample_roi(ct,body,grid,small)
    assert hu.shape == (8,8,8) and grid.GetSpacing() == (1,1,1)

def test_nifti_roundtrip_lps_ras(tmp_path):
    import nibabel as nib
    ct,_ = phantom()
    path = tmp_path/'ct.nii.gz'
    write_nifti(ct,path)
    other = read_nifti(path)
    assert same_grid(ct,other)
    assert np.allclose(nib.load(path).affine,geometry(ct)['index_xyz_to_ras'],atol=1e-4)
    assert np.allclose(sitk.GetArrayFromImage(ct),sitk.GetArrayFromImage(other))

def test_missing_status_is_not_noncoverage():
    cfg = SimpleNamespace(data={'confirmed_not_covered':{'case':['T1']},'coverage_confirmation_source':''})
    assert absence_status('case','T1',cfg) == 'missing_unknown'
    cfg.data['coverage_confirmation_source']='reviewed_CT_coverage'
    assert absence_status('case','T1',cfg) == 'confirmed_not_covered'
    assert absence_status('case','T2',cfg) == 'missing_unknown'
    assert absence_status('case','T1',cfg,failed=True) == 'segmentation_failed'

def test_atomic_resume_failure_and_corruption(tmp_path):
    destination = tmp_path/'stage'
    with pytest.raises(ValueError):
        with stage(destination,'a') as work:
            (work/'data.txt').write_text('unfinished')
            raise ValueError('SYNTHETIC_FAILURE')
    assert not destination.exists()
    with stage(destination,'a') as work:
        (work/'data.txt').write_text('complete')
    assert stage_valid(destination,'a')
    with stage(destination,'a') as work:
        assert work is None
    assert not stage_valid(destination,'different_config')
    (destination/'data.txt').write_text('corrupted')
    assert not stage_valid(destination,'a')
    with stage(destination,'a') as work:
        (work/'data.txt').write_text('repaired')
    assert stage_valid(destination,'a')
    assert len(list(tmp_path.glob('stage.superseded_*'))) == 1

def test_ranges_without_training_labels():
    assert select_positions('T6-T12') == [f'T{i}' for i in range(6,13)]
    assert select_positions('T10-T12') == ['T10','T11','T12']
    assert len(select_positions('T1-T12')) == 12
    assert select_positions('L1-L4') == ['L1','L2','L3','L4']
    with pytest.raises(ValueError):
        select_positions('L4-L1')

def test_end_to_end_roi_and_reader(tmp_path):
    ct,body = phantom()
    base = tmp_path/'case'
    seg,roi = base/'segment',base/'roi'
    seg.mkdir(parents=True); roi.mkdir()
    ct_path = base/'ct.nii.gz'
    write_nifti(ct,ct_path)
    array = sitk.GetArrayFromImage(body)
    # T10 is label 10, not inferred from arbitrary filename ordering.
    labeled = sitk.GetImageFromArray(array * np.uint8(10)); labeled.CopyInformation(ct)
    write_nifti(labeled,seg/'whole_17_original.nii.gz')
    write_nifti(labeled,seg/'body_17_original.nii.gz')
    cfg=SimpleNamespace(data={'roi':SETTINGS,'qc':{'min_body_volume_mm3':100.,'max_body_volume_mm3':100000.,'minimum_largest_component_fraction':.98,'min_roi_retention':.995,'boundary_margin_mm':2.},'confirmed_not_covered':{},'coverage_confirmation_source':''},fingerprint='synthetic',config_hash='synthetic')
    rows=export_rois(cfg,'synthetic',ct_path,seg,roi)
    assert len(rows)==17 and rows[9]['status']=='valid'
    bundle=read_case(base,'T10-T12')
    assert bundle['images'][0].shape==(96,128,128)
    assert bundle['images'][1] is None and not bundle['present'][1]
    assert bundle['validity'].tolist()==[True,False,False]
    raw=read_case(base,'T10',normalize=False)['images'][0]
    assert np.min(raw)==-1000.
    assert np.allclose(bundle['images'][0],(np.clip(raw,-1000,2000)+1000)/3000)
    assert bundle['metadata'][0]['internal_region_definition'].endswith('NOT_validated_trabecular_bone')

def test_full_template_disabled_without_scan(tmp_path):
    path=tmp_path/'disabled.json'
    path.write_text(json.dumps({'enabled':False,'input_dir':'E:/does_not_exist'}))
    with pytest.raises(ValueError,match='CONFIG_DISABLED'):
        Config(path)
