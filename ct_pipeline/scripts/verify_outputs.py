"""Independent verification of published real-case artifacts; no DICOM writes."""
from pathlib import Path
import sys
import json
import numpy as np
import nibabel as nib
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ctpipeline.common import Config, TARGETS, target_names, atomic_json, stage_valid
from ctpipeline.cli import case_key, check_input_stats
from ctpipeline.reader import read_case
from ctpipeline.roi import erode_physical

def verify_case(cfg,case,source):
    directory=cfg.run/'cases'/case
    for stage in ['convert','segment','roi','qc']:
        assert stage_valid(directory/stage,case_key(cfg,source,stage)), 'stage_hash_validation_failed'
    check_input_stats(cfg,source)
    ni=nib.load(directory/'convert'/'ct_original.nii.gz')
    source_hu=np.asarray(ni.dataobj,dtype=np.float32).transpose(2,1,0)
    whole=np.asarray(nib.load(directory/'segment'/'whole_17_original.nii.gz').dataobj).transpose(2,1,0)
    body=np.asarray(nib.load(directory/'segment'/'body_17_original.nii.gz').dataobj).transpose(2,1,0)
    assert np.all((body==0)|(body==whole))
    rows=json.loads((directory/'roi'/'vertebrae.json').read_text(encoding='utf-8'))
    assert [r['vertebra'] for r in rows]==target_names(cfg)
    reader=read_case(directory, positions=target_names(cfg))
    rng=np.random.default_rng(101)
    output=[]
    for reader_index,row in enumerate(rows):
        label=TARGETS.index(row['vertebra'])+1
        if not row['roi_file']:
            assert reader['images'][reader_index] is None
            continue
        with np.load(directory/'roi'/row['roi_file'],allow_pickle=False) as f:
            hu=f['hu']; masks={k:f[k] for k in ['whole_mask','body_mask','internal_proxy_mask']}
            m=json.loads(str(f['metadata_json']))
        assert hu.shape==(96,128,128) and hu.dtype==np.float32
        assert np.isfinite(hu).all()
        assert all(a.shape==hu.shape and a.dtype==np.uint8 and set(np.unique(a)).issubset({0,1}) for a in masks.values())
        assert np.all(masks['body_mask']<=masks['whole_mask'])
        assert np.all(masks['internal_proxy_mask']<=masks['body_mask'])
        assert np.array_equal(erode_physical(masks['body_mask'],m['grid']['spacing_xyz_mm'],m['erosion_mm']),masks['internal_proxy_mask'])
        assert m['status']==row['status'] and m['run_fingerprint']==cfg.fingerprint
        assert np.allclose(np.array(m['grid']['index_xyz_to_ras'])[:3,:3],np.eye(3))
        assert np.allclose(reader['images'][reader_index],(np.clip(hu,-1000,2000)+1000)/3000)
        zyx=rng.integers([0,0,0],hu.shape,size=(800,3))
        homogeneous=np.column_stack([zyx[:,::-1],np.ones(len(zyx))])
        srcxyz=homogeneous @ np.array(m['roi_index_xyz_to_original_continuous_index_xyz']).T
        srczyx=srcxyz[:,:3][:,::-1]
        safe=np.all((srczyx>=0)&(srczyx<=np.array(source_hu.shape)-1),axis=1)
        sampled=ndimage.map_coordinates(source_hu,srczyx[safe].T,order=1,mode='nearest',prefilter=False)
        actual=hu[tuple(zyx[safe].T)]
        max_error=float(np.max(abs(sampled-actual))) if len(sampled) else 0.
        assert max_error<.03, 'HU_interpolation_or_transform_mismatch'
        outside=np.any((srczyx<-.50001)|(srczyx>np.array(source_hu.shape)-.49999),axis=1)
        assert np.all(hu[tuple(zyx[outside].T)]==-1000)
        for source_mask,key in [(whole,'whole_mask'),(body,'body_mask')]:
            nearest=np.floor(srczyx[safe]+.5).astype(int)
            expected=(source_mask[tuple(nearest.T)]==label).astype(np.uint8)
            assert np.array_equal(masks[key][tuple(zyx[safe].T)],expected), 'nearest_mask_alignment_mismatch'
        assert (directory/'qc'/(row['vertebra']+'_overlay.png')).is_file()
        output.append({'vertebra':row['vertebra'],'shape_dhw':list(hu.shape),'status':row['status'],'HU_min':float(hu.min()),'HU_max':float(hu.max()),'sampled_linear_HU_max_error':max_error,'body_retained_fraction':m['body_retained_fraction'],'pass':True})
    return {'case_id':case,'pass':True,'ROIs_verified':len(output),'input_file_stats_unchanged':True,'results':output}

if __name__=='__main__':
    cfg=Config(ROOT/'configs'/'test.json')
    inv=json.loads((cfg.run/'inventory.json').read_text(encoding='utf-8'))
    sources=json.loads((cfg.run/'source_manifest.private.json').read_text(encoding='utf-8'))['series']
    selected=sys.argv[1:] or list(inv['selection'])
    results=[]
    for case in selected:
        r=verify_case(cfg,case,sources[inv['selection'][case]])
        results.append(r)
        print(case,'verified',r['ROIs_verified'],'fixed-size ROIs',flush=True)
    atomic_json(ROOT/'reports'/('real_output_validation_'+ ('all' if len(selected)==3 else selected[0])+'.json'),{'run':cfg.run.name,'results':results,'all_pass':all(x['pass'] for x in results)})
