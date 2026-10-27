"""Diagnostic original-space views where a standard body-centered ROI is impossible.

These are review figures, never training ROIs or substitutes for missing bodies.
"""
from pathlib import Path
import sys
import json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ctpipeline.common import Config,atomic_json
from ctpipeline.qc import overlay
cfg=Config(ROOT/'configs'/'test.json')
cases=sys.argv[1:] or [p.name for p in (cfg.run/'cases').iterdir() if p.is_dir()]
for case in cases:
    directory=cfg.run/'cases'/case
    rows=json.loads((directory/'roi'/'vertebrae.json').read_text(encoding='utf-8'))
    failures=[r for r in rows if r['whole_voxels']>0 and not r['roi_file']]
    if not failures:
        continue
    ct=nib.as_closest_canonical(nib.load(directory/'convert'/'ct_original.nii.gz'))
    im=np.asarray(ct.dataobj,dtype=np.float32)
    whole=np.asarray(nib.as_closest_canonical(nib.load(directory/'segment'/'whole_17_original.nii.gz')).dataobj)
    spacing=ct.header.get_zooms()[:3]
    review=directory/'diagnostic_review'; review.mkdir(exist_ok=True)
    records=[]
    for row in failures:
        label=row['position_index']+1
        coords=np.argwhere(whole==label)
        x,y,z=np.round(coords.mean(0)).astype(int)
        width=np.ceil(np.array([64,64,48])/spacing).astype(int)
        sx=slice(max(0,x-width[0]),min(im.shape[0],x+width[0]+1))
        sy=slice(max(0,y-width[1]),min(im.shape[1],y+width[1]+1))
        sz=slice(max(0,z-width[2]),min(im.shape[2],z+width[2]+1))
        fig,axes=plt.subplots(1,3,figsize=(13,5))
        for ax,hu,mask,title,aspect in [
            (axes[0],im[sx,sy,z].T,(whole[sx,sy,z]==label).T,'Axial (R/A)',spacing[1]/spacing[0]),
            (axes[1],im[sx,y,sz].T,(whole[sx,y,sz]==label).T,'Coronal (R/S)',spacing[2]/spacing[0]),
            (axes[2],im[x,sy,sz].T,(whole[x,sy,sz]==label).T,'Sagittal (A/S)',spacing[2]/spacing[1])]:
            overlay(ax,hu,[mask],title,aspect)
        fig.suptitle(case+' '+row['vertebra']+' | diagnostic only: whole fragment, body absent\nOriginal-space views; not a standard training ROI')
        fig.tight_layout()
        name=row['vertebra']+'_failed_mask_original_space.png'
        fig.savefig(review/name,dpi=140)
        plt.close(fig)
        records.append({'vertebra':row['vertebra'],'status':row['status'],'image':name,'whole_voxels':row['whole_voxels'],'whole_volume_mm3':float(row['whole_voxels']*np.prod(spacing)),'body_absent':True,'training_ROI_created':False,'review_question':'true posterior fragment or false positive; body noncoverage versus segmentation failure cannot be established from empty body alone'})
    atomic_json(review/'manifest.json',{'run_fingerprint':cfg.fingerprint,'case_id':case,'findings':records})
    print(case,'diagnostic failure previews:',len(records))
