from pathlib import Path
import json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import TARGETS, atomic_json

def overlay(ax, hu, masks, title, aspect=1.):
    ax.imshow(hu, cmap='gray', vmin=-200, vmax=1000, origin='lower', aspect=aspect)
    for mask, color in zip(masks, ['#41a6ff', '#ffad33', '#e94cec']):
        if np.any(mask):
            rgba = np.zeros(mask.shape + (4,), dtype=np.float32)
            from matplotlib.colors import to_rgb
            rgba[..., :3] = to_rgb(color)
            rgba[..., 3] = (mask > 0) * 0.3
            ax.imshow(rgba, origin='lower', aspect=aspect)
            if np.any(mask == 0):
                ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.5)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

def generate_qc(case_id, ct_path, seg_dir, roi_dir, output):
    output, roi_dir = Path(output), Path(roi_dir)
    ct = nib.as_closest_canonical(nib.load(str(ct_path)))
    im = np.asarray(ct.dataobj, dtype=np.float32)
    rows = json.loads((roi_dir / 'vertebrae.json').read_text(encoding='utf-8'))
    labels = nib.as_closest_canonical(nib.load(str(Path(seg_dir) / 'body_17_original.nii.gz')))
    lab = np.asarray(labels.dataobj, dtype=np.uint8)
    coords = np.argwhere(lab > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 12))
    if len(coords):
        x, y, _ = np.median(coords, axis=0).astype(int)
        spacing = ct.header.get_zooms()[:3]
        for ax, hu, mask, aspect, title, projection_axis in [
            (axes[0], im[:, y, :].T, np.max(lab, axis=1).T, spacing[2]/spacing[0], 'Coronal CT plane + projected body labels (R / S)', 1),
            (axes[1], im[x, :, :].T, np.max(lab, axis=0).T, spacing[2]/spacing[1], 'Sagittal CT plane + projected body labels (A / S)', 0)]:
            ax.imshow(hu, cmap='gray', vmin=-200, vmax=1000, origin='lower', aspect=aspect)
            ax.imshow(np.ma.masked_equal(mask, 0), cmap='turbo', vmin=1, vmax=17, alpha=.4, origin='lower', aspect=aspect)
            for i, name in enumerate(TARGETS, 1):
                p = np.argwhere(lab == i)
                if len(p):
                    center = p.mean(0)
                    horizontal = center[0] if projection_axis == 1 else center[1]
                    ax.text(horizontal + 12, center[2], name, color='yellow', fontsize=9, bbox=dict(facecolor='black', alpha=.5, pad=1))
            ax.set_title(title, fontsize=9)
    fig.suptitle(case_id + ' | model numbering needs medical review')
    fig.tight_layout()
    fig.savefig(output / 'spine_overview.png', dpi=140)
    plt.close(fig)
    generated = []
    for row in rows:
        if not row['roi_file']:
            continue
        with np.load(roi_dir / row['roi_file'], allow_pickle=False) as b:
            hu = b['hu']
            masks = [b[k] for k in ['whole_mask', 'body_mask', 'internal_proxy_mask']]
            indices = np.round(np.argwhere(masks[1] > 0).mean(0)).astype(int) if masks[1].any() else np.array(hu.shape)//2
            d, h, w = indices
            fig, axes = plt.subplots(1, 3, figsize=(13, 5))
            overlay(axes[0], hu[d], [m[d] for m in masks], 'Axial | R / A')
            overlay(axes[1], hu[:, h, :], [m[:, h, :] for m in masks], 'Coronal | R / S')
            overlay(axes[2], hu[:, :, w], [m[:, :, w] for m in masks], 'Sagittal | A / S')
            fig.suptitle(f"{case_id} {row['vertebra']} | {row['status']}\nblue: whole; orange: body; magenta: internal erosion proxy")
            fig.tight_layout()
            path = row['vertebra'] + '_overlay.png'
            fig.savefig(output / path, dpi=140)
            plt.close(fig)
            generated.append(path)
    atomic_json(output / 'qc_manifest.json', {'case_id': case_id, 'overview': 'spine_overview.png', 'overlays': generated, 'visible_whole': [r['vertebra'] for r in rows if r['whole_voxels'] > 0], 'ROI_present': [r['vertebra'] for r in rows if r['roi_file']], 'issues': [r for r in rows if r['status'] != 'valid'], 'medical_review': 'all model-assigned vertebral numbering remains to be medically confirmed', 'visual_review_status': 'pending'})

def conversion_preview(case_id, ct_path, output):
    ct = nib.as_closest_canonical(nib.load(str(ct_path)))
    im = np.asarray(ct.dataobj, dtype=np.float32)
    x,y,z = np.array(im.shape)//2
    s = ct.header.get_zooms()[:3]
    fig, axes = plt.subplots(1,3,figsize=(13,5))
    for ax, a, aspect, title in zip(axes,[im[:,:,z].T,im[:,y,:].T,im[x,:,:].T],[s[1]/s[0],s[2]/s[0],s[2]/s[1]],['Axial (R/A)','Coronal (R/S)','Sagittal (A/S)']):
        ax.imshow(a,cmap='gray',vmin=-200,vmax=1000,origin='lower',aspect=aspect)
        ax.set_title(title)
    fig.suptitle(case_id + ' | conversion QC | HU retained')
    fig.tight_layout()
    fig.savefig(Path(output)/'conversion_preview.png',dpi=120)
    plt.close(fig)
