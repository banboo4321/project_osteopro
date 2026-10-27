"""Unicode-safe NIfTI IO with explicit, tested RAS/LPS conversion."""
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from .common import geometry

def write_nifti(image, path):
    data = sitk.GetArrayFromImage(image).transpose(2,1,0)
    affine = np.array(geometry(image)['index_xyz_to_ras'])
    ni = nib.Nifti1Image(data, affine)
    ni.header.set_xyzt_units('mm')
    ni.header.set_slope_inter(1.,0.)
    ni.set_qform(affine,1)
    ni.set_sform(affine,1)
    nib.save(ni,str(path))

def read_nifti(path, pixel_type=None):
    ni = nib.load(str(path))
    data = np.asanyarray(ni.dataobj)
    if data.ndim != 3:
        raise ValueError('ONLY_THREE_DIMENSIONAL_NIFTI_SUPPORTED')
    affine = np.diag([-1.,-1.,1.,1.]) @ ni.affine
    spacing = np.linalg.norm(affine[:3,:3],axis=0)
    direction = affine[:3,:3] / spacing
    if not np.allclose(direction.T @ direction,np.eye(3),atol=1e-4):
        raise ValueError('NONORTHOGONAL_NIFTI_AFFINE')
    image = sitk.GetImageFromArray(data.transpose(2,1,0).copy())
    image.SetSpacing(tuple(spacing))
    image.SetDirection(tuple(direction.ravel()))
    image.SetOrigin(tuple(affine[:3,3]))
    return sitk.Cast(image,pixel_type) if pixel_type is not None else image

def install_unicode_nifti_bridge():
    """Process-local compatibility bridge, also installed in spawned workers.

    No dependency files or trained network settings are modified. All original
    non-NIfTI SimpleITK IO remains intact. Native xyz voxel order is preserved.
    """
    if getattr(sitk.ReadImage,'_ct_unicode_bridge',False):
        return
    original_read, original_write = sitk.ReadImage, sitk.WriteImage
    def safe_read(fileName, outputPixelType=sitk.sitkUnknown, imageIO=''):
        if isinstance(fileName,(str,__import__('pathlib').Path)) and str(fileName).lower().endswith(('.nii','.nii.gz')):
            return read_nifti(fileName,None if outputPixelType == sitk.sitkUnknown else outputPixelType)
        return original_read(fileName,outputPixelType,imageIO)
    def safe_write(image,fileName,*args,**kwargs):
        if str(fileName).lower().endswith(('.nii','.nii.gz')):
            return write_nifti(image,fileName)
        return original_write(image,fileName,*args,**kwargs)
    safe_read._ct_unicode_bridge = True
    sitk.ReadImage, sitk.WriteImage = safe_read, safe_write
