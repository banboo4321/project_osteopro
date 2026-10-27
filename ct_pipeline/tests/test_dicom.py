from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import SimpleITK as sitk
from ctpipeline.common import digest
from ctpipeline.inventory import discover
from ctpipeline.convert import convert_series
from ctpipeline.imageio import read_nifti

def test_shuffled_dicom_gdcm_hu_geometry(tmp_path):
    source=tmp_path/'input'; source.mkdir()
    output=tmp_path/'output'; output.mkdir()
    uid=generate_uid(); study=generate_uid(); frame=generate_uid()
    expected=[]
    a=np.deg2rad(17); orientation=[np.cos(a),np.sin(a),0.,-np.sin(a),np.cos(a),0.]
    for k in range(24):
        meta=FileMetaDataset()
        meta.MediaStorageSOPClassUID=CTImageStorage
        meta.MediaStorageSOPInstanceUID=generate_uid()
        meta.TransferSyntaxUID=ExplicitVRLittleEndian
        ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128)
        ds.SOPClassUID=CTImageStorage; ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
        ds.PatientID='SYNTHETIC'; ds.StudyInstanceUID=study; ds.SeriesInstanceUID=uid; ds.FrameOfReferenceUID=frame
        ds.Modality='CT'; ds.ImageType=['ORIGINAL','PRIMARY','AXIAL']
        ds.Rows=12; ds.Columns=16; ds.PixelSpacing=[1.1,.7]
        ds.ImageOrientationPatient=orientation; ds.ImagePositionPatient=[12.,-52.,-160.+2*k]
        ds.SliceThickness=2.; ds.ConvolutionKernel='STANDARD'; ds.KVP=120
        ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'; ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=1
        ds.RescaleSlope=2.; ds.RescaleIntercept=-1024.; ds.RescaleType='HU'
        pixels=np.arange(192,dtype=np.int16).reshape(12,16)+k*10
        expected.append(pixels.astype(np.float32)*2-1024)
        ds.PixelData=pixels.tobytes()
        # Lexical filename order deliberately reverses the actual physical slice order.
        ds.save_as(source/f'{23-k:03}.dcm',enforce_file_format=True)
    cfg=SimpleNamespace(input=source,run=tmp_path/'run',data={'expected_cases':1,'selection':{'min_slices':20,'max_slice_spacing_mm':5.,'allow_derived':False,'coverage_tolerance_mm':8.},'series_overrides':{}},snapshot=lambda:None)
    inv,private=discover(cfg)
    assert not inv['issues'] and len(inv['selection'])==1
    selected=next(iter(inv['selection'].values()))
    convert_series(cfg,private[selected],output)
    image=read_nifti(output/'ct_original.nii.gz')
    assert np.allclose(image.GetSpacing(),[.7,1.1,2.])
    assert np.allclose(image.GetOrigin(),[12.,-52.,-160.])
    assert np.allclose(sitk.GetArrayFromImage(image),np.array(expected))
    import json
    qc=json.loads((output/'conversion_qc.json').read_text())
    assert qc['geometry_pass'] and all(x['verified'] for x in qc['HU_spot_checks'])
