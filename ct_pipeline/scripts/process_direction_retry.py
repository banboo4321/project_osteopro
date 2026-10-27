"""Case-specific GDCM direction setting; preserve DICOM-derived geometry."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import ct_pipeline
import SimpleITK as sitk

OriginalReader=sitk.ImageSeriesReader


class DICOMDirectionReader(OriginalReader):
    def __init__(self):
        super().__init__()
        self.SetForceOrthogonalDirection(False)


if __name__=='__main__':
    sitk.ImageSeriesReader=DICOMDirectionReader
    from ctpipeline.cli import main
    main()
