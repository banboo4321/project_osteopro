"""One upload feeds two independently preprocessed models before a single archive."""
import io
from prediction_service import predict_bmd
from classification_service import predict_classification


def reject_normalized_inputs(file_contents):
    import numpy as np
    if len(file_contents) != 3:
        raise ValueError('请提供 T10、T11、T12 三个 HU 数组。')
    normalized = []
    for content in file_contents:
        try:
            image = np.load(io.BytesIO(content), allow_pickle=False)
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError('无法读取 NPY，请导入原始 DICOM 或有效的三维 HU 数组。') from exc
        try:
            normalized.append(isinstance(image, np.ndarray) and image.size > 0 and image.dtype.kind in 'fiu'
                              and np.isfinite(image).all() and float(image.min()) >= -1.1
                              and float(image.max()) <= 1.1 and float(image.std()) < 1.)
        finally:
            if hasattr(image, 'close'):
                image.close()
    if all(normalized):
        raise ValueError('这些数组已归一化，请导入原始 DICOM 或保留 HU 的 T10–T12 数组。')


def predict_screening(file_contents):
    reject_normalized_inputs(file_contents)
    classification = predict_classification(file_contents)
    bmd = predict_bmd(file_contents)
    return {'bmd': bmd, 'classification': classification}
